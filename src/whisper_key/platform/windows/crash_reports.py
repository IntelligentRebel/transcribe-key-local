import ctypes
import ntpath
import os
import struct
import time
from pathlib import Path

EXCEPTION_NAMES = {
    0xC0000005: "access violation",
    0xC0000409: "fail-fast / stack buffer overrun (often abort())",
    0xC00000FD: "stack overflow",
    0xC0000374: "heap corruption",
    0xE06D7363: "unhandled C++ exception",
    0x80000003: "breakpoint",
    0xC000001D: "illegal instruction",
    0xC0000094: "integer division by zero",
    0x40000015: "fatal app exit (abort)",
    0xC0000602: "fail-fast exception",
}

STREAM_THREAD_LIST = 3
STREAM_MODULE_LIST = 4
STREAM_MEMORY_LIST = 5
STREAM_EXCEPTION = 6
STREAM_SYSTEM_INFO = 7
STREAM_MEMORY64_LIST = 9
PROCESSOR_AMD64 = 9
AMD64_CONTEXT_RSP_OFFSET = 0x98
MAX_MEMORY_RANGES = 1_000_000
MODULE_ENTRY_SIZE = 108
THREAD_ENTRY_SIZE = 48
MAX_STACK_BYTES = 512 * 1024
STACK_MODULES_SHOWN = 6
SYSTEM_MODULES = {
    "ntdll.dll", "kernel32.dll", "kernelbase.dll", "ucrtbase.dll", "vcruntime140.dll",
    "vcruntime140_1.dll", "msvcp140.dll", "user32.dll", "win32u.dll", "combase.dll",
}

_console_handler = None


def _read(handle, offset, size):
    handle.seek(offset)
    data = handle.read(size)
    if len(data) != size:
        raise ValueError("truncated minidump")
    return data


def _read_string(handle, rva):
    length = struct.unpack("<I", _read(handle, rva, 4))[0]
    return _read(handle, rva + 4, min(length, 2048)).decode("utf-16-le", errors="replace")


def read_minidump(path):
    with open(path, "rb") as handle:
        signature, _version, stream_count, directory_rva = struct.unpack("<4sIII", _read(handle, 0, 16))
        if signature != b"MDMP":
            raise ValueError("not a minidump")
        streams = {}
        for index in range(min(stream_count, 512)):
            stream_type, size, rva = struct.unpack("<III", _read(handle, directory_rva + index * 12, 12))
            streams.setdefault(stream_type, (size, rva))

        modules = []
        if STREAM_MODULE_LIST in streams:
            _size, rva = streams[STREAM_MODULE_LIST]
            count = struct.unpack("<I", _read(handle, rva, 4))[0]
            for index in range(min(count, 4096)):
                entry = _read(handle, rva + 4 + index * MODULE_ENTRY_SIZE, MODULE_ENTRY_SIZE)
                base, size = struct.unpack_from("<QI", entry, 0)
                name_rva = struct.unpack_from("<I", entry, 20)[0]
                modules.append((base, size, _read_string(handle, name_rva)))

        exception = None
        stack_pointer = None
        if STREAM_EXCEPTION in streams:
            _size, rva = streams[STREAM_EXCEPTION]
            thread_id = struct.unpack("<I", _read(handle, rva, 4))[0]
            code, _flags, _record, address, parameter_count = struct.unpack("<IIQQI", _read(handle, rva + 8, 28))
            parameters = struct.unpack("<15Q", _read(handle, rva + 8 + 32, 120))[:min(parameter_count, 15)]
            exception = {"thread_id": thread_id, "code": code, "address": address, "parameters": parameters}
            context_size, context_rva = struct.unpack("<II", _read(handle, rva + 160, 8))
            if _is_amd64(handle, streams) and context_rva and context_size >= AMD64_CONTEXT_RSP_OFFSET + 8:
                stack_pointer = struct.unpack("<Q", _read(handle, context_rva + AMD64_CONTEXT_RSP_OFFSET, 8))[0]

        stack_words = []
        if exception and STREAM_THREAD_LIST in streams:
            thread_stack = _thread_stack(handle, streams, exception["thread_id"])
            start = stack_pointer if stack_pointer is not None else (thread_stack[0] if thread_stack else None)
            if start is not None:
                stack = _read_memory(handle, streams, thread_stack, start, MAX_STACK_BYTES)
                stack_words = [value for (value,) in struct.iter_unpack("<Q", stack[:len(stack) // 8 * 8])]

    return {"modules": modules, "exception": exception, "stack_words": stack_words}


def _is_amd64(handle, streams):
    if STREAM_SYSTEM_INFO not in streams:
        return True
    return struct.unpack("<H", _read(handle, streams[STREAM_SYSTEM_INFO][1], 2))[0] == PROCESSOR_AMD64


def _thread_stack(handle, streams, thread_id):
    _size, rva = streams[STREAM_THREAD_LIST]
    count = struct.unpack("<I", _read(handle, rva, 4))[0]
    for index in range(min(count, 4096)):
        entry = _read(handle, rva + 4 + index * THREAD_ENTRY_SIZE, THREAD_ENTRY_SIZE)
        if struct.unpack_from("<I", entry, 0)[0] == thread_id:
            start, stack_size, stack_rva = struct.unpack_from("<QII", entry, 24)
            return start, stack_size, stack_rva
    return None


def _memory_ranges(handle, streams, thread_stack):
    if thread_stack and thread_stack[2]:
        yield thread_stack
    if STREAM_MEMORY_LIST in streams:
        rva = streams[STREAM_MEMORY_LIST][1]
        count = min(struct.unpack("<I", _read(handle, rva, 4))[0], MAX_MEMORY_RANGES)
        table = _read(handle, rva + 4, count * 16)
        for start, size, data_rva in struct.iter_unpack("<QII", table):
            yield start, size, data_rva
    if STREAM_MEMORY64_LIST in streams:
        rva = streams[STREAM_MEMORY64_LIST][1]
        count, data_rva = struct.unpack("<QQ", _read(handle, rva, 16))
        table = _read(handle, rva + 16, min(count, MAX_MEMORY_RANGES) * 16)
        for start, size in struct.iter_unpack("<QQ", table):
            yield start, size, data_rva
            data_rva += size


def _read_memory(handle, streams, thread_stack, address, length):
    for start, size, data_rva in _memory_ranges(handle, streams, thread_stack):
        if start <= address < start + size:
            return _read(handle, data_rva + address - start, min(length, start + size - address))
    return b""


def _module_at(modules, address):
    for base, size, name in modules:
        if base <= address < base + size:
            return base, name
    return None, None


def describe_minidump(dump):
    exception = dump["exception"]
    if not exception:
        return "no exception record in the dump"
    code = exception["code"]
    parts = [f"exception 0x{code:08X} ({EXCEPTION_NAMES.get(code, 'unknown')})"]
    base, module = _module_at(dump["modules"], exception["address"])
    if module:
        parts.append(f"in {ntpath.basename(module)} +0x{exception['address'] - base:X}")
    else:
        parts.append(f"at 0x{exception['address']:X}")
    if code == 0xC0000005 and len(exception["parameters"]) >= 2:
        operation = {0: "reading", 1: "writing", 8: "executing"}.get(exception["parameters"][0], "accessing")
        parts.append(f"while {operation} 0x{exception['parameters'][1]:X}")

    on_stack = []
    for word in dump["stack_words"]:
        _base, name = _module_at(dump["modules"], word)
        if not name:
            continue
        short_name = ntpath.basename(name)
        if short_name.lower() in SYSTEM_MODULES or short_name in on_stack:
            continue
        on_stack.append(short_name)
        if len(on_stack) == STACK_MODULES_SHOWN:
            break
    summary = " ".join(parts)
    if on_stack:
        summary += "; modules on the crashing thread's stack, most recent first: " + ", ".join(on_stack)
    return summary


def _dump_folders():
    folders = []
    local = os.getenv("LOCALAPPDATA")
    if local:
        folders.append(Path(local) / "CrashDumps")
    try:
        import winreg
        for key_path in (r"SOFTWARE\Microsoft\Windows\Windows Error Reporting\LocalDumps",
                         r"SOFTWARE\Microsoft\Windows\Windows Error Reporting\LocalDumps\python.exe"):
            for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
                try:
                    with winreg.OpenKey(root, key_path) as key:
                        folder = winreg.QueryValueEx(key, "DumpFolder")[0]
                        folders.append(Path(os.path.expandvars(folder)))
                except OSError:
                    pass
    except ImportError:
        pass
    unique = []
    for folder in folders:
        if folder not in unique:
            unique.append(folder)
    return unique


def _modified_time(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _windows_path_key(path: str) -> str:
    if path.startswith("\\\\?\\"):
        path = path[4:]
    return ntpath.normcase(ntpath.normpath(path))


def summarize_crash_dumps(app_prefix: str, since: float, already_reported: str, folders=None):
    prefix = _windows_path_key(app_prefix).rstrip("\\") + "\\"
    lines = []
    for folder in (folders if folders is not None else _dump_folders()):
        try:
            candidates = sorted(folder.glob("python*.dmp"), key=_modified_time)
        except OSError:
            continue
        for path in candidates:
            try:
                details = path.stat()
                if details.st_mtime < since or path.name in already_reported:
                    continue
                dump = read_minidump(path)
                if not any(_windows_path_key(name).startswith(prefix) for _base, _size, name in dump["modules"]):
                    continue
                description = describe_minidump(dump)
            except (OSError, ValueError, struct.error, KeyError, IndexError, TypeError, UnicodeError):
                continue
            when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(details.st_mtime))
            size_mb = details.st_size / 1024 ** 2
            lines.append(f"Windows crash dump {path.name} ({when}, {size_mb:.0f} MB): {description}")
    return lines


def watch_console_close(on_close):
    global _console_handler
    events = {2: "console window closed", 5: "Windows logoff", 6: "Windows shutdown", 1: "Ctrl+Break"}

    def handler(event):
        reason = events.get(event)
        if reason:
            try:
                on_close(reason)
            except Exception:
                pass
        return False

    try:
        handler_type = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)
        _console_handler = handler_type(handler)
        ctypes.windll.kernel32.SetConsoleCtrlHandler(_console_handler, True)
    except Exception:
        _console_handler = None
