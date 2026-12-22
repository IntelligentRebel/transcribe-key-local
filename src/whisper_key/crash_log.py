import atexit
import faulthandler
import os
import re
import sys
import threading
import time
import traceback

from .platform import crash_reports

CRASH_LOG_NAME = "crash.log"
MAX_BYTES = 512 * 1024
KEEP_BYTES = 256 * 1024
SIZE_CHECK_SECONDS = 30
TRIMS_BEFORE_FAULT_REPORTS_STOP = 3
DUMP_SCAN_DAYS = 30
MESSAGE_SAFE_CLASSES = {
    "builtins.ImportError", "builtins.MemoryError", "builtins.OSError",
    "sounddevice.PortAudioError", "torch.OutOfMemoryError", "torch.AcceleratorError",
}
LIBRARY_MESSAGE_PREFIXES = ("CUDA", "cuDNN", "CUBLAS", "cuBLAS", "NCCL", "Triton")
MAX_MESSAGE_CHARS = 300
START_PATTERN = re.compile(r"^(\S+ \S+)\s+START\s+.*\bpid (\d+)")
STOP_PATTERN = re.compile(r"^\S+ \S+\s+STOP\s+pid (\d+)")

_current = None


def set_exit_reason(reason: str):
    if _current:
        _current.set_exit_reason(reason)


def record_error(message: str, exc_info=None):
    if _current:
        _current.record_error(message, exc_info)


def stop(reason: str = None):
    if _current:
        _current.stop(reason)


class CrashLog:
    def __init__(self, directory: str, version: str, app_prefix: str = None):
        self.path = os.path.join(directory, CRASH_LOG_NAME)
        self.version = version
        self.app_prefix = app_prefix or sys.prefix
        self.pid = os.getpid()
        self._file = None
        self._lock = threading.Lock()
        self._exit_reason = None
        self._stopped = False
        self._previous_excepthook = None
        self._previous_threading_excepthook = None
        self._start_line = ""
        self._trims = 0
        self._stopped_event = threading.Event()

    def start(self):
        global _current
        existing = self._load_and_trim()
        self._file = open(self.path, "a", encoding="utf-8", buffering=1, newline="\n")

        previous = self._last_session(existing)
        if previous and not previous["stopped"]:
            self._write("CRASH", f"previous run (pid {previous['pid']}, started {previous['started']}) "
                                 "did not stop cleanly: it crashed or was killed")
        try:
            dump_lines = crash_reports.summarize_crash_dumps(
                self.app_prefix, time.time() - DUMP_SCAN_DAYS * 86400, existing)
        except Exception as e:
            dump_lines = [f"could not read the Windows crash dumps: {type(e).__name__}"]
        for line in dump_lines:
            self._write("CRASH", line)

        self._start_line = self._write("START", f"Transcribe Key {self.version}, pid {self.pid}")
        faulthandler.enable(file=self._file, all_threads=True)
        threading.Thread(target=self._guard_size, name="crash-log-size-guard", daemon=True).start()
        self._previous_excepthook = sys.excepthook
        sys.excepthook = self._excepthook
        self._previous_threading_excepthook = threading.excepthook
        threading.excepthook = self._threading_excepthook
        crash_reports.watch_console_close(self._console_closing)
        atexit.register(self.stop)
        _current = self
        return self

    def set_exit_reason(self, reason: str):
        if not self._exit_reason:
            self._exit_reason = reason

    def record_error(self, message: str, exc_info=None):
        details = describe_exception(exc_info[1]) if exc_info and exc_info[1] is not None else ""
        self._write("ERROR", f"pid {self.pid}: {message}", details)

    def stop(self, reason: str = None):
        with self._lock:
            if self._stopped or not self._file:
                return
            self._stopped = True
        self._stopped_event.set()
        self._write("STOP", f"pid {self.pid}: {reason or self._exit_reason or 'stopped'}")
        try:
            faulthandler.disable()
        except Exception:
            pass

    def _console_closing(self, reason: str):
        self.set_exit_reason(reason)
        self.stop()

    def _excepthook(self, exc_type, exc_value, exc_traceback):
        if not issubclass(exc_type, KeyboardInterrupt):
            self.record_error("unhandled exception in the main thread", (exc_type, exc_value, exc_traceback))
        if self._previous_excepthook:
            self._previous_excepthook(exc_type, exc_value, exc_traceback)

    def _threading_excepthook(self, args):
        if not issubclass(args.exc_type, SystemExit):
            thread_name = args.thread.name if args.thread else "unknown"
            self.record_error(f"unhandled exception in thread {thread_name}",
                              (args.exc_type, args.exc_value, args.exc_traceback))
        if self._previous_threading_excepthook:
            self._previous_threading_excepthook(args)

    def _write(self, mark: str, message: str, details: str = "") -> str:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        text = f"{stamp}  {mark:<5}  {message}\n"
        if details:
            text += "".join(f"    {line}\n" for line in details.rstrip("\n").splitlines())
        with self._lock:
            if not self._file:
                return text
            try:
                self._file.write(text)
                self._file.flush()
            except Exception:
                pass
        return text

    def _guard_size(self):
        while not self._stopped_event.wait(SIZE_CHECK_SECONDS):
            try:
                self._trim_open_log()
            except Exception:
                pass

    def _trim_open_log(self):
        with self._lock:
            if not self._file or self._stopped or os.fstat(self._file.fileno()).st_size <= MAX_BYTES:
                return
            tail = _read_tail(self.path, KEEP_BYTES)
            if self._start_line not in tail:
                stamp = time.strftime("%Y-%m-%d %H:%M:%S")
                tail = f"{self._start_line}{stamp}  NOTE   older lines of this run were removed\n{tail}"
            self._file.seek(0)
            self._file.truncate()
            self._file.write(tail)
            self._file.flush()
            self._trims += 1
            stop_fault_reports = self._trims >= TRIMS_BEFORE_FAULT_REPORTS_STOP
        if stop_fault_reports:
            faulthandler.disable()
            self._write("NOTE", "fault reports turned off for this run: Windows kept reporting exceptions "
                                "that were handled, which filled the log; real crashes still leave a Windows crash dump")

    def _load_and_trim(self) -> str:
        try:
            size = os.path.getsize(self.path)
            if size <= MAX_BYTES:
                with open(self.path, "r", encoding="utf-8", errors="replace") as handle:
                    return handle.read()
            existing = _read_tail(self.path, KEEP_BYTES)
        except OSError:
            return ""
        try:
            with open(self.path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(existing)
        except OSError:
            pass
        return existing

    def _last_session(self, existing: str):
        last = None
        for line in existing.splitlines():
            started = START_PATTERN.match(line)
            if started:
                last = {"started": started.group(1), "pid": started.group(2), "stopped": False}
                continue
            stopped = STOP_PATTERN.match(line)
            if stopped and last and stopped.group(1) == last["pid"]:
                last["stopped"] = True
        return last


def _read_tail(path: str, size: int) -> str:
    with open(path, "rb") as handle:
        handle.seek(max(0, os.path.getsize(path) - size))
        data = handle.read(size)
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    newline = text.find("\n")
    return text[newline + 1:] if newline >= 0 else text


def _class_names(exception: BaseException):
    return {f"{cls.__module__}.{cls.__qualname__}" for cls in type(exception).__mro__}


def _exception_label(exception: BaseException) -> str:
    name = f"{type(exception).__module__}.{type(exception).__qualname__}".removeprefix("builtins.")
    message = str(exception).strip().splitlines()[0] if str(exception).strip() else ""
    if not message:
        return name
    if _class_names(exception) & MESSAGE_SAFE_CLASSES or message.startswith(LIBRARY_MESSAGE_PREFIXES):
        return f"{name}: {message[:MAX_MESSAGE_CHARS]}"
    return f"{name} (message not recorded)"


def describe_exception(exception: BaseException) -> str:
    chain = []
    seen = set()
    current = exception
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    lines = []
    for index, item in enumerate(reversed(chain)):
        if index:
            lines.append("then, while handling it:")
        lines.append("Traceback (most recent call last):")
        for frame in traceback.extract_tb(item.__traceback__):
            lines.append(f'  File "{frame.filename}", line {frame.lineno}, in {frame.name}')
            if frame.line:
                lines.append(f"    {frame.line}")
        lines.append(_exception_label(item))
    return "\n".join(lines)
