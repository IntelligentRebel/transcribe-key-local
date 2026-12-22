import faulthandler
import importlib.util
import os
import struct
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

SRC = Path(__file__).parent.parent / 'src'
sys.path.insert(0, str(SRC))


def load_module(name, relative_path, extra_modules=None):
    spec = importlib.util.spec_from_file_location(name, SRC / relative_path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, extra_modules or {}):
        spec.loader.exec_module(module)
    return module


crash_reports = load_module('crash_reports_under_test', 'whisper_key/platform/windows/crash_reports.py')

APP_PREFIX = r"E:\Logiciels IA\TranscribeKey\venv"


def utf16_string(text):
    data = text.encode('utf-16-le')
    return struct.pack('<I', len(data)) + data


def write_minidump(path, modules, exception=None, stack_words=(), full_memory_stack_base=None, stack_pointer=None,
                   architecture=9):
    blobs = bytearray()

    def add(data):
        offset = 16 + len(blobs)
        blobs.extend(data)
        return offset

    name_rvas = [add(utf16_string(name)) for _base, _size, name in modules]
    module_list = struct.pack('<I', len(modules))
    for (base, size, _name), name_rva in zip(modules, name_rvas):
        module_list += struct.pack('<QIIII', base, size, 0, 0, name_rva) + bytes(108 - 24)
    streams = [(4, len(module_list), add(module_list))]
    system_info = struct.pack('<H', architecture) + bytes(54)
    streams.append((7, len(system_info), add(system_info)))

    if exception:
        thread_id, code, address, parameters = exception
        params = list(parameters) + [0] * (15 - len(parameters))
        context_location = bytes(8)
        if stack_pointer is not None:
            context = bytearray(1232)
            struct.pack_into('<Q', context, 0x98, stack_pointer)
            context_location = struct.pack('<II', len(context), add(bytes(context)))
        exception_stream = (struct.pack('<II', thread_id, 0)
                            + struct.pack('<IIQQII', code, 0, 0, address, len(parameters), 0)
                            + struct.pack('<15Q', *params) + context_location)
        streams.append((6, len(exception_stream), add(exception_stream)))
        stack = b''.join(struct.pack('<Q', word) for word in stack_words)
        if full_memory_stack_base is None:
            stack_start, stack_rva = 0, add(stack)
        else:
            stack_start, stack_rva = full_memory_stack_base, 0
            other_range = bytes(64)
            data_rva = add(other_range + stack)
            memory64 = struct.pack('<QQ', 2, data_rva) + struct.pack('<QQ', 0x900000, len(other_range)) \
                + struct.pack('<QQ', full_memory_stack_base, len(stack))
            streams.append((9, len(memory64), add(memory64)))
        thread_entry = struct.pack('<IIIIQQII', thread_id, 0, 0, 0, 0, stack_start, len(stack), stack_rva) + bytes(8)
        thread_list = struct.pack('<I', 1) + thread_entry
        streams.append((3, len(thread_list), add(thread_list)))

    directory = b''.join(struct.pack('<III', *stream) for stream in streams)
    header = struct.pack('<4sIII', b'MDMP', 0xA793, len(streams), 16 + len(blobs))
    Path(path).write_bytes(header + bytes(blobs) + directory)


OUR_MODULES = [
    (0x10000, 0x10000, APP_PREFIX + r"\Lib\site-packages\torch\lib\c10.dll"),
    (0x30000, 0x10000, r"C:\Windows\System32\ucrtbase.dll"),
    (0x50000, 0x10000, APP_PREFIX + r"\Lib\site-packages\_sounddevice_data\portaudio-binaries\libportaudio64bit.dll"),
    (0x70000, 0x10000, r"C:\Python313\python313.dll"),
]


class TestMinidumpSummary(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_access_violation_is_located_in_its_module(self):
        write_minidump(self.folder / 'python.exe.123.dmp', OUR_MODULES,
                       exception=(7, 0xC0000005, 0x10123, [1, 0x18]),
                       stack_words=[0x30010, 0x99, 0x50020, 0x10050, 0x30020, 0x70010])
        lines = crash_reports.summarize_crash_dumps(APP_PREFIX, 0, "", folders=[self.folder])
        self.assertEqual(len(lines), 1)
        line = lines[0]
        self.assertIn('python.exe.123.dmp', line)
        self.assertIn('exception 0xC0000005 (access violation) in c10.dll +0x123 while writing 0x18', line)
        self.assertIn('most recent first: libportaudio64bit.dll, c10.dll, python313.dll', line)
        self.assertNotIn('ucrtbase.dll', line.split('stack')[1])

    def test_full_memory_dump_reads_the_stack_from_the_fault_stack_pointer(self):
        stale_frames = [0x10010, 0x10020]
        live_frames = [0x50020, 0x70010]
        stack_base = 0x7FF000
        write_minidump(self.folder / 'python.exe.321.dmp', OUR_MODULES,
                       exception=(7, 0xC0000005, 0x50123, [0, 0x40]),
                       stack_words=stale_frames + live_frames,
                       full_memory_stack_base=stack_base, stack_pointer=stack_base + 8 * len(stale_frames))
        line = crash_reports.summarize_crash_dumps(APP_PREFIX, 0, "", folders=[self.folder])[0]
        self.assertIn('in libportaudio64bit.dll +0x123 while reading 0x40', line)
        self.assertIn('most recent first: libportaudio64bit.dll, python313.dll', line)
        self.assertNotIn('c10.dll', line)

    def test_dumps_of_other_python_programs_are_ignored(self):
        other = [(0x10000, 0x10000, r"C:\other\venv\Lib\site-packages\torch\lib\c10.dll")]
        write_minidump(self.folder / 'python.exe.9.dmp', other, exception=(1, 0xC0000005, 0x10000, [0, 0]))
        self.assertEqual(crash_reports.summarize_crash_dumps(APP_PREFIX, 0, "", folders=[self.folder]), [])

    def test_old_and_already_reported_dumps_are_skipped(self):
        path = self.folder / 'python.exe.5.dmp'
        write_minidump(path, OUR_MODULES, exception=(1, 0xC0000409, 0x30001, []))
        self.assertEqual(crash_reports.summarize_crash_dumps(APP_PREFIX, time.time() + 60, "", folders=[self.folder]), [])
        self.assertEqual(crash_reports.summarize_crash_dumps(APP_PREFIX, 0, "... python.exe.5.dmp ...", folders=[self.folder]), [])
        lines = crash_reports.summarize_crash_dumps(APP_PREFIX, 0, "", folders=[self.folder])
        self.assertIn('fail-fast', lines[0])

    def test_damaged_files_are_skipped(self):
        (self.folder / 'python.exe.1.dmp').write_bytes(b'MDMP' + bytes(5))
        (self.folder / 'python.exe.2.dmp').write_bytes(b'not a dump at all')
        self.assertEqual(crash_reports.summarize_crash_dumps(APP_PREFIX, 0, "", folders=[self.folder]), [])

    def test_only_reads_the_headers_of_big_dumps(self):
        path = self.folder / 'python.exe.77.dmp'
        write_minidump(path, OUR_MODULES, exception=(7, 0xC0000005, 0x10123, [0, 0]))
        with open(path, 'ab') as handle:
            handle.seek(200 * 1024 * 1024)
            handle.write(b'\0')
        read_sizes = []
        real_open = open

        class CountingFile:
            def __init__(self, handle):
                self.handle = handle
            def __enter__(self):
                return self
            def __exit__(self, *args):
                self.handle.close()
            def seek(self, offset):
                self.handle.seek(offset)
            def read(self, size):
                read_sizes.append(size)
                return self.handle.read(size)

        def counting_open(file, mode='r', *args, **kwargs):
            return CountingFile(real_open(file, mode, *args, **kwargs))

        with patch.object(crash_reports, 'open', counting_open, create=True):
            lines = crash_reports.summarize_crash_dumps(APP_PREFIX, 0, "", folders=[self.folder])
        self.assertEqual(len(lines), 1)
        self.assertLess(sum(read_sizes), 64 * 1024)


class TestCrashLog(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.directory = self.tmp.name
        self.dump_lines = []
        self.fake_reports = types.SimpleNamespace(
            summarize_crash_dumps=lambda prefix, since, existing: list(self.dump_lines),
            watch_console_close=lambda callback: setattr(self, 'console_callback', callback),
        )
        fake_platform = types.ModuleType('whisper_key.platform')
        fake_platform.crash_reports = self.fake_reports
        import whisper_key
        self.module = load_module('whisper_key.crash_log_under_test', 'whisper_key/crash_log.py',
                                  {'whisper_key': whisper_key, 'whisper_key.platform': fake_platform})
        self.saved_hooks = (sys.excepthook, threading.excepthook)
        self.addCleanup(self.restore)

    def restore(self):
        sys.excepthook, threading.excepthook = self.saved_hooks
        if faulthandler.is_enabled():
            faulthandler.disable()
        if self.module._current:
            self.module._current._stopped_event.set()
            self.module._current._file.close()
        self.tmp.cleanup()

    def start(self):
        with patch.object(self.module.atexit, 'register'):
            return self.module.CrashLog(self.directory, '1.2.2', app_prefix=APP_PREFIX).start()

    def text(self):
        return Path(self.directory, 'crash.log').read_text(encoding='utf-8')

    def test_clean_session_writes_start_and_stop(self):
        log = self.start()
        self.assertTrue(faulthandler.is_enabled())
        log.set_exit_reason('Exit from the tray menu')
        log.stop()
        log.stop('ignored second stop')
        lines = self.text().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], r'START\s+Transcribe Key 1\.2\.2, pid \d+')
        self.assertRegex(lines[1], r'STOP\s+pid \d+: Exit from the tray menu')

    def test_unclean_previous_session_and_dumps_are_reported(self):
        Path(self.directory, 'crash.log').write_text(
            '2026-12-21 12:00:00  START  Transcribe Key 1.2.1, pid 4242\n', encoding='utf-8')
        self.dump_lines = ['Windows crash dump python.exe.4242.dmp (...): exception 0xC0000005 (access violation) in c10.dll +0x1']
        log = self.start()
        log.stop()
        text = self.text()
        self.assertIn('CRASH  previous run (pid 4242, started 2026-12-21 12:00:00) did not stop cleanly', text)
        self.assertIn('CRASH  Windows crash dump python.exe.4242.dmp', text)

    def test_previous_clean_session_is_not_reported(self):
        Path(self.directory, 'crash.log').write_text(
            '2026-12-21 12:00:00  START  Transcribe Key 1.2.1, pid 4242\n'
            '2026-12-21 13:00:00  STOP   pid 4242: Ctrl+C\n', encoding='utf-8')
        self.start().stop()
        self.assertNotIn('CRASH', self.text())

    def test_console_close_writes_stop_immediately(self):
        self.start()
        self.console_callback('console window closed')
        self.assertRegex(self.text().splitlines()[-1], r'STOP\s+pid \d+: console window closed')

    def test_thread_crash_is_recorded_with_its_traceback(self):
        self.start()
        threading.excepthook = lambda args: None if False else self.module._current._threading_excepthook(args)

        def boom():
            raise RuntimeError('PortAudio stream died')

        with patch.object(self.module._current, '_previous_threading_excepthook', None):
            worker = threading.Thread(target=boom, name='audio-worker')
            worker.start()
            worker.join()
        text = self.text()
        self.assertIn('ERROR  pid', text)
        self.assertIn('unhandled exception in thread audio-worker', text)
        self.assertIn('RuntimeError (message not recorded)', text)
        self.assertIn('    Traceback (most recent call last):', text)

    def test_exception_messages_never_carry_dictated_text(self):
        log = self.start()
        dictated = 'mon code secret est 4417'
        try:
            try:
                raise KeyError(dictated)
            except KeyError:
                raise ValueError(f'could not deliver {dictated!r}')
        except ValueError:
            log.record_error('delivery failed', sys.exc_info())
        text = self.text()
        self.assertNotIn(dictated, text)
        self.assertIn('KeyError (message not recorded)', text)
        self.assertIn('then, while handling it:', text)
        self.assertIn('ValueError (message not recorded)', text)
        self.assertIn('in test_exception_messages_never_carry_dictated_text', text)

    def test_system_and_gpu_messages_are_kept(self):
        log = self.start()
        for error in (ModuleNotFoundError("No module named 'triton'"),
                      RuntimeError('CUDA error: an illegal memory access was encountered\nmore'),
                      OSError('Could not register audio device notifications: -2147221008')):
            try:
                raise error
            except Exception:
                log.record_error('failure', sys.exc_info())
        text = self.text()
        self.assertIn("ModuleNotFoundError: No module named 'triton'", text)
        self.assertIn('RuntimeError: CUDA error: an illegal memory access was encountered', text)
        self.assertNotIn('more', text)
        self.assertIn('OSError: Could not register audio device notifications: -2147221008', text)

    def test_log_is_trimmed_during_a_run_and_keeps_its_start_line(self):
        log = self.start()
        for _ in range(4):
            log._file.write('x' * 1023 + '\n')
        log._file.write(('y' * 1023 + '\n') * 700)
        log._file.flush()
        log._trim_open_log()
        text = self.text()
        self.assertLessEqual(len(text.encode('utf-8')), self.module.KEEP_BYTES + 1024)
        self.assertTrue(text.startswith(log._start_line))
        self.assertIn('NOTE   older lines of this run were removed', text)
        log._write('ERROR', 'still writing after the trim')
        self.assertTrue(self.text().rstrip().endswith('still writing after the trim'))
        self.assertTrue(faulthandler.is_enabled())

    def test_fault_reports_stop_when_they_keep_filling_the_log(self):
        log = self.start()
        for _ in range(self.module.TRIMS_BEFORE_FAULT_REPORTS_STOP):
            log._file.write(('z' * 1023 + '\n') * 600)
            log._file.flush()
            log._trim_open_log()
        self.assertFalse(faulthandler.is_enabled())
        self.assertIn('fault reports turned off for this run', self.text())

    def test_big_log_is_trimmed_at_start(self):
        old = ''.join(f'2026-12-01 00:00:00  START  Transcribe Key 1.0, pid {n}\n2026-12-01 00:00:01  STOP   pid {n}: Ctrl+C\n'
                      for n in range(20000))
        Path(self.directory, 'crash.log').write_text(old, encoding='utf-8')
        self.start().stop()
        size = Path(self.directory, 'crash.log').stat().st_size
        self.assertLess(size, self.module.KEEP_BYTES + 1024)
        self.assertTrue(self.text().splitlines()[0].startswith('2026-12-01'))


if __name__ == '__main__':
    unittest.main()
