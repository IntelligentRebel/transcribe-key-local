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
DUMP_SCAN_DAYS = 30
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

    def start(self):
        global _current
        existing = self._load_and_trim()
        self._file = open(self.path, "a", encoding="utf-8", buffering=1)

        previous = self._last_session(existing)
        if previous and not previous["stopped"]:
            self._write("CRASH", f"previous run (pid {previous['pid']}, started {previous['started']}) "
                                 "did not stop cleanly: it crashed or was killed")
        for line in crash_reports.summarize_crash_dumps(
                self.app_prefix, time.time() - DUMP_SCAN_DAYS * 86400, existing):
            self._write("CRASH", line)

        self._write("START", f"Transcribe Key {self.version}, pid {self.pid}")
        faulthandler.enable(file=self._file, all_threads=True)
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
        details = ""
        if exc_info:
            details = "".join(traceback.format_exception(*exc_info))
        self._write("ERROR", f"pid {self.pid}: {message}", details)

    def stop(self, reason: str = None):
        with self._lock:
            if self._stopped or not self._file:
                return
            self._stopped = True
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

    def _write(self, mark: str, message: str, details: str = ""):
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        text = f"{stamp}  {mark:<5}  {message}\n"
        if details:
            text += "".join(f"    {line}\n" for line in details.rstrip("\n").splitlines())
        with self._lock:
            if not self._file:
                return
            try:
                self._file.write(text)
                self._file.flush()
            except Exception:
                pass

    def _load_and_trim(self) -> str:
        try:
            with open(self.path, "r", encoding="utf-8", errors="replace") as handle:
                existing = handle.read()
        except FileNotFoundError:
            return ""
        except OSError:
            return ""
        if len(existing.encode("utf-8")) > MAX_BYTES:
            existing = existing[-KEEP_BYTES:]
            newline = existing.find("\n")
            existing = existing[newline + 1:] if newline >= 0 else existing
            try:
                with open(self.path, "w", encoding="utf-8") as handle:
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
