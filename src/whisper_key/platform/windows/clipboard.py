import ctypes
import logging
import os
import time
from ctypes import wintypes

CF_DIB = 8
CF_UNICODETEXT = 13
CF_HDROP = 15
CF_DIBV5 = 17
GMEM_MOVEABLE = 0x0002

PRIVACY_FORMATS = (
    "ExcludeClipboardContentFromMonitorProcessing",
    "CanIncludeInClipboardHistory",
    "CanUploadToCloudClipboard",
)
PRIVACY_VALUE = b"\x00\x00\x00\x00"
OWNER_FORMAT = "TranscribeKeyDictation"
PRESERVED_FORMATS = (
    (CF_UNICODETEXT,),
    (CF_HDROP,),
    ("Preferred DropEffect",),
    ("PNG",),
    (CF_DIBV5, CF_DIB),
    ("HTML Format",),
    ("Rich Text Format",),
)
MAX_PRESERVED_BYTES = 256 * 1024 * 1024
MAX_PRESERVE_SECONDS = 0.3
OPEN_ATTEMPTS = 50
OPEN_RETRY_DELAY = 0.02
WM_NULL = 0
SMTO_ABORTIFHUNG = 0x0002
OWNER_TIMEOUT_MS = 200

logger = logging.getLogger(__name__)

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)


def _declare(library, name, result_type, *argument_types):
    function = getattr(library, name)
    function.restype = result_type
    function.argtypes = argument_types
    return function


_OpenClipboard = _declare(_user32, "OpenClipboard", wintypes.BOOL, wintypes.HWND)
_CloseClipboard = _declare(_user32, "CloseClipboard", wintypes.BOOL)
_EmptyClipboard = _declare(_user32, "EmptyClipboard", wintypes.BOOL)
_SetClipboardData = _declare(_user32, "SetClipboardData", wintypes.HANDLE, wintypes.UINT, wintypes.HANDLE)
_GetClipboardData = _declare(_user32, "GetClipboardData", wintypes.HANDLE, wintypes.UINT)
_IsClipboardFormatAvailable = _declare(_user32, "IsClipboardFormatAvailable", wintypes.BOOL, wintypes.UINT)
_EnumClipboardFormats = _declare(_user32, "EnumClipboardFormats", wintypes.UINT, wintypes.UINT)
_RegisterClipboardFormat = _declare(_user32, "RegisterClipboardFormatW", wintypes.UINT, wintypes.LPCWSTR)
_CountClipboardFormats = _declare(_user32, "CountClipboardFormats", ctypes.c_int)
_GetClipboardOwner = _declare(_user32, "GetClipboardOwner", wintypes.HWND)
_SendMessageTimeout = _declare(
    _user32, "SendMessageTimeoutW", wintypes.LPARAM, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
    wintypes.UINT, wintypes.UINT, ctypes.POINTER(ctypes.c_size_t))
_GlobalAlloc = _declare(_kernel32, "GlobalAlloc", wintypes.HGLOBAL, wintypes.UINT, ctypes.c_size_t)
_GlobalFree = _declare(_kernel32, "GlobalFree", wintypes.HGLOBAL, wintypes.HGLOBAL)
_GlobalLock = _declare(_kernel32, "GlobalLock", wintypes.LPVOID, wintypes.HGLOBAL)
_GlobalUnlock = _declare(_kernel32, "GlobalUnlock", wintypes.BOOL, wintypes.HGLOBAL)
_GlobalSize = _declare(_kernel32, "GlobalSize", ctypes.c_size_t, wintypes.HGLOBAL)


class _OpenedClipboard:
    def __enter__(self):
        for attempt in range(OPEN_ATTEMPTS):
            if _OpenClipboard(None):
                return self
            error = ctypes.get_last_error()
            if attempt < OPEN_ATTEMPTS - 1:
                time.sleep(OPEN_RETRY_DELAY)
        raise ctypes.WinError(error)

    def __exit__(self, *exception_details):
        _CloseClipboard()


def _format_id(clipboard_format) -> int:
    if isinstance(clipboard_format, int):
        return clipboard_format
    format_id = _RegisterClipboardFormat(clipboard_format)
    if not format_id:
        raise ctypes.WinError(ctypes.get_last_error())
    return format_id


def _text_to_bytes(text: str) -> bytes:
    return text.encode("utf-16-le", "surrogatepass") + b"\x00\x00"


def _write_format(clipboard_format, data: bytes):
    format_id = _format_id(clipboard_format)
    memory = _GlobalAlloc(GMEM_MOVEABLE, max(1, len(data)))
    if not memory:
        raise ctypes.WinError(ctypes.get_last_error())
    address = _GlobalLock(memory)
    if not address:
        error = ctypes.get_last_error()
        _GlobalFree(memory)
        raise ctypes.WinError(error)
    ctypes.memmove(address, data, len(data))
    _GlobalUnlock(memory)
    if not _SetClipboardData(format_id, memory):
        error = ctypes.get_last_error()
        _GlobalFree(memory)
        raise ctypes.WinError(error)


def _read_format(clipboard_format, max_bytes: int = MAX_PRESERVED_BYTES):
    memory = _GetClipboardData(_format_id(clipboard_format))
    if not memory:
        return None
    size = _GlobalSize(memory)
    if not size or size > max_bytes:
        return None
    address = _GlobalLock(memory)
    if not address:
        return None
    try:
        return ctypes.string_at(address, size)
    finally:
        _GlobalUnlock(memory)


def _holds_dictation(token: bytes) -> bool:
    data = _read_format(OWNER_FORMAT) if _IsClipboardFormatAvailable(_format_id(OWNER_FORMAT)) else None
    return data is not None and data[:len(token)] == token


def _replace_contents(contents, only_if=None) -> bool:
    with _OpenedClipboard():
        if only_if is not None and not only_if():
            return False
        try:
            if not _EmptyClipboard():
                raise ctypes.WinError(ctypes.get_last_error())
            for clipboard_format, data in contents:
                _write_format(clipboard_format, data)
        except Exception:
            _EmptyClipboard()
            raise
    return True


def _private(contents):
    return [(name, PRIVACY_VALUE) for name in PRIVACY_FORMATS] + list(contents)


def get_text() -> str:
    with _OpenedClipboard():
        data = _read_format(CF_UNICODETEXT) if _IsClipboardFormatAvailable(CF_UNICODETEXT) else None
    if not data:
        return ""
    return data[:len(data) // 2 * 2].decode("utf-16-le", "replace").split("\x00", 1)[0]


def copy_private(text: str):
    _replace_contents(_private([(CF_UNICODETEXT, _text_to_bytes(text))]))


def copy_dictation(text: str) -> bytes:
    token = os.urandom(16)
    _replace_contents(_private([(OWNER_FORMAT, token), (CF_UNICODETEXT, _text_to_bytes(text))]))
    return token


def _available_formats():
    formats = []
    current = _EnumClipboardFormats(0)
    while current:
        formats.append(current)
        current = _EnumClipboardFormats(current)
    return formats


def _owner_answers() -> bool:
    owner = _GetClipboardOwner()
    if not owner:
        return True
    answer = ctypes.c_size_t()
    return bool(_SendMessageTimeout(owner, WM_NULL, 0, 0, SMTO_ABORTIFHUNG, OWNER_TIMEOUT_MS, ctypes.byref(answer)))


def take_snapshot():
    if not _owner_answers():
        raise TimeoutError("the program that owns the clipboard does not answer")
    contents = []
    preserved_bytes = 0
    with _OpenedClipboard():
        deadline = time.monotonic() + MAX_PRESERVE_SECONDS
        available = _available_formats()
        for alternatives in PRESERVED_FORMATS:
            format_ids = {_format_id(clipboard_format) for clipboard_format in alternatives}
            format_id = next((candidate for candidate in available if candidate in format_ids), None)
            if format_id is None:
                continue
            if contents and time.monotonic() > deadline:
                break
            data = _read_format(format_id, MAX_PRESERVED_BYTES - preserved_bytes)
            if data is not None:
                contents.append((format_id, data))
                preserved_bytes += len(data)
    if available and not contents:
        logger.warning("The clipboard held content that cannot be put back after the dictation")
    return contents


def restore_snapshot(contents, token: bytes = None) -> bool:
    def still_ours():
        return _holds_dictation(token) if token is not None else _CountClipboardFormats() == 0

    return _replace_contents(_private(contents) if contents else [], only_if=still_ours)
