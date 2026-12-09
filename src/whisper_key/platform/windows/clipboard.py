import time

import win32clipboard

_PRIVACY_FORMATS = (
    ("ExcludeClipboardContentFromMonitorProcessing", b"\x00\x00\x00\x00"),
    ("CanIncludeInClipboardHistory", b"\x00\x00\x00\x00"),
    ("CanUploadToCloudClipboard", b"\x00\x00\x00\x00"),
)
_OPEN_ATTEMPTS = 20
_OPEN_RETRY_DELAY = 0.01


def _open_clipboard():
    for attempt in range(_OPEN_ATTEMPTS):
        try:
            win32clipboard.OpenClipboard()
            return
        except Exception:
            if attempt == _OPEN_ATTEMPTS - 1:
                raise
            time.sleep(_OPEN_RETRY_DELAY)


def copy_private(text: str):
    _open_clipboard()
    try:
        win32clipboard.EmptyClipboard()
        for format_name, value in _PRIVACY_FORMATS:
            win32clipboard.SetClipboardData(win32clipboard.RegisterClipboardFormat(format_name), value)
        win32clipboard.SetClipboardData(win32clipboard.CF_UNICODETEXT, text)
    except Exception:
        try:
            win32clipboard.EmptyClipboard()
        except Exception:
            pass
        raise
    finally:
        win32clipboard.CloseClipboard()
