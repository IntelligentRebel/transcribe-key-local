import pyperclip


def get_text() -> str:
    return pyperclip.paste()


def copy_private(text: str):
    pyperclip.copy(text)


def copy_dictation(text: str) -> str:
    pyperclip.copy(text)
    return text


def take_snapshot():
    return pyperclip.paste()


def restore_snapshot(contents, token: str = None) -> bool:
    if token is not None and pyperclip.paste() != token:
        return False
    pyperclip.copy(contents)
    return True
