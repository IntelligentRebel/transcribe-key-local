import ctypes
import importlib.util
import struct
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

SRC = Path(__file__).parent.parent / 'src'
sys.path.insert(0, str(SRC))

CF_TEXT = 1
CF_DIB = 8
CF_UNICODETEXT = 13
CF_HDROP = 15


class FakeWindows:
    def __init__(self):
        self.memory = {}
        self.contents = {}
        self.names = {}
        self.is_open = False
        self.busy_attempts = 0
        self.fail_on_format = None
        self.freed = []
        self.owner = None
        self.owner_answers = True

    def library(self, _name, use_last_error=True):
        library = MagicMock()
        for name in ('OpenClipboard', 'CloseClipboard', 'EmptyClipboard', 'SetClipboardData', 'GetClipboardData',
                     'IsClipboardFormatAvailable', 'EnumClipboardFormats', 'RegisterClipboardFormatW', 'GlobalAlloc',
                     'GlobalFree', 'GlobalLock', 'GlobalUnlock', 'GlobalSize', 'CountClipboardFormats',
                     'GetClipboardOwner', 'SendMessageTimeoutW'):
            setattr(library, name, self._callable(getattr(self, name)))
        return library

    def _callable(self, method):
        class Function:
            def __call__(self, *arguments):
                return method(*arguments)
        return Function()

    def OpenClipboard(self, _window):
        if self.busy_attempts:
            self.busy_attempts -= 1
            return 0
        assert not self.is_open
        self.is_open = True
        return 1

    def CloseClipboard(self):
        self.is_open = False
        return 1

    def EmptyClipboard(self):
        assert self.is_open
        self.contents.clear()
        return 1

    def SetClipboardData(self, format_id, handle):
        assert self.is_open
        assert handle in self.memory, "Windows would kill the process: this is not a memory handle"
        if self.names.get(self.fail_on_format) == format_id:
            return 0
        self.contents[format_id] = handle
        return handle

    def GetClipboardData(self, format_id):
        return self.contents.get(format_id)

    def IsClipboardFormatAvailable(self, format_id):
        return int(format_id in self.contents)

    def EnumClipboardFormats(self, previous):
        formats = [0] + list(self.contents)
        position = formats.index(previous) + 1
        return formats[position] if position < len(formats) else 0

    def CountClipboardFormats(self):
        return len(self.contents)

    def GetClipboardOwner(self):
        return self.owner

    def SendMessageTimeoutW(self, *_arguments):
        return int(self.owner_answers)

    def RegisterClipboardFormatW(self, name):
        return self.names.setdefault(name, 49000 + len(self.names))

    def GlobalAlloc(self, _flags, size):
        handle = 0x10000 + len(self.memory) + len(self.freed)
        self.memory[handle] = ctypes.create_string_buffer(size)
        return handle

    def GlobalFree(self, handle):
        self.freed.append(handle)
        del self.memory[handle]

    def GlobalLock(self, handle):
        return ctypes.addressof(self.memory[handle])

    def GlobalUnlock(self, _handle):
        return 1

    def GlobalSize(self, handle):
        return len(self.memory[handle])


def load_clipboard(fake=None):
    spec = importlib.util.spec_from_file_location(
        'windows_clipboard_under_test', SRC / 'whisper_key' / 'platform' / 'windows' / 'clipboard.py')
    module = importlib.util.module_from_spec(spec)
    if fake is None:
        spec.loader.exec_module(module)
        return module
    with patch.object(ctypes, 'WinDLL', fake.library, create=True):
        spec.loader.exec_module(module)
    for name, value in (('get_last_error', lambda: 5), ('WinError', lambda code: OSError(code, 'fake Windows error'))):
        if not hasattr(ctypes, name):
            setattr(ctypes, name, value)
    return module


class ClipboardScenarios:
    def put(self, *contents):
        self.clipboard._replace_contents(contents)

    def read(self, clipboard_format):
        with self.clipboard._OpenedClipboard():
            return self.clipboard._read_format(clipboard_format)

    def dictate(self, text="texte dicté"):
        snapshot = self.clipboard.take_snapshot()
        token = self.clipboard.copy_dictation(text)
        self.assertEqual(self.clipboard.get_text(), text)
        return snapshot, token

    def assert_private(self):
        for name in self.clipboard.PRIVACY_FORMATS:
            self.assertEqual(self.read(name)[:4], b"\x00\x00\x00\x00", name)

    def test_numbers_are_text_and_never_a_memory_handle(self):
        for number in ("201920", "0", "-1", " 42 ", "1_000", "١٢٣"):
            with self.subTest(number=number):
                self.clipboard.copy_private(number)
                self.assertEqual(self.clipboard.get_text(), number)
                self.assert_private()

    def test_a_copied_number_comes_back_after_a_dictation(self):
        self.clipboard.copy_private("201920")
        snapshot, token = self.dictate()
        self.assert_private()
        self.assertTrue(self.clipboard.restore_snapshot(snapshot, token))
        self.assertEqual(self.clipboard.get_text(), "201920")
        self.assert_private()

    def test_unusual_text_round_trips(self):
        for text in ("", "é à ç œ €", "日本語 😀", "a\nb\r\nc", "㈱㈱", "x" * 100_000, "\ud800"):
            with self.subTest(text=text[:10]):
                self.clipboard.copy_private(text)
                self.assertEqual(self.clipboard.get_text(), text.encode('utf-16-le', 'surrogatepass').decode('utf-16-le', 'replace'))

    def test_a_copied_image_comes_back_after_a_dictation(self):
        image = struct.pack('<IiiHHIIiiII', 40, 4, 4, 1, 32, 0, 64, 0, 0, 0, 0) + bytes(range(64))
        self.put((CF_DIB, image))
        snapshot, token = self.dictate()
        self.assertTrue(self.clipboard.restore_snapshot(snapshot, token))
        self.assertEqual(self.read(CF_DIB)[:len(image)], image)

    def test_copied_files_and_formatting_come_back_after_a_dictation(self):
        files = struct.pack('<IiiII', 20, 0, 0, 0, 1) + 'C:\\a.txt\0\0'.encode('utf-16-le')
        self.put((CF_HDROP, files), ("Preferred DropEffect", struct.pack('<I', 2)), ("HTML Format", b"<b>gras</b>\0"))
        snapshot, token = self.dictate()
        self.assertTrue(self.clipboard.restore_snapshot(snapshot, token))
        self.assertEqual(self.read(CF_HDROP)[:len(files)], files)
        self.assertEqual(self.read("Preferred DropEffect")[:4], struct.pack('<I', 2))
        self.assertTrue(self.read("HTML Format").startswith(b"<b>gras</b>"))

    def test_something_copied_during_the_paste_is_not_overwritten(self):
        self.clipboard.copy_private("avant")
        snapshot, token = self.dictate()
        self.put((CF_UNICODETEXT, "nouvelle copie\0".encode('utf-16-le')))
        self.assertFalse(self.clipboard.restore_snapshot(snapshot, token))
        self.assertEqual(self.clipboard.get_text(), "nouvelle copie")

    def test_after_a_failed_copy_only_an_empty_clipboard_is_filled_again(self):
        self.clipboard.copy_private("avant")
        snapshot = self.clipboard.take_snapshot()
        self.put((CF_UNICODETEXT, "nouvelle copie\0".encode('utf-16-le')))
        self.assertFalse(self.clipboard.restore_snapshot(snapshot, None))
        self.assertEqual(self.clipboard.get_text(), "nouvelle copie")
        self.put()
        self.assertTrue(self.clipboard.restore_snapshot(snapshot, None))
        self.assertEqual(self.clipboard.get_text(), "avant")

    def test_an_empty_clipboard_is_emptied_again(self):
        self.put()
        snapshot, token = self.dictate()
        self.assertEqual(snapshot, [])
        self.assertTrue(self.clipboard.restore_snapshot(snapshot, token))
        self.assertEqual(self.clipboard.get_text(), "")


class TestClipboardWithFakeWindows(ClipboardScenarios, unittest.TestCase):
    def setUp(self):
        self.fake = FakeWindows()
        self.clipboard = load_clipboard(self.fake)
        patcher = patch.object(self.clipboard.time, 'sleep')
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.assertFalse(self.fake.is_open)

    def test_a_frozen_clipboard_owner_is_not_asked_for_its_content(self):
        self.clipboard.copy_private("avant")
        self.fake.owner = 1234
        self.assertTrue(self.clipboard.take_snapshot())
        self.fake.owner_answers = False
        with self.assertRaises(TimeoutError):
            self.clipboard.take_snapshot()

    def test_waits_for_a_busy_clipboard(self):
        self.fake.busy_attempts = 5
        self.clipboard.copy_private("bonjour")
        self.assertEqual(self.clipboard.get_text(), "bonjour")

    def test_gives_up_on_a_locked_clipboard_without_touching_it(self):
        self.clipboard.copy_private("avant")
        self.fake.busy_attempts = self.clipboard.OPEN_ATTEMPTS
        with self.assertRaises(OSError):
            self.clipboard.copy_private("secret")
        self.assertEqual(self.clipboard.get_text(), "avant")

    def test_text_never_lands_without_the_privacy_markers(self):
        self.fake.fail_on_format = "CanUploadToCloudClipboard"
        self.clipboard._format_id("CanUploadToCloudClipboard")
        with self.assertRaises(OSError):
            self.clipboard.copy_dictation("secret")
        self.assertEqual(self.fake.contents, {})
        self.assertEqual(len(self.fake.freed), 1)

    def test_privacy_markers_are_written_before_the_text(self):
        self.clipboard.copy_dictation("mot de passe dicté")
        order = list(self.fake.contents)
        for name in self.clipboard.PRIVACY_FORMATS:
            self.assertLess(order.index(self.fake.names[name]), order.index(CF_UNICODETEXT))

    def test_huge_content_is_not_copied(self):
        with patch.object(self.clipboard, 'MAX_PRESERVED_BYTES', 1000):
            self.put((CF_UNICODETEXT, b"a\0\0\0"), (CF_DIB, bytes(5000)))
            with self.clipboard._OpenedClipboard():
                self.assertIsNone(self.clipboard._read_format(CF_DIB, 1000))
            self.assertEqual([entry[0] for entry in self.clipboard.take_snapshot()], [CF_UNICODETEXT])


@unittest.skipUnless(sys.platform == 'win32', "needs the Windows clipboard")
class TestClipboardOnWindows(ClipboardScenarios, unittest.TestCase):
    def setUp(self):
        self.clipboard = load_clipboard()
        self.saved = self.clipboard.take_snapshot()

    def tearDown(self):
        self.put(*self.saved)


class TestPaste(unittest.TestCase):
    def setUp(self):
        try:
            import whisper_key.clipboard_manager as clipboard_manager_module
        except Exception as e:
            self.skipTest(f"platform layer unavailable here: {e}")
        self.manager = clipboard_manager_module.ClipboardManager.__new__(clipboard_manager_module.ClipboardManager)
        self.manager.logger = MagicMock()
        self.manager.auto_paste = True
        self.manager.delivery_method = "paste"
        self.manager.paste_preserve_clipboard = True
        self.manager.paste_pre_paste_delay = 0
        self.manager.paste_clipboard_restore_delay = 0
        self.manager.paste_keys = ['ctrl', 'v']
        self.events = MagicMock()
        self.events.clipboard.take_snapshot.return_value = ["contenu d'origine"]
        self.events.clipboard.copy_dictation.return_value = b"token"
        for name in ('clipboard', 'keyboard'):
            patcher = patch.object(clipboard_manager_module, name, getattr(self.events, name))
            patcher.start()
            self.addCleanup(patcher.stop)

    def names(self):
        return [call[0] for call in self.events.mock_calls]

    def test_keys_are_released_before_pasting_and_the_clipboard_comes_back(self):
        self.assertTrue(self.manager.deliver_transcription("texte dicté"))
        self.assertEqual(self.names(), ['clipboard.take_snapshot', 'clipboard.copy_dictation',
                                        'keyboard.wait_for_modifiers_released', 'keyboard.send_hotkey',
                                        'clipboard.restore_snapshot'])
        self.events.clipboard.restore_snapshot.assert_called_once_with(["contenu d'origine"], b"token")

    def test_enter_is_sent_after_the_paste_with_no_key_held(self):
        self.assertTrue(self.manager.deliver_transcription("texte dicté", use_auto_enter=True))
        self.assertEqual(self.names()[-2:], ['keyboard.wait_for_modifiers_released', 'keyboard.send_key'])

    def test_clipboard_comes_back_even_if_the_paste_fails(self):
        self.events.keyboard.send_hotkey.side_effect = OSError("SendInput failed")
        self.assertFalse(self.manager.deliver_transcription("texte dicté", use_auto_enter=True))
        self.events.clipboard.restore_snapshot.assert_called_once_with(["contenu d'origine"], b"token")
        self.events.keyboard.send_key.assert_not_called()

    def test_nothing_is_pasted_when_the_copy_fails(self):
        self.events.clipboard.copy_dictation.side_effect = OSError("clipboard busy")
        self.assertFalse(self.manager.deliver_transcription("texte dicté"))
        self.events.keyboard.send_hotkey.assert_not_called()
        self.events.clipboard.restore_snapshot.assert_called_once_with(["contenu d'origine"], None)

    def test_text_is_pasted_even_if_the_old_content_cannot_be_saved_or_put_back(self):
        self.events.clipboard.restore_snapshot.side_effect = OSError("clipboard busy")
        self.assertTrue(self.manager.deliver_transcription("texte dicté"))
        self.events.clipboard.take_snapshot.side_effect = OSError("clipboard busy")
        self.assertTrue(self.manager.deliver_transcription("texte dicté"))


if __name__ == '__main__':
    unittest.main()
