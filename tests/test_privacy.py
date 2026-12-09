import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

SRC = Path(__file__).parent.parent / 'src'
sys.path.insert(0, str(SRC))


class FakeWin32Clipboard(types.ModuleType):
    CF_UNICODETEXT = 13

    def __init__(self):
        super().__init__('win32clipboard')
        self.calls = []
        self.formats = {}

    def OpenClipboard(self):
        self.calls.append('open')

    def EmptyClipboard(self):
        self.calls.append('empty')

    def RegisterClipboardFormat(self, name):
        return self.formats.setdefault(name, 49000 + len(self.formats))

    def SetClipboardData(self, clipboard_format, data):
        self.calls.append(('set', clipboard_format, data))

    def CloseClipboard(self):
        self.calls.append('close')


def load_windows_clipboard(fake):
    with patch.dict(sys.modules, {'win32clipboard': fake}):
        spec = importlib.util.spec_from_file_location(
            'windows_clipboard_under_test', SRC / 'whisper_key' / 'platform' / 'windows' / 'clipboard.py'
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class TestPrivateClipboard(unittest.TestCase):
    def test_text_is_excluded_from_history_and_cloud_sync(self):
        fake = FakeWin32Clipboard()
        load_windows_clipboard(fake).copy_private("mot de passe dicté")
        self.assertEqual(fake.calls[0], 'open')
        self.assertEqual(fake.calls[-1], 'close')
        text_position = fake.calls.index(('set', 13, "mot de passe dicté"))
        for name in ("ExcludeClipboardContentFromMonitorProcessing", "CanIncludeInClipboardHistory", "CanUploadToCloudClipboard"):
            marker = ('set', fake.formats[name], b"\x00\x00\x00\x00")
            self.assertLess(fake.calls.index(marker), text_position)

    def test_clipboard_is_closed_even_when_writing_fails(self):
        fake = FakeWin32Clipboard()

        def broken(clipboard_format, data):
            raise OSError("busy")

        fake.SetClipboardData = broken
        with self.assertRaises(OSError):
            load_windows_clipboard(fake).copy_private("x")
        self.assertEqual(fake.calls[-2:], ['empty', 'close'])

    def test_text_never_lands_without_markers(self):
        fake = FakeWin32Clipboard()
        original = fake.SetClipboardData

        def fail_on_last_marker(clipboard_format, data):
            if clipboard_format == fake.formats.get("CanUploadToCloudClipboard"):
                raise OSError("busy")
            original(clipboard_format, data)

        fake.SetClipboardData = fail_on_last_marker
        with self.assertRaises(OSError):
            load_windows_clipboard(fake).copy_private("secret")
        self.assertNotIn(('set', 13, "secret"), fake.calls)
        self.assertEqual(fake.calls[-2:], ['empty', 'close'])


class TestClipboardRestore(unittest.TestCase):
    def test_original_clipboard_is_restored_even_if_paste_fails(self):
        try:
            import whisper_key.clipboard_manager as clipboard_manager_module
        except Exception as e:
            self.skipTest(f"platform layer unavailable here: {e}")
        from unittest.mock import MagicMock
        manager = clipboard_manager_module.ClipboardManager.__new__(clipboard_manager_module.ClipboardManager)
        manager.logger = MagicMock()
        manager.paste_preserve_clipboard = True
        manager.paste_pre_paste_delay = 0
        manager.paste_clipboard_restore_delay = 0
        manager.paste_keys = ['ctrl', 'v']
        copies = []
        with patch.object(clipboard_manager_module, 'pyperclip') as fake_pyperclip, \
             patch.object(clipboard_manager_module, 'clipboard') as fake_clipboard, \
             patch.object(clipboard_manager_module, 'keyboard') as fake_keyboard:
            fake_pyperclip.paste.return_value = "contenu d'origine"
            fake_clipboard.copy_private.side_effect = copies.append
            fake_keyboard.send_hotkey.side_effect = OSError("SendInput failed")
            self.assertFalse(manager._clipboard_paste("texte dicté"))
        self.assertEqual(copies, ["texte dicté", "contenu d'origine"])

    def test_original_clipboard_is_restored_even_if_copy_fails(self):
        try:
            import whisper_key.clipboard_manager as clipboard_manager_module
        except Exception as e:
            self.skipTest(f"platform layer unavailable here: {e}")
        from unittest.mock import MagicMock
        manager = clipboard_manager_module.ClipboardManager.__new__(clipboard_manager_module.ClipboardManager)
        manager.logger = MagicMock()
        manager.paste_preserve_clipboard = True
        manager.paste_pre_paste_delay = 0
        manager.paste_clipboard_restore_delay = 0
        manager.paste_keys = ['ctrl', 'v']
        restored = []

        def copy_private(text):
            if text == "texte dicté":
                raise OSError("clipboard busy")
            restored.append(text)

        with patch.object(clipboard_manager_module, 'pyperclip') as fake_pyperclip, \
             patch.object(clipboard_manager_module, 'clipboard') as fake_clipboard, \
             patch.object(clipboard_manager_module, 'keyboard') as fake_keyboard:
            fake_pyperclip.paste.return_value = "contenu d'origine"
            fake_clipboard.copy_private.side_effect = copy_private
            self.assertFalse(manager._clipboard_paste("texte dicté"))
            fake_keyboard.send_hotkey.assert_not_called()
        self.assertEqual(restored, ["contenu d'origine"])


class TestWhisperKeyImport(unittest.TestCase):
    def test_transcript_logging_is_not_carried_over(self):
        try:
            from whisper_key.config_manager import ConfigManager
            from whisper_key.platform import paths
        except Exception as e:
            self.skipTest(f"platform layer unavailable here: {e}")

        with tempfile.TemporaryDirectory() as root:
            legacy_dir = Path(root) / 'whisperkey'
            new_dir = Path(root) / 'transcribekey'
            legacy_dir.mkdir()
            new_dir.mkdir()
            (legacy_dir / 'user_settings.yaml').write_text(
                "logging:\n    log_transcriptions: true\n    level: DEBUG\nwhisper:\n    language: fr\n",
                encoding='utf-8',
            )
            with patch.object(paths, 'get_whisper_key_app_data_path', return_value=legacy_dir), \
                 patch.object(paths, 'get_app_data_path', return_value=new_dir):
                config = ConfigManager()
            self.assertFalse(config.get_logging_config()['log_transcriptions'])
            self.assertEqual(config.get_logging_config()['level'], 'DEBUG')
            self.assertEqual(config.get_transcription_config()['language'], 'fr')
            self.assertNotIn('log_transcriptions', (new_dir / 'user_settings.yaml').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
