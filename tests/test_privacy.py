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
        self.assertIn(('set', 13, "mot de passe dicté"), fake.calls)
        for name in ("ExcludeClipboardContentFromMonitorProcessing", "CanIncludeInClipboardHistory", "CanUploadToCloudClipboard"):
            self.assertIn(('set', fake.formats[name], b"\x00\x00\x00\x00"), fake.calls)

    def test_clipboard_is_closed_even_when_writing_fails(self):
        fake = FakeWin32Clipboard()

        def broken(clipboard_format, data):
            raise OSError("busy")

        fake.SetClipboardData = broken
        with self.assertRaises(OSError):
            load_windows_clipboard(fake).copy_private("x")
        self.assertEqual(fake.calls[-1], 'close')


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
