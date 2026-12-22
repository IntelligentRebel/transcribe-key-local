import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

SRC = Path(__file__).parent.parent / 'src'
sys.path.insert(0, str(SRC))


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
                "logging:\n    log_transcriptions: true\n    level: DEBUG\n    file:\n        enabled: true\nwhisper:\n    language: fr\n",
                encoding='utf-8',
            )
            with patch.object(paths, 'get_whisper_key_app_data_path', return_value=legacy_dir), \
                 patch.object(paths, 'get_app_data_path', return_value=new_dir):
                config = ConfigManager()
            self.assertFalse(config.get_logging_config()['log_transcriptions'])
            self.assertFalse(config.get_logging_config()['file']['enabled'])
            self.assertEqual(config.get_logging_config()['level'], 'INFO')
            self.assertEqual(config.get_transcription_config()['language'], 'fr')
            self.assertNotIn('log_transcriptions', (new_dir / 'user_settings.yaml').read_text(encoding='utf-8'))



class TestLogFile(unittest.TestCase):
    def test_log_file_is_off_by_default_and_stale_log_is_deleted(self):
        try:
            import whisper_key.main as main_module
        except Exception as e:
            self.skipTest(f"platform layer unavailable here: {e}")
        import logging
        with tempfile.TemporaryDirectory() as app_dir:
            stale = Path(app_dir) / 'app.log'
            stale.write_text('old technical log', encoding='utf-8')
            config = MagicMock()
            config.get_logging_config.return_value = {
                'level': 'INFO', 'file': {'enabled': False, 'filename': 'app.log'},
                'log_transcriptions': False, 'console': {'enabled': False, 'level': 'WARNING'},
            }
            with patch.object(main_module, 'get_user_app_data_path', return_value=app_dir):
                main_module.setup_logging(config)
            self.assertFalse(stale.exists())
            self.assertFalse(any(isinstance(h, logging.FileHandler) for h in logging.getLogger().handlers))

    def test_defaults_disable_the_log_file(self):
        from ruamel.yaml import YAML
        defaults = YAML().load((SRC / 'whisper_key' / 'config.defaults.yaml').read_text(encoding='utf-8'))
        self.assertFalse(defaults['logging']['file']['enabled'])
        self.assertFalse(defaults['logging']['log_transcriptions'])


if __name__ == '__main__':
    unittest.main()
