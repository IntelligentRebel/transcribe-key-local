import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))


def make_listener(recording, **overrides):
    try:
        import whisper_key.hotkey_listener as hotkey_listener_module
    except Exception as e:
        raise unittest.SkipTest(f"platform layer unavailable here: {e}")
    state_manager = MagicMock()
    state_manager.audio_recorder.get_recording_status.return_value = recording
    options = dict(
        state_manager=state_manager,
        recording_hotkey="ctrl+win",
        stop_key="",
        auto_send_key="shift+win",
        cancel_combination="esc",
        command_hotkey="alt+win",
        recording_mode="toggle",
    )
    options.update(overrides)
    with patch.object(hotkey_listener_module, 'hotkeys') as fake_hotkeys:
        listener = hotkey_listener_module.HotkeyListener(**options)
        registered = fake_hotkeys.register.call_args[0][0]
    return listener, state_manager, registered


class TestToggleHotkeys(unittest.TestCase):
    def test_no_lone_modifier_is_registered_by_default(self):
        listener, _, registered = make_listener(recording=False)
        combos = [binding[0] for binding in registered]
        self.assertNotIn("ctrl", combos)
        self.assertNotIn("alt", combos)
        self.assertIn("ctrl+win", combos)
        self.assertIn("shift+win", combos)

    def test_recording_hotkey_starts_then_stops(self):
        listener, state_manager, _ = make_listener(recording=False)
        listener._standard_hotkey_pressed()
        state_manager.start_recording.assert_called_once()
        state_manager.stop_recording.assert_not_called()

        state_manager.audio_recorder.get_recording_status.return_value = True
        listener._standard_hotkey_pressed()
        state_manager.stop_recording.assert_not_called()
        listener._arm_keys_on_release()
        listener._standard_hotkey_pressed()
        state_manager.stop_recording.assert_called_once_with()
        state_manager.start_recording.assert_called_once()

    def test_command_hotkey_also_toggles(self):
        listener, state_manager, _ = make_listener(recording=True)
        listener._command_hotkey_pressed()
        state_manager.stop_recording.assert_called_once_with()
        state_manager.start_command_recording.assert_not_called()

    def test_auto_send_stops_with_enter(self):
        listener, state_manager, _ = make_listener(recording=True)
        listener._auto_send_key_pressed()
        state_manager.stop_recording.assert_called_once_with(use_auto_enter=True)

    def test_push_to_talk_keeps_its_behaviour(self):
        listener, state_manager, _ = make_listener(recording=True, recording_mode="push_to_talk")
        listener._standard_hotkey_pressed()
        state_manager.start_recording.assert_called_once()
        state_manager.stop_recording.assert_not_called()

    def test_explicit_stop_key_still_works(self):
        listener, state_manager, registered = make_listener(recording=True, stop_key="ctrl")
        self.assertIn("ctrl", [binding[0] for binding in registered])
        listener._stop_key_pressed()
        state_manager.stop_recording.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
