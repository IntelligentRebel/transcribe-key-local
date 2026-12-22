import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

try:
    import whisper_key.audio_recorder as recorder_module
    from whisper_key.hotkey_listener import HotkeyListener
    from whisper_key.state_manager import StateManager
    IMPORT_ERROR = None
except Exception as error:
    IMPORT_ERROR = error

BLOCK = 256


class FakeStream:
    opened = []

    def __init__(self, callback, **options):
        self.callback = callback
        self.active = True
        self.closed = False
        FakeStream.opened.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *details):
        self.closed = True

    def speak(self, value, blocks=100):
        for _ in range(blocks):
            self.callback(np.full((BLOCK, 1), value, dtype=np.float32), BLOCK, None, None)


@unittest.skipIf(IMPORT_ERROR, f"platform layer unavailable here: {IMPORT_ERROR}")
class DictationFlowTests(unittest.TestCase):
    def setUp(self):
        FakeStream.opened = []
        fake_sd = MagicMock()
        fake_sd.InputStream = FakeStream
        fake_sd.sleep.side_effect = lambda milliseconds: time.sleep(milliseconds / 1000)
        fake_sd.query_devices.return_value = {'max_input_channels': 1, 'hostapi': 0, 'default_samplerate': 16000, 'name': 'Micro'}
        fake_sd.query_hostapis.return_value = {'name': 'Windows DirectSound'}
        for patcher in (patch.object(recorder_module, 'sd', fake_sd), patch('builtins.print')):
            patcher.start()
            self.addCleanup(patcher.stop)

        self.events = []
        self.release_transcription = threading.Event()
        self.release_transcription.set()
        self.engine = MagicMock()
        self.engine.transcribe_audio.side_effect = self.transcribe
        self.clipboard = MagicMock()
        self.clipboard.deliver_transcription.side_effect = lambda text, enter: self.events.append((text, enter)) or True
        postprocessor = MagicMock()
        postprocessor.process.side_effect = lambda text: text
        devices = MagicMock()
        devices.ready_to_record.return_value = True
        devices.update.return_value = False
        config = MagicMock()
        config.get_logging_config.return_value = {}
        self.sounds = MagicMock()
        self.tray = MagicMock()
        self.manager = StateManager(
            audio_recorder=None, transcription_engine=self.engine, clipboard_manager=self.clipboard,
            config_manager=config, vad_manager=MagicMock(), text_postprocessor=postprocessor,
            audio_devices=devices, audio_feedback=self.sounds, voice_command_manager=MagicMock())
        self.recorder = recorder_module.AudioRecorder(
            on_vad_event=self.manager.handle_vad_event, vad_manager=MagicMock(is_available=lambda: False), device=1,
            on_max_duration_reached=self.manager.handle_max_recording_duration_reached,
            on_recording_error=self.manager.handle_recording_error)
        self.manager.attach_components(self.recorder, self.tray)

    def transcribe(self, audio):
        self.assertTrue(self.release_transcription.wait(10))
        return f"dictée {audio.flat[0]:.0f}, {len(audio) / 16000:.1f} s"

    def wait_for(self, condition, seconds=5):
        deadline = time.time() + seconds
        while not condition() and time.time() < deadline:
            time.sleep(0.005)
        self.assertTrue(condition())

    def start(self):
        already_opened = len(FakeStream.opened)
        self.manager.start_recording()
        self.wait_for(lambda: len(FakeStream.opened) > already_opened)
        return FakeStream.opened[-1]

    def tray_states(self):
        states = [call.args[0] for call in self.tray.update_state.call_args_list]
        return [state for index, state in enumerate(states) if index == 0 or states[index - 1] != state]

    def test_a_dictation_is_transcribed_and_pasted(self):
        stream = self.start()
        stream.speak(1)
        self.assertTrue(self.manager.stop_recording(use_auto_enter=True))
        self.wait_for(lambda: self.events and not self.manager.is_processing)
        self.assertEqual(self.events, [("dictée 1, 1.6 s", True)])
        self.assertTrue(stream.closed)
        self.wait_for(lambda: self.tray_states() == ["recording", "processing", "idle"])
        self.engine.wake_up.assert_called_once_with()

    def test_the_next_dictation_can_start_while_the_first_is_transcribed(self):
        self.release_transcription.clear()
        self.start().speak(1)
        started = time.perf_counter()
        self.manager.stop_recording()
        self.assertLess(time.perf_counter() - started, 1.0)
        second = self.start()
        self.assertEqual(self.manager.get_current_state(), "recording")
        second.speak(2)
        self.manager.stop_recording(use_auto_enter=True)
        self.assertEqual(self.events, [])
        self.release_transcription.set()
        self.wait_for(lambda: len(self.events) == 2)
        self.assertEqual(self.events, [("dictée 1, 1.6 s", False), ("dictée 2, 1.6 s", True)])

    def test_cancelling_the_second_recording_keeps_the_first_dictation(self):
        self.release_transcription.clear()
        self.start().speak(1)
        self.manager.stop_recording()
        self.start().speak(2)
        self.assertTrue(self.manager.cancel_recording_hotkey_pressed())
        self.release_transcription.set()
        self.wait_for(lambda: not self.manager.is_processing)
        self.assertEqual([text for text, _ in self.events], ["dictée 1, 1.6 s"])

    def test_command_mode_belongs_to_its_own_recording(self):
        self.release_transcription.clear()
        self.manager.start_command_recording()
        self.wait_for(lambda: FakeStream.opened)
        FakeStream.opened[-1].speak(1)
        self.manager.stop_recording()
        self.start().speak(2)
        self.manager.stop_recording()
        self.release_transcription.set()
        self.wait_for(lambda: not self.manager.is_processing)
        self.manager.voice_command_manager.match_command.assert_called_once_with("dictée 1, 1.6 s")
        self.assertEqual([text for text, _ in self.events], ["dictée 2, 1.6 s"])

    def test_audio_that_arrives_just_after_the_stop_is_kept(self):
        stream = self.start()
        stream.speak(1)
        stopper = threading.Thread(target=self.manager.stop_recording)
        stopper.start()
        self.wait_for(lambda: not self.recorder.is_recording)
        stream.speak(1, blocks=1)
        stopper.join(5)
        self.wait_for(lambda: self.engine.transcribe_audio.called)
        self.assertEqual(len(self.engine.transcribe_audio.call_args.args[0]), 101 * BLOCK)
        stream.speak(1, blocks=1)
        self.assertEqual(len(self.recorder.audio_data), 101)

    def test_an_unplugged_microphone_does_not_lose_the_dictation(self):
        stream = self.start()
        stream.speak(1)
        stream.active = False
        self.wait_for(lambda: self.events)
        self.assertEqual(self.events, [("dictée 1, 1.6 s", False)])
        self.wait_for(lambda: not self.manager._recorder_busy() and not self.manager.is_processing)
        self.manager.refresh_audio_devices()
        self.assertEqual(self.tray_states()[-1], "idle")
        self.start()

    def test_a_microphone_that_fails_at_once_is_signalled_by_a_sound(self):
        self.start().active = False
        self.wait_for(lambda: self.sounds.play_cancel_sound.called)
        self.engine.transcribe_audio.assert_not_called()
        self.assertFalse(self.manager.is_processing)

    def test_a_failed_transcription_is_signalled_and_the_next_one_works(self):
        self.engine.transcribe_audio.side_effect = [RuntimeError("the GPU does not answer"), "ça remarche"]
        self.start().speak(1)
        self.manager.stop_recording()
        self.wait_for(lambda: self.sounds.play_cancel_sound.called and not self.manager.is_processing)
        self.start().speak(1)
        self.manager.stop_recording()
        self.wait_for(lambda: self.events == [("ça remarche", False)])

    def test_maximum_duration_transcribes_once(self):
        self.recorder.max_duration = 0.2
        self.start().speak(1)
        self.wait_for(lambda: self.events)
        self.assertFalse(self.manager.stop_recording())
        time.sleep(0.1)
        self.assertEqual(self.events, [("dictée 1, 1.6 s", False)])

    def test_closing_the_app_finishes_the_last_dictation(self):
        self.release_transcription.clear()
        self.start().speak(1)
        self.manager.stop_recording()
        threading.Timer(0.3, self.release_transcription.set).start()
        self.manager.shutdown()
        self.assertEqual(self.events, [("dictée 1, 1.6 s", False)])
        self.wait_for(lambda: not self.manager._dictation_worker.is_alive())

    def test_closing_the_app_waits_for_a_recording_that_is_being_handed_over(self):
        self.start().speak(1)
        hand_over = self.manager._submit_dictation

        def slow_hand_over(*args, **kwargs):
            time.sleep(0.3)
            hand_over(*args, **kwargs)

        self.manager._submit_dictation = slow_hand_over
        stopper = threading.Thread(target=self.manager.stop_recording)
        stopper.start()
        self.wait_for(lambda: self.manager._audio_transition and not self.recorder.is_recording)
        self.manager.shutdown()
        self.assertEqual(self.events, [("dictée 1, 1.6 s", False)])

    def test_closing_the_app_does_not_wait_forever(self):
        self.release_transcription.clear()
        self.start().speak(1)
        self.manager.stop_recording()
        with patch.object(StateManager, 'SHUTDOWN_WAIT_SECONDS', 0.2):
            started = time.perf_counter()
            self.manager.shutdown()
            self.assertLess(time.perf_counter() - started, 1.0)

    def test_a_model_change_waits_for_the_dictation(self):
        self.release_transcription.clear()
        self.engine.model_key = "transcribe-2"
        self.start().speak(1)
        self.manager.stop_recording()
        self.assertTrue(self.manager.request_model_change("transcribe-2-nano"))
        self.engine.change_model.assert_not_called()
        self.release_transcription.set()
        self.wait_for(lambda: self.engine.change_model.called)
        self.assertEqual(len(self.events), 1)
        self.assertEqual(self.engine.change_model.call_args.args[0], "transcribe-2-nano")

    def test_many_quick_dictations_all_arrive_in_order(self):
        for number in range(1, 13):
            self.start().speak(number, blocks=63)
            self.assertTrue(self.manager.stop_recording())
        self.wait_for(lambda: not self.manager.is_processing, 10)
        self.assertEqual([text for text, _ in self.events], [f"dictée {number}, 1.0 s" for number in range(1, 13)])


@unittest.skipIf(IMPORT_ERROR, f"platform layer unavailable here: {IMPORT_ERROR}")
class HotkeySafetyTests(unittest.TestCase):
    def test_a_failing_action_does_not_stop_the_hotkeys(self):
        state_manager = MagicMock()
        state_manager.audio_recorder.get_recording_status.return_value = False
        state_manager.start_recording.side_effect = RuntimeError("audio driver error")
        with patch('whisper_key.hotkey_listener.hotkeys') as hotkeys, \
             patch('whisper_key.hotkey_listener.crash_log') as crash_log:
            listener = HotkeyListener(state_manager, "ctrl+win", "")
            press = hotkeys.register.call_args.args[0][0][1]
            listener.logger = MagicMock()
            press()
            crash_log.record_error.assert_called_once()


try:
    from whisper_key import voice_activity_detection as vad_module
    HAS_TEN_VAD = vad_module.HAS_TEN_VAD
    vad_module.TenVad()
except Exception:
    HAS_TEN_VAD = False


@unittest.skipUnless(HAS_TEN_VAD, "ten-vad needed")
class SpeechCheckTests(unittest.TestCase):
    def setUp(self):
        self.vad = vad_module.VadManager()

    def test_silence_is_refused(self):
        self.assertFalse(self.vad.check_audio_for_speech(np.zeros(16000 * 3, dtype=np.float32)))

    def test_the_check_stops_at_the_first_speech(self):
        processed = []

        class CountingVad:
            def process(self, chunk):
                processed.append(len(chunk))
                return (0.9 if len(processed) > 50 else 0.1), 0

        with patch.object(vad_module, 'TenVad', CountingVad):
            self.assertTrue(self.vad.check_audio_for_speech(np.zeros((16000 * 60, 1), dtype=np.float32)))
        self.assertLess(len(processed), 60)


if __name__ == '__main__':
    unittest.main()
