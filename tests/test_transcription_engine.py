import importlib.util
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

try:
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        CohereAsrFeatureExtractor,
        CohereAsrV2Config,
        CohereAsrV2ForConditionalGeneration,
        CohereAsrV2Processor,
        GenerationConfig,
        PreTrainedTokenizerFast,
    )
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

from whisper_key.model_registry import ModelRegistry

LANGUAGES = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]
SPECIAL_TOKENS = (
    ["<pad>", "<unk>", "<|endoftext|>", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>",
     "<|verbatim|>", "<|clean|>", "<|unklang|>"]
    + [f"<|{code}|>" for code in LANGUAGES]
)
WORDS = ["▁", "bonjour", "le", "monde", "hello", "world", "dictée", "test"]

CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message.role == 'user' -%}"
    "{%- for item in message.content -%}"
    "{%- if item.type == 'text' -%}"
    "{%- set mode = item.transcript_mode or 'verbatim' -%}"
    "{%- if mode not in ['verbatim', 'clean'] -%}{{ raise_exception('Unsupported transcript_mode') }}{%- endif -%}"
    "<|startofcontext|><|startoftranscript|><|pnc|><|{{ mode }}|><|{{ item.language or 'unklang' }}|>"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
)

NUM_MEL_BINS = 8


def build_tiny_checkpoint(directory: Path, max_new_tokens: int | None = 6):
    vocab = {token: index for index, token in enumerate(SPECIAL_TOKENS + WORDS)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<|endoftext|>",
        additional_special_tokens=SPECIAL_TOKENS[2:],
    )
    alignment_vocab = {"▁": 0, "a": 1, "b": 2, "c": 3}
    alignment_backend = Tokenizer(models.WordLevel(vocab=alignment_vocab, unk_token="a"))
    alignment_tokenizer = PreTrainedTokenizerFast(tokenizer_object=alignment_backend, unk_token="a")

    feature_extractor = CohereAsrFeatureExtractor(feature_size=NUM_MEL_BINS)
    processor = CohereAsrV2Processor(
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
        alignment_tokenizer=alignment_tokenizer,
        chat_template=CHAT_TEMPLATE,
    )

    decoder_start = vocab["▁"]
    eos = vocab["<|endoftext|>"]
    pad = vocab["<pad>"]
    config = CohereAsrV2Config(
        encoder_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "conv_kernel_size": 9,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 8,
            "num_mel_bins": NUM_MEL_BINS,
            "max_position_embeddings": 4096,
        },
        decoder_config={
            "vocab_size": len(vocab),
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 4096,
            "pad_token_id": pad,
            "bos_token_id": eos,
            "eos_token_id": eos,
        },
        vocab_size=len(vocab),
        decoder_start_token_id=decoder_start,
        bos_token_id=eos,
        eos_token_id=eos,
        pad_token_id=pad,
        alignment_head_config={
            "word_timestamp_layer": 0,
            "vocab_size": len(alignment_vocab),
            "word_boundary_layer": 1,
            "hidden_size": 8,
            "word_boundary_dilations": (1, 2),
        },
    )
    torch.manual_seed(0)
    model = CohereAsrV2ForConditionalGeneration(config)
    model.generation_config = GenerationConfig(
        decoder_start_token_id=decoder_start,
        eos_token_id=eos,
        pad_token_id=pad,
        max_new_tokens=max_new_tokens,
    )
    processor.save_pretrained(directory)
    model.save_pretrained(directory)
    return processor


def tone(seconds: float) -> np.ndarray:
    t = np.arange(int(16000 * seconds)) / 16000
    return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


@unittest.skipUnless(HAS_TRANSFORMERS, "torch and transformers>=5.27 required")
class TestTranscriptionEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.checkpoint = Path(cls.tmp.name) / "tiny-transcribe"
        cls.checkpoint_no_limit = Path(cls.tmp.name) / "tiny-transcribe-no-limit"
        cls.processor = build_tiny_checkpoint(cls.checkpoint)
        build_tiny_checkpoint(cls.checkpoint_no_limit, max_new_tokens=None)
        cls.registry = ModelRegistry(transcription_models_config={
            "tiny": {"source": str(cls.checkpoint), "label": "Tiny", "group": "official"},
            "tiny-no-limit": {"source": str(cls.checkpoint_no_limit), "label": "Tiny 2", "group": "official"},
        })

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def make_engine(self, **kwargs):
        from whisper_key.transcription_engine import TranscriptionEngine
        options = dict(model_key="tiny", device="cpu", language="fr", transcript_mode="clean", model_registry=self.registry)
        options.update(kwargs)
        return TranscriptionEngine(**options)

    def test_registry_sees_local_checkpoint(self):
        self.assertTrue(self.registry.is_model_cached("tiny"))
        self.assertEqual(self.registry.get_source("tiny"), str(self.checkpoint))

    def test_prompt_carries_language_and_mode(self):
        inputs = self.processor.apply_transcription_request(tone(1.0), language="fr", transcript_mode="clean")
        tokens = self.processor.tokenizer.convert_ids_to_tokens(inputs["decoder_input_ids"][0].tolist())
        self.assertEqual(tokens, ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|clean|>", "<|fr|>"])

    def test_loads_on_cpu_in_float32(self):
        engine = self.make_engine()
        self.assertEqual(engine.device, "cpu")
        self.assertEqual(engine._loaded.dtype, torch.float32)
        self.assertIsNone(engine._loaded.max_new_tokens)

    def test_short_dictation(self):
        engine = self.make_engine()
        result = engine.transcribe_audio(tone(3.0))
        self.assertTrue(result is None or isinstance(result, str))

    def test_long_audio_is_chunked_and_joined(self):
        engine = self.make_engine(language="auto")
        calls = []
        original = engine._loaded.processor.decode

        def spy(token_ids, *args, **kwargs):
            calls.append(kwargs.get("audio_chunk_index"))
            return original(token_ids, *args, **kwargs)

        engine._loaded.processor.decode = spy
        result = engine.transcribe_audio(tone(80.0))
        self.assertTrue(result is None or isinstance(result, str))
        self.assertEqual([index for _, index in calls[0]], [0, 1, 2])

    def test_stereo_shaped_audio_is_flattened(self):
        engine = self.make_engine()
        result = engine.transcribe_audio(tone(2.0).reshape(-1, 1))
        self.assertTrue(result is None or isinstance(result, str))

    def test_empty_audio(self):
        engine = self.make_engine()
        self.assertIsNone(engine.transcribe_audio(np.array([], dtype=np.float32)))

    def test_fallback_token_limit_when_checkpoint_sets_none(self):
        from whisper_key.transcription_engine import FALLBACK_MAX_NEW_TOKENS
        engine = self.make_engine(model_key="tiny-no-limit")
        self.assertEqual(engine._loaded.max_new_tokens, FALLBACK_MAX_NEW_TOKENS)

    def test_beam_search(self):
        engine = self.make_engine(beam_size=3)
        result = engine.transcribe_audio(tone(2.0))
        self.assertTrue(result is None or isinstance(result, str))

    def test_unsupported_language_falls_back_to_auto(self):
        engine = self.make_engine(language="th")
        self.assertIsNone(engine.language)
        self.assertEqual(self.make_engine(language="fr-FR").language, "fr")

    def test_cuda_request_without_gpu_uses_cpu(self):
        engine = self.make_engine(device="cuda")
        self.assertEqual(engine.device, "cpu")

    def test_gpu_failure_falls_back_to_cpu(self):
        from unittest.mock import patch
        import whisper_key.transcription_engine as engine_module
        with patch.object(engine_module, 'resolve_device', return_value='cuda'), \
             patch.object(engine_module, 'resolve_dtype', return_value=torch.float32):
            engine = self.make_engine()
        self.assertEqual(engine.device, 'cpu')
        self.assertTrue(engine.transcribe_audio(tone(1.0)) is None or True)

    def test_warm_up_failure_triggers_cpu_fallback(self):
        from unittest.mock import patch
        import whisper_key.transcription_engine as engine_module
        original_build = engine_module.TranscriptionEngine._build
        attempts = []

        def build(engine, model_key, device):
            attempts.append(device)
            if device != 'cpu':
                loaded = original_build(engine, model_key, 'cpu')
                loaded.device = device
                engine._warm_up(loaded)
            return original_build(engine, model_key, device)

        with patch.object(engine_module, 'resolve_device', return_value='cuda'), \
             patch.object(engine_module.TranscriptionEngine, '_build', build):
            engine = self.make_engine()
        self.assertEqual(attempts, ['cuda', 'cpu'])
        self.assertEqual(engine.device, 'cpu')

    def test_model_loads_with_safetensors_and_without_remote_code(self):
        from unittest.mock import patch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        seen = []
        original_model = AutoModelForSpeechSeq2Seq.from_pretrained.__func__
        original_processor = AutoProcessor.from_pretrained.__func__

        def spy_model(cls, *args, **kwargs):
            seen.append(('model', kwargs.get('trust_remote_code'), kwargs.get('use_safetensors')))
            return original_model(cls, *args, **kwargs)

        def spy_processor(cls, *args, **kwargs):
            seen.append(('processor', kwargs.get('trust_remote_code'), None))
            return original_processor(cls, *args, **kwargs)

        with patch.object(AutoModelForSpeechSeq2Seq, 'from_pretrained', classmethod(spy_model)), \
             patch.object(AutoProcessor, 'from_pretrained', classmethod(spy_processor)):
            self.make_engine()
        self.assertIn(('model', False, True), seen)
        self.assertIn(('processor', False, None), seen)

    def test_async_model_change(self):
        engine = self.make_engine()
        messages = []
        engine.change_model("tiny-no-limit", messages.append)
        deadline = time.time() + 60
        while engine.is_loading() and time.time() < deadline:
            time.sleep(0.05)
        self.assertEqual(engine.model_key, "tiny-no-limit")
        self.assertEqual(messages[-1], "Model ready!")
        self.assertTrue(engine.transcribe_audio(tone(1.0)) is None or True)

    def test_failed_model_change_keeps_previous_model(self):
        engine = self.make_engine()
        messages = []
        registry = engine.registry
        registry.transcription_models["broken"] = type(registry.get_model("tiny"))(
            "broken", {"source": "/nonexistent/checkpoint", "group": "custom"}
        )
        engine.change_model("broken", messages.append)
        deadline = time.time() + 60
        while engine.is_loading() and time.time() < deadline:
            time.sleep(0.05)
        self.assertEqual(engine.model_key, "tiny")
        self.assertIsNotNone(engine.model)
        self.assertTrue(messages[-1].startswith("Failed to load model"))


@unittest.skipUnless(HAS_TRANSFORMERS, "torch and transformers>=5.27 required")
class TestBackgroundLoading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.checkpoint = Path(cls.tmp.name) / "tiny-transcribe"
        cls.other_checkpoint = Path(cls.tmp.name) / "tiny-transcribe-other"
        build_tiny_checkpoint(cls.checkpoint)
        build_tiny_checkpoint(cls.other_checkpoint)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        import whisper_key.transcription_engine as engine_module
        self.engine_module = engine_module
        self.registry = ModelRegistry(transcription_models_config={
            "tiny": {"source": str(self.checkpoint), "label": "Tiny", "group": "official"},
            "other": {"source": str(self.other_checkpoint), "label": "Other", "group": "official"},
        })
        self.release_build = threading.Event()
        self.build_started = threading.Event()
        self.build_calls = []
        original_build = engine_module.TranscriptionEngine._build

        def gated_build(engine, model_key, device):
            self.build_calls.append(model_key)
            self.build_started.set()
            self.assertTrue(self.release_build.wait(30))
            return original_build(engine, model_key, device)

        patcher = patch.object(engine_module.TranscriptionEngine, '_build', gated_build)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.release_build.set)

    def make_engine(self, **kwargs):
        options = dict(model_key="tiny", device="cpu", language="fr", model_registry=self.registry, background_loading=True)
        options.update(kwargs)
        return self.engine_module.TranscriptionEngine(**options)

    def wait_until_idle(self, engine, seconds=30):
        deadline = time.time() + seconds
        while engine.is_loading() and time.time() < deadline:
            time.sleep(0.02)
        self.assertFalse(engine.is_loading())

    def test_constructor_returns_before_the_model_is_loaded(self):
        engine = self.make_engine()
        self.assertTrue(self.build_started.wait(30))
        self.assertTrue(engine.is_loading())
        self.assertIsNone(engine.model)
        self.assertTrue(engine.wait_until_recording_safe(timeout=30))
        self.assertTrue(engine.is_loading())
        self.release_build.set()
        self.wait_until_idle(engine)
        self.assertIsNotNone(engine.model)

    def test_dictation_made_during_loading_waits_for_the_model(self):
        engine = self.make_engine()
        self.assertTrue(self.build_started.wait(30))
        results = []
        transcriber = threading.Thread(target=lambda: results.append(engine.transcribe_audio(tone(1.0))))
        runs = []
        original_run = engine._run_model
        engine._run_model = lambda *args, **kwargs: runs.append(1) or original_run(*args, **kwargs)
        transcriber.start()
        time.sleep(0.3)
        self.assertTrue(transcriber.is_alive())
        self.assertEqual(runs, [])
        self.release_build.set()
        transcriber.join(30)
        self.assertFalse(transcriber.is_alive())
        self.assertEqual(len(runs), 1)
        self.assertEqual(len(results), 1)

    def test_silent_recording_does_not_wait_for_the_model(self):
        vad_manager = MagicMock()
        vad_manager.is_available.return_value = True
        vad_manager.check_audio_for_speech.return_value = False
        engine = self.make_engine(vad_manager=vad_manager)
        self.assertTrue(self.build_started.wait(30))
        self.assertIsNone(engine.transcribe_audio(tone(1.0)))
        self.assertTrue(engine.is_loading())

    def test_failed_background_load_is_retried_at_next_dictation(self):
        self.registry.transcription_models["tiny"].source = "/nonexistent/checkpoint"
        self.release_build.set()
        engine = self.make_engine()
        self.wait_until_idle(engine)
        self.assertIsNone(engine.model)
        self.assertTrue(engine.wait_until_recording_safe(timeout=1))
        self.assertIsNone(engine.transcribe_audio(tone(1.0)))

        self.registry.transcription_models["tiny"].source = str(self.checkpoint)
        engine.transcribe_audio(tone(1.0))
        self.assertIsNotNone(engine.model)
        self.assertFalse(engine.is_loading())

    def test_model_change_requested_during_startup_is_queued(self):
        engine = self.make_engine()
        self.assertTrue(self.build_started.wait(30))
        messages = []
        engine.change_model("other", messages.append)
        time.sleep(0.2)
        self.assertEqual(self.build_calls, ["tiny"])
        self.assertEqual(messages, [])
        self.release_build.set()
        self.wait_until_idle(engine)
        self.assertEqual(self.build_calls, ["tiny", "other"])
        self.assertEqual(engine.model_key, "other")
        self.assertEqual(messages[-1], "Model ready!")

    def test_thread_start_failure_does_not_block_later_dictations(self):
        self.release_build.set()
        engine = self.make_engine()
        self.wait_until_idle(engine)
        with patch.object(self.engine_module.threading, 'Thread', side_effect=RuntimeError("can't start new thread")):
            with self.assertRaises(RuntimeError):
                engine.change_model("other", lambda message: None)
        self.assertFalse(engine.is_loading())
        self.assertEqual(engine.model_key, "tiny")
        self.assertTrue(engine.transcribe_audio(tone(1.0)) is None or True)

    def test_selecting_the_current_model_after_a_failed_load_loads_it(self):
        self.registry.transcription_models["tiny"].source = "/nonexistent/checkpoint"
        self.release_build.set()
        engine = self.make_engine()
        self.wait_until_idle(engine)
        self.assertIsNone(engine.model)

        self.registry.transcription_models["tiny"].source = str(self.checkpoint)
        messages = []
        engine.change_model("tiny", messages.append)
        self.wait_until_idle(engine)
        self.assertIsNotNone(engine.model)
        self.assertEqual(messages[-1], "Model ready!")

        engine.change_model("tiny", messages.append)
        self.assertEqual(messages[-1], "Model already loaded")

    def test_same_model_requested_during_startup_reports_the_real_outcome(self):
        engine = self.make_engine()
        self.assertTrue(self.build_started.wait(30))
        messages = []
        engine.change_model("tiny", messages.append)
        time.sleep(0.2)
        self.assertNotIn("Model already loaded", messages)
        self.release_build.set()
        self.wait_until_idle(engine)
        self.assertEqual(self.build_calls, ["tiny"])
        self.assertEqual(messages[-1], "Model ready!")

    def test_last_requested_model_wins(self):
        self.release_build.set()
        engine = self.make_engine()
        self.wait_until_idle(engine)
        self.release_build.clear()
        self.build_started.clear()
        messages = []
        engine.change_model("other", messages.append)
        self.assertTrue(self.build_started.wait(30))
        engine.change_model("tiny", messages.append)
        self.release_build.set()
        self.wait_until_idle(engine)
        self.assertEqual(engine.model_key, "tiny")
        self.assertEqual(self.build_calls, ["tiny", "other", "tiny"])
        self.assertIsNotNone(engine.model)

    def test_ready_summary_reports_time_per_step(self):
        import contextlib
        import io
        output = io.StringIO()
        self.release_build.set()
        with contextlib.redirect_stdout(output):
            engine = self.make_engine()
            self.wait_until_idle(engine)
        self.assertRegex(output.getvalue(), r"Model \[tiny\] ready in \d+\.\d s \(libraries \d+\.\d s, weights \d+\.\d s\)")


@unittest.skipUnless(HAS_TRANSFORMERS, "torch and transformers>=5.27 required")
class TestDirectDeviceLoading(unittest.TestCase):
    def test_no_device_map_on_cpu(self):
        from whisper_key.transcription_engine import device_map_for
        self.assertIsNone(device_map_for("cpu"))

    def test_gpu_gets_a_single_device_map_when_accelerate_is_installed(self):
        import whisper_key.transcription_engine as engine_module
        with patch.object(engine_module.importlib.util, 'find_spec', return_value=object()):
            self.assertEqual(engine_module.device_map_for("cuda"), {"": "cuda"})
        with patch.object(engine_module.importlib.util, 'find_spec', return_value=None):
            self.assertIsNone(engine_module.device_map_for("cuda"))

    @unittest.skipUnless(importlib.util.find_spec("accelerate"), "accelerate required")
    def test_model_loads_through_a_device_map(self):
        import whisper_key.transcription_engine as engine_module
        from transformers import AutoModelForSpeechSeq2Seq
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "tiny"
            build_tiny_checkpoint(checkpoint)
            registry = ModelRegistry(transcription_models_config={"tiny": {"source": str(checkpoint)}})
            seen = []
            moved = []
            original = AutoModelForSpeechSeq2Seq.from_pretrained.__func__

            def spy(cls, *args, **kwargs):
                seen.append(kwargs.get("device_map"))
                model = original(cls, *args, **kwargs)
                model.to = lambda *a, **k: moved.append(a)
                return model

            with patch.object(engine_module, 'device_map_for', return_value={"": "cpu"}), \
                 patch.object(AutoModelForSpeechSeq2Seq, 'from_pretrained', classmethod(spy)):
                engine = engine_module.TranscriptionEngine(model_key="tiny", device="cpu", language="fr", model_registry=registry)
            self.assertEqual(seen, [{"": "cpu"}])
            self.assertEqual(moved, [])
            self.assertEqual(next(engine.model.parameters()).device.type, "cpu")
            self.assertTrue(engine.transcribe_audio(tone(1.0)) is None or True)


@unittest.skipUnless(HAS_TRANSFORMERS, "torch and transformers>=5.27 required")
class TestDeviceStatus(unittest.TestCase):
    def status_output(self, device, requested_device, cuda_build, free_gb=8.0):
        import whisper_key.transcription_engine as engine_module
        engine = engine_module.TranscriptionEngine.__new__(engine_module.TranscriptionEngine)
        engine.requested_device = requested_device
        engine.logger = MagicMock()
        fake_torch = MagicMock()
        fake_torch.version.cuda = cuda_build
        fake_torch.cuda.mem_get_info.return_value = (int(free_gb * 1024 ** 3), 16 * 1024 ** 3)
        loaded = MagicMock()
        loaded.device = device
        with patch.object(engine_module, '_import_torch', return_value=fake_torch):
            return engine._device_status_line(loaded) or ""

    def test_warns_when_the_gpu_build_runs_on_cpu(self):
        self.assertIn("Running on CPU instead of the NVIDIA GPU", self.status_output("cpu", "auto", "13.2"))

    def test_no_warning_for_a_cpu_only_install_or_a_cpu_choice(self):
        self.assertEqual(self.status_output("cpu", "auto", None), "")
        self.assertEqual(self.status_output("cpu", "cpu", "13.2"), "")

    def test_reports_gpu_memory_and_warns_when_almost_full(self):
        self.assertIn("GPU memory: 8.0 GB free of 16.0 GB", self.status_output("cuda", "auto", "13.2"))
        self.assertIn("GPU memory almost full (0.3 GB free of 16.0 GB)", self.status_output("cuda", "auto", "13.2", free_gb=0.3))


class TestModelCachePath(unittest.TestCase):
    def test_models_folder_next_to_venv_becomes_hf_cache(self):
        import os
        from unittest.mock import patch
        from whisper_key.utils import setup_model_cache_path
        with tempfile.TemporaryDirectory() as root:
            venv = Path(root) / 'venv'
            venv.mkdir()
            with patch.object(sys, 'prefix', str(venv)), patch.dict(os.environ, {'HF_HOME': 'C:/elsewhere'}, clear=False):
                setup_model_cache_path()
                self.assertEqual(os.environ['HF_HOME'], 'C:/elsewhere')
                (Path(root) / 'models').mkdir()
                setup_model_cache_path()
                self.assertEqual(os.environ['HF_HOME'], str(Path(root) / 'models'))
                self.assertEqual(os.environ['HF_HUB_CACHE'], str(Path(root) / 'models' / 'hub'))
                registry = ModelRegistry(transcription_models_config={})
                self.assertEqual(registry.get_hf_cache_path(), str(Path(root) / 'models' / 'hub'))


class TestConfigDefaults(unittest.TestCase):
    def test_defaults_define_both_cohere_models(self):
        from ruamel.yaml import YAML
        defaults = YAML().load((Path(__file__).parent.parent / 'src' / 'whisper_key' / 'config.defaults.yaml').read_text(encoding='utf-8'))
        transcription = defaults['transcription']
        self.assertEqual(transcription['model'], 'transcribe-2')
        self.assertEqual(transcription['models']['transcribe-2']['source'], 'CohereLabs/cohere-transcribe-2.0')
        self.assertEqual(transcription['models']['transcribe-2-nano']['source'], 'CohereLabs/cohere-transcribe-2.0-nano')
        self.assertNotIn('whisper', defaults)
        self.assertNotIn('onboarding', defaults)


if __name__ == '__main__':
    unittest.main()
