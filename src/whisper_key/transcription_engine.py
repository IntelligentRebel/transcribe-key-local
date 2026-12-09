import gc
import os
import logging
import threading
import time
from typing import Callable, Optional

import numpy as np

SUPPORTED_LANGUAGES = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")
TRANSCRIPT_MODES = ("clean", "verbatim")
DTYPE_NAMES = ("auto", "bfloat16", "float16", "float32")
FALLBACK_MAX_NEW_TOKENS = 512
WARMUP_SECONDS = 1.0
SAMPLE_RATE = 16000

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def _import_torch():
    import torch
    return torch


def resolve_device(requested: str) -> str:
    torch = _import_torch()
    requested = (requested or "auto").lower()
    cuda_ok = torch.cuda.is_available()
    mps_ok = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()

    if requested in ("auto", "cuda") and cuda_ok:
        return "cuda"
    if requested in ("auto", "mps") and mps_ok:
        return "mps"
    if requested == "cuda":
        if torch.version.cuda is None:
            print("   ✗ This PyTorch build has no CUDA support, re-run the installer to get the CUDA build")
        else:
            print("   ✗ CUDA not available (update the NVIDIA driver?), using CPU")
    elif requested not in ("auto", "cpu"):
        print(f"   ✗ Device '{requested}' not available, using CPU")
    return "cpu"


def resolve_dtype(requested: str, device: str):
    torch = _import_torch()
    requested = (requested or "auto").lower()
    if requested not in DTYPE_NAMES:
        requested = "auto"
    if requested != "auto":
        if device == "cpu" and requested != "float32":
            return torch.float32
        return getattr(torch, requested)
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.float16
    return torch.float32


def normalize_language(language: Optional[str]) -> Optional[str]:
    if not language or str(language).lower() == "auto":
        return None
    code = str(language).lower().split("-")[0].split("_")[0]
    if code in SUPPORTED_LANGUAGES:
        return code
    logging.getLogger(__name__).warning(f"Language '{language}' not supported by Cohere Transcribe, using auto-detection")
    print(f"   ✗ Language '{language}' not supported (supported: {', '.join(SUPPORTED_LANGUAGES)}), using auto-detection")
    return None


def normalize_transcript_mode(mode: Optional[str]) -> str:
    mode = (mode or "clean").lower()
    return mode if mode in TRANSCRIPT_MODES else "clean"


def describe_device(device: str) -> str:
    if device == "cuda":
        torch = _import_torch()
        return f"GPU ({torch.cuda.get_device_name(0)})"
    if device == "mps":
        return "GPU (Apple Metal)"
    return "CPU"


class _LoadedModel:
    def __init__(self, processor, model, device: str, dtype, max_new_tokens: Optional[int]):
        self.processor = processor
        self.model = model
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens


class TranscriptionEngine:
    def __init__(self,
                 model_key: str = "transcribe-2",
                 device: str = "auto",
                 dtype: str = "auto",
                 language: str = None,
                 transcript_mode: str = "clean",
                 beam_size: int = 1,
                 vad_manager=None,
                 model_registry=None):

        self.model_key = model_key
        self.requested_device = device
        self.requested_dtype = dtype
        self.language = normalize_language(language)
        self.transcript_mode = normalize_transcript_mode(transcript_mode)
        self.beam_size = max(1, int(beam_size or 1))
        self.registry = model_registry
        self.vad_manager = vad_manager
        self.logger = logging.getLogger(__name__)

        self._loaded = None
        self._swap_lock = threading.Lock()
        self._loading_thread = None

        self._quiet_transformers()
        self._load_model()

    @property
    def model(self):
        return self._loaded.model if self._loaded else None

    @property
    def device(self) -> Optional[str]:
        return self._loaded.device if self._loaded else None

    def _quiet_transformers(self):
        try:
            from transformers.utils import logging as hf_logging
            hf_logging.set_verbosity_error()
        except Exception:
            pass

    def _get_model_source(self, model_key: str) -> str:
        if self.registry:
            return self.registry.get_source(model_key)
        return model_key

    def _is_model_cached(self, model_key: str) -> bool:
        if self.registry:
            return self.registry.is_model_cached(model_key)
        return False

    def _set_progress_bars(self, enabled: bool):
        try:
            from transformers.utils import logging as hf_logging
            if enabled:
                hf_logging.enable_progress_bar()
            else:
                hf_logging.disable_progress_bar()
        except Exception:
            pass

    def _from_pretrained(self, loader, source: str, **kwargs):
        kwargs["trust_remote_code"] = False
        self._set_progress_bars(False)
        try:
            return loader.from_pretrained(source, local_files_only=True, **kwargs)
        except OSError:
            self._set_progress_bars(True)
            return loader.from_pretrained(source, **kwargs)
        finally:
            self._set_progress_bars(True)

    def _build(self, model_key: str, device: str) -> _LoadedModel:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        dtype = resolve_dtype(self.requested_dtype, device)
        source = self._get_model_source(model_key)
        processor = self._from_pretrained(AutoProcessor, source)
        model = self._from_pretrained(AutoModelForSpeechSeq2Seq, source, dtype=dtype, use_safetensors=True)
        model.to(device)
        model.eval()
        loaded = _LoadedModel(processor, model, device, dtype, self._max_new_tokens_for(model))
        if device != "cpu":
            self._warm_up(loaded)
        return loaded

    def _max_new_tokens_for(self, model) -> Optional[int]:
        generation_config = getattr(model, "generation_config", None)
        if generation_config is None:
            return FALLBACK_MAX_NEW_TOKENS
        if generation_config.max_new_tokens:
            return None
        if generation_config.max_length and generation_config.max_length > 64:
            return None
        return FALLBACK_MAX_NEW_TOKENS

    def _build_with_fallback(self, model_key: str) -> _LoadedModel:
        device = resolve_device(self.requested_device)
        if device == "cpu":
            return self._build(model_key, "cpu")
        failure = None
        try:
            return self._build(model_key, device)
        except Exception as e:
            failure = str(e)
        self.logger.error(f"Loading on {device} failed, retrying on CPU: {failure}")
        print(f"   ✗ Loading on GPU failed ({failure}), falling back to CPU")
        self._release_memory()
        return self._build(model_key, "cpu")

    def _load_model(self):
        try:
            print(f"🧠 Loading Cohere Transcribe model [{self.model_key}]...")
            if not self._is_model_cached(self.model_key):
                print("Downloading model, this may take a few minutes....")

            self._loaded = self._build_with_fallback(self.model_key)

            dtype_name = str(self._loaded.dtype).replace("torch.", "")
            language_label = self.language or "auto-detect"
            print(f"   ✓ Model [{self.model_key}] ready!")
            print(f"   ✓ Running on {describe_device(self._loaded.device)} with {dtype_name} precision")
            print(f"   ✓ Language: {language_label}, transcript mode: {self.transcript_mode}")

        except Exception as e:
            self.logger.error(f"Failed to load transcription model: {e}")
            raise

    def _warm_up(self, loaded: _LoadedModel):
        silence = np.zeros(int(SAMPLE_RATE * WARMUP_SECONDS), dtype=np.float32)
        self._run_model(loaded, silence, language="en", max_new_tokens=4)

    def _release_memory(self):
        gc.collect()
        try:
            torch = _import_torch()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _run_model(self, loaded: _LoadedModel, audio: np.ndarray, language=None, max_new_tokens=None) -> str:
        torch = _import_torch()
        inputs = loaded.processor.apply_transcription_request(
            audio,
            language=language,
            transcript_mode=self.transcript_mode,
        ).to(loaded.device, dtype=loaded.dtype)

        generate_kwargs = {}
        if self.beam_size > 1:
            generate_kwargs["num_beams"] = self.beam_size
        limit = max_new_tokens or loaded.max_new_tokens
        if limit:
            generate_kwargs["max_new_tokens"] = limit

        with torch.inference_mode():
            outputs = loaded.model.generate(**inputs, **generate_kwargs)

        texts = loaded.processor.decode(
            outputs,
            skip_special_tokens=True,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
        return texts[0] if texts else ""

    def _load_model_async(self,
                          new_model_key: str,
                          progress_callback: Optional[Callable[[str], None]] = None):
        def _background_loader():
            try:
                was_cached = self._is_model_cached(new_model_key)
                if progress_callback:
                    progress_callback("Loading cached model..." if was_cached else "Downloading model...")

                self.logger.info(f"Loading transcription model: {new_model_key} (async)")

                with self._swap_lock:
                    previous = self._loaded
                    self._loaded = None
                    del previous
                    self._release_memory()
                    try:
                        self._loaded = self._build_with_fallback(new_model_key)
                        self.model_key = new_model_key
                    except Exception:
                        self._loaded = self._build_with_fallback(self.model_key)
                        raise

                self.logger.info(f"Transcription model [{new_model_key}] loaded successfully (async)")
                if progress_callback:
                    progress_callback("Model ready!")

            except Exception as e:
                self.logger.error(f"Failed to load transcription model async: {e}")
                if progress_callback:
                    progress_callback(f"Failed to load model: {e}")
            finally:
                self._loading_thread = None

        if self._loading_thread and self._loading_thread.is_alive():
            self.logger.warning("Model loading already in progress, ignoring new request")
            return

        self._loading_thread = threading.Thread(target=_background_loader, daemon=True)
        self._loading_thread.start()

    def is_loading(self) -> bool:
        return self._loading_thread is not None and self._loading_thread.is_alive()

    def transcribe_audio(self, audio_data: np.ndarray) -> Optional[str]:
        if self._loaded is None:
            return None

        if audio_data is None or len(audio_data) == 0:
            self.logger.warning("No audio data to transcribe")
            return None

        try:
            if self.vad_manager and self.vad_manager.is_available():
                if not self.vad_manager.check_audio_for_speech(audio_data):
                    print("   ✗ No speech detected, skipping transcription")
                    return None

            start_time = time.time()
            audio = np.asarray(audio_data, dtype=np.float32).flatten()

            with self._swap_lock:
                loaded = self._loaded
                if loaded is None:
                    return None
                transcribed_text = self._run_model(loaded, audio, language=self.language).strip()

            transcription_time = time.time() - start_time
            audio_seconds = len(audio) / SAMPLE_RATE
            print(f"   ✓ Transcription completed in {transcription_time:.1f} seconds")
            self.logger.info(
                f"Transcription complete. Language: {self.language or 'auto'} - "
                f"Audio: {audio_seconds:.1f}s - Time: {transcription_time:.2f}s"
            )

            if transcribed_text:
                return transcribed_text
            self.logger.info("Transcription was empty")
            return None

        except Exception as e:
            self.logger.error(f"Transcription failed: {e}", exc_info=True)
            return None

    def change_model(self,
                     new_model_key: str,
                     progress_callback: Optional[Callable[[str], None]] = None):
        if new_model_key == self.model_key:
            if progress_callback:
                progress_callback("Model already loaded")
            return
        self._load_model_async(new_model_key, progress_callback)
