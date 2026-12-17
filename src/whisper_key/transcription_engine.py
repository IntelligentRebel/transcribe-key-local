import gc
import importlib.util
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
LOW_GPU_MEMORY_GB = 1.0

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def _import_torch():
    import torch
    return torch


def _import_model_loaders():
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    return AutoModelForSpeechSeq2Seq, AutoProcessor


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


def device_map_for(device: str) -> Optional[dict]:
    if device == "cpu" or importlib.util.find_spec("accelerate") is None:
        return None
    return {"": device}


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
        self.weights_seconds = 0.0
        self.warm_up_seconds = 0.0


class TranscriptionEngine:
    def __init__(self,
                 model_key: str = "transcribe-2",
                 device: str = "auto",
                 dtype: str = "auto",
                 language: str = None,
                 transcript_mode: str = "clean",
                 beam_size: int = 1,
                 vad_manager=None,
                 model_registry=None,
                 background_loading: bool = False):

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
        self._load_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending_loads = 0
        self._idle = threading.Event()
        self._idle.set()
        self._libraries_ready = threading.Event()
        self._libraries_seconds = None
        self._load_error = None

        self._start_initial_load(background_loading)

    @property
    def model(self):
        return self._loaded.model if self._loaded else None

    @property
    def device(self) -> Optional[str]:
        return self._loaded.device if self._loaded else None

    def is_loading(self) -> bool:
        return not self._idle.is_set()

    def wait_until_recording_safe(self, timeout: Optional[float] = None) -> bool:
        return self._libraries_ready.wait(timeout)

    def _begin_load(self):
        with self._pending_lock:
            self._pending_loads += 1
            self._idle.clear()

    def _end_load(self):
        with self._pending_lock:
            self._pending_loads -= 1
            if self._pending_loads == 0:
                self._idle.set()

    def _start_load_thread(self, target, **kwargs):
        self._begin_load()
        try:
            threading.Thread(target=target, kwargs=kwargs, daemon=True).start()
        except Exception:
            self._end_load()
            raise

    def _start_initial_load(self, background_loading: bool):
        self._announce_loading()
        if background_loading:
            self._start_load_thread(self._initial_load, reraise=False)
        else:
            self._begin_load()
            self._initial_load(reraise=True)

    def _initial_load(self, reraise: bool):
        try:
            with self._load_lock:
                self._load_model()
        except Exception as e:
            if reraise:
                raise
            print(f"   ✗ Model [{self.model_key}] could not be loaded: {e}")
            print("     Loading will be tried again at your next dictation")
        finally:
            self._libraries_ready.set()
            self._end_load()

    def _quiet_transformers(self):
        try:
            from transformers.utils import logging as hf_logging
            hf_logging.set_verbosity_error()
        except Exception:
            pass

    def _prepare_libraries(self):
        if self._libraries_ready.is_set():
            return
        started = time.perf_counter()
        try:
            self._quiet_transformers()
            torch = _import_torch()
            _import_model_loaders()
            self._start_gpu(torch)
        finally:
            self._libraries_seconds = time.perf_counter() - started
            self._libraries_ready.set()

    def _start_gpu(self, torch):
        if (self.requested_device or "auto").lower() not in ("auto", "cuda"):
            return
        try:
            if torch.cuda.is_available():
                torch.zeros(1, device="cuda")
        except Exception as e:
            self.logger.warning(f"GPU start failed: {e}")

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
        model_loader, processor_loader = _import_model_loaders()

        started = time.perf_counter()
        dtype = resolve_dtype(self.requested_dtype, device)
        source = self._get_model_source(model_key)
        processor = self._from_pretrained(processor_loader, source)

        model_options = {"dtype": dtype, "use_safetensors": True}
        device_map = device_map_for(device)
        if device_map:
            model_options["device_map"] = device_map
        model = self._from_pretrained(model_loader, source, **model_options)
        if not device_map:
            model.to(device)
        model.eval()

        loaded = _LoadedModel(processor, model, device, dtype, self._max_new_tokens_for(model))
        loaded.weights_seconds = time.perf_counter() - started
        if device != "cpu":
            warm_up_started = time.perf_counter()
            self._warm_up(loaded)
            loaded.warm_up_seconds = time.perf_counter() - warm_up_started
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

    def _announce_loading(self):
        print(f"🧠 Loading Cohere Transcribe model [{self.model_key}]...")
        if not self._is_model_cached(self.model_key):
            print("Downloading model, this may take a few minutes....")

    def _load_model(self):
        started = time.perf_counter()
        try:
            self._prepare_libraries()
            loaded = self._build_with_fallback(self.model_key)
            with self._swap_lock:
                self._loaded = loaded
            self._load_error = None
            self._print_ready_summary(self.model_key, loaded, time.perf_counter() - started)

        except Exception as e:
            self._load_error = str(e)
            self.logger.error(f"Failed to load transcription model: {e}")
            raise

    def _print_ready_summary(self, model_key: str, loaded: _LoadedModel, total_seconds: float):
        phases = []
        if self._libraries_seconds is not None:
            phases.append(f"libraries {self._libraries_seconds:.1f} s")
            self._libraries_seconds = None
        phases.append(f"weights {loaded.weights_seconds:.1f} s")
        if loaded.warm_up_seconds:
            phases.append(f"warm-up {loaded.warm_up_seconds:.1f} s")

        dtype_name = str(loaded.dtype).replace("torch.", "")
        language_label = self.language or "auto-detect"
        lines = [
            f"   ✓ Model [{model_key}] ready in {total_seconds:.1f} s ({', '.join(phases)})",
            f"   ✓ Running on {describe_device(loaded.device)} with {dtype_name} precision",
            self._device_status_line(loaded),
            f"   ✓ Language: {language_label}, transcript mode: {self.transcript_mode}",
        ]
        print("\n".join(line for line in lines if line))

    def _device_status_line(self, loaded: _LoadedModel) -> Optional[str]:
        try:
            torch = _import_torch()
            if loaded.device == "cuda":
                free_bytes, total_bytes = torch.cuda.mem_get_info()
                free_gb = free_bytes / 1024 ** 3
                total_gb = total_bytes / 1024 ** 3
                if free_gb < LOW_GPU_MEMORY_GB:
                    return (f"   ⚠ GPU memory almost full ({free_gb:.1f} GB free of {total_gb:.1f} GB): "
                            "another app is using the GPU, loading and transcription can be slow")
                return f"   ✓ GPU memory: {free_gb:.1f} GB free of {total_gb:.1f} GB"
            if (loaded.device == "cpu"
                    and (self.requested_device or "auto").lower() in ("auto", "cuda")
                    and torch.version.cuda is not None):
                return ("   ⚠ Running on CPU instead of the NVIDIA GPU (GPU switched off or busy): "
                        "loading and transcription are much slower")
        except Exception as e:
            self.logger.warning(f"Device status unavailable: {e}")
        return None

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
                with self._load_lock:
                    started = time.perf_counter()
                    was_cached = self._is_model_cached(new_model_key)
                    if progress_callback:
                        progress_callback("Loading cached model..." if was_cached else "Downloading model...")

                    self.logger.info(f"Loading transcription model: {new_model_key} (async)")
                    self._prepare_libraries()

                    with self._swap_lock:
                        previous = self._loaded
                        self._loaded = None
                        del previous
                        self._release_memory()
                        try:
                            self._loaded = self._build_with_fallback(new_model_key)
                            self.model_key = new_model_key
                        except Exception:
                            if new_model_key != self.model_key:
                                self._loaded = self._build_with_fallback(self.model_key)
                            raise
                        loaded = self._loaded

                    self._load_error = None
                    self._print_ready_summary(new_model_key, loaded, time.perf_counter() - started)

                self.logger.info(f"Transcription model [{new_model_key}] loaded successfully (async)")
                if progress_callback:
                    progress_callback("Model ready!")

            except Exception as e:
                self.logger.error(f"Failed to load transcription model async: {e}")
                if progress_callback:
                    progress_callback(f"Failed to load model: {e}")
            finally:
                self._end_load()

        self._start_load_thread(_background_loader)

    def _wait_for_model(self) -> bool:
        if self.is_loading():
            print("   ⏳ Model still loading, your recording will be transcribed as soon as it is ready...")
            self._idle.wait()
        if self._loaded is not None:
            return True
        return self._retry_load()

    def _retry_load(self) -> bool:
        self._begin_load()
        try:
            with self._load_lock:
                if self._loaded is None:
                    self._announce_loading()
                    self._load_model()
            return self._loaded is not None
        except Exception as e:
            print(f"   ✗ Model [{self.model_key}] could not be loaded: {e}")
            return False
        finally:
            self._end_load()

    def transcribe_audio(self, audio_data: np.ndarray) -> Optional[str]:
        if audio_data is None or len(audio_data) == 0:
            self.logger.warning("No audio data to transcribe")
            return None

        try:
            if self.vad_manager and self.vad_manager.is_available():
                if not self.vad_manager.check_audio_for_speech(audio_data):
                    print("   ✗ No speech detected, skipping transcription")
                    return None

            if not self._wait_for_model():
                return None

            start_time = time.time()
            audio = np.asarray(audio_data, dtype=np.float32).flatten()

            with self._swap_lock:
                loaded = self._loaded
                if loaded is None:
                    print("   ✗ No model loaded, recording not transcribed")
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
        already_loaded_or_loading = self._loaded is not None or self.is_loading()
        if new_model_key == self.model_key and already_loaded_or_loading:
            if progress_callback:
                progress_callback("Model already loaded")
            return
        self._load_model_async(new_model_key, progress_callback)
