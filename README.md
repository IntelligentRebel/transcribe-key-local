# Transcribe Key - Local Speech-to-Text with Cohere Transcribe 2.0

Global hotkeys to record speech and transcribe directly to your cursor, fully offline.

This is a fork of [Whisper Key](https://github.com/PinW/whisper-key-local) by Pin Wang that swaps the Whisper engine (faster-whisper) for [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), released on December 7, 2026 under Apache 2.0. Everything else (hotkeys, auto-paste, voice commands, VAD, tray menu) comes from Whisper Key.

## Why Cohere Transcribe 2.0

- **Accuracy**: Cohere reports a 4.39% average English word error rate on the Hugging Face Open ASR Leaderboard, the best open-weight score at release, well below Whisper Large V3. See the [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) for per-language results.
- **Clean mode**: `transcript_mode: clean` (default here) drops fillers ("uh", "euh") and stutters, which is what you want for dictation. Switch to `verbatim` to keep them.
- **Two sizes**: Transcribe 2.0 (2B parameters, 4.3 GB in bfloat16) and Transcribe 2.0 Nano (450M, 0.9 GB) for CPU-only machines. Switch from the tray menu.
- **14 languages**: ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh, with automatic detection, including mixed-language speech.

Trade-offs versus Whisper: 14 languages instead of 99, and no `initial_prompt` or `hotwords` (the model has no prompting). Use `post_processing.corrections` for names it keeps mishearing.

## ✨ Features

- **Global Hotkey**: Start recording speech from any app
- **Auto-Paste**: Transcribe directly to cursor
- **Auto-Send**: Optionally auto-send with ENTER keypress
- **Local/Offline**: Voice data never leaves your computer (the model is downloaded once from Hugging Face)
- **GPU**: NVIDIA CUDA through PyTorch, Apple Silicon through Metal; never switches to the CPU on its own
- **Cross-platform**: Works on Windows and macOS
- **Voice Commands**: Trigger shortcuts, text snippets, and shell commands by voice — [docs](docs/voice-commands.md)
- **Configurable**: Customize hotkeys, models, and [much more](#️-configuration)

## 🚀 Quick Start

### Windows

1. Install [Python](https://www.python.org/downloads/) 3.12 or 3.13 if you don't have it (the `py` launcher must work).
2. Download [`transcribe-key.bat`](https://github.com/IntelligentRebel/transcribe-key-local/raw/master/transcribe-key.bat) and double-click it. Run it again any time to update.

The installer asks where to install and suggests the drive with the most free space (about 12 GB needed). Everything goes in that one folder: the Python environment, PyTorch with CUDA when it finds an NVIDIA GPU (CPU build otherwise), the models and the temporary downloads, so nothing large lands on `C:` unless you pick it. It then adds a "Transcribe Key" shortcut to the desktop and Start menu. Run it again to update: it remembers the folder. To uninstall, delete that folder and the shortcuts.

To remove the original Whisper Key Windows app afterwards (its private Python in `%LOCALAPPDATA%\pyapp`, its Whisper models and settings), run [`uninstall-whisper-key.bat`](https://github.com/IntelligentRebel/transcribe-key-local/raw/master/uninstall-whisper-key.bat). It lists everything with sizes and deletes only after you confirm.

If you used Whisper Key before, your hotkeys, audio, clipboard and post-processing settings, your language and your voice commands are imported on first launch. Quit Whisper Key before starting Transcribe Key: both use the same default hotkeys.

### macOS / from source

```bash
git clone https://github.com/IntelligentRebel/transcribe-key-local.git
cd transcribe-key-local
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
transcribe-key
```

On Windows from source, install PyTorch with CUDA first (`pip install torch --index-url https://download.pytorch.org/whl/cu132`), otherwise pip installs the CPU build.

## 🎤 Basic Usage

| Hotkey | Windows | macOS |
|--------|---------|-------|
| Start recording | `Ctrl+Win` | `Fn+Ctrl` |
| Stop & transcribe | `Ctrl+Win` again | `Fn` |
| Stop & auto-send | `Shift+Win` | `Option` |
| Cancel recording | `Esc` | `Shift` |
| Voice command mode | `Alt+Win` (again to stop) | `Fn+Command` |

On Windows no lone modifier stops the recording, so `Ctrl+Tab` or `Alt+Tab` while you dictate does not cut it. Set `hotkey.stop_key: ctrl` to get the original single-key stop back.

Open the system tray / menu bar icon to:
- Toggle auto-paste vs clipboard-only
- Change transcription model
- Select audio device

## 🗣️ Voice Commands

Speak trigger phrases to run shell commands and more. Define in:
- **Windows:** `%APPDATA%\transcribekey\commands.yaml`
- **macOS:** `~/.transcribekey/commands.yaml`

```yaml
commands:
  # Send a keyboard shortcut
  - trigger: "undo"
    hotkey: "ctrl+z"
  # Deliver pre-written text
  - trigger: "my email"
    type: "user@example.com"
  # Run a shell command
  - trigger: "open notepad"
    run: 'notepad.exe'
```

See the **[Voice Commands Guide](docs/voice-commands.md)** for full details.

## ⚡ GPU Acceleration

The model runs on the NVIDIA GPU (Apple Silicon through Metal on a Mac). If the GPU is unavailable or loading fails there, Transcribe Key says why and transcribes nothing: it never switches to the CPU on its own. To run on the CPU on purpose, set `transcription.device: cpu` (much slower, prefer Nano).

Transformers' Hub kernels are turned off: no layer code is downloaded from Hugging Face at load time, only the model weights the first time.

Transcribe 2.0 needs about 4.5 GB of VRAM in bfloat16, Nano about 1 GB. On CPU, prefer Nano.

The model loads in the background at startup. Hotkeys work as soon as PyTorch is loaded; if you dictate before the model is ready, the text appears once it is. The console then shows where the time went, for example `ready in 7.4 s (libraries 3.1 s, weights 3.6 s, warm-up 0.7 s)`, and the free GPU memory.

If the console says the NVIDIA GPU is not available, switch G-Helper out of Eco mode or update the NVIDIA driver, then dictate again: loading is retried as soon as you start a recording. If it says the PyTorch build has no CUDA support, run `transcribe-key.bat` again.

## 🔁 When something goes wrong

You can start the next recording while the previous one is still being transcribed; texts are pasted in order. If the microphone is unplugged, what was recorded is transcribed. If the GPU runs out of memory or stops answering, the same recording is tried again, in smaller parts or after a reload. The cancel sound means that a dictation failed: the console says why.

## 🩺 If Transcribe Key closes by itself

Look at `crash.log` in the settings folder (`%APPDATA%\transcribekey`, `~/.transcribekey` on macOS). It is always on and only holds technical lines: each start and stop with its reason, where unhandled errors happened (their messages are left out unless they come from Windows, PortAudio, CUDA or PyTorch), the Python stack of every thread when a native crash happens, and a summary of Windows crash dumps of the app. A `START` line with no matching `STOP` means the app crashed or was killed. For more context, also turn on `logging.file.enabled` to get `app.log`.

## ⚙️ Configuration

Local settings at:
- **Windows:** `%APPDATA%\transcribekey\user_settings.yaml`
- **macOS:** `~/.transcribekey/user_settings.yaml`

Delete this file and restart app to reset to defaults.

| Option | Default | Notes |
|--------|---------|-------|
| **Transcription** |||
| `transcription.model` | `transcribe-2` | `transcribe-2` or `transcribe-2-nano`, or any model added in `transcription.models` |
| `transcription.device` | `cuda` / `mps` | cuda, mps or cpu. The model runs on that device or not at all |
| `transcription.dtype` | `auto` | auto (bfloat16 on NVIDIA, float16 on Apple, float32 on CPU), bfloat16, float16, float32 |
| `transcription.language` | `auto` | auto or ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh. Auto-detection is weaker on clips under ~4 s |
| `transcription.transcript_mode` | `clean` | clean (drops fillers and stutters) or verbatim |
| `transcription.beam_size` | `1` | 1 = greedy (model default, fastest); higher = beam search |
| `transcription.models` | (see config) | Add other Cohere ASR v2 checkpoints (Hugging Face id or local folder) |
| **Post-Processing** |||
| `post_processing.strip_trailing_period` | `false` | Strip trailing period from output |
| `post_processing.corrections` | `{}` | Fix recurring misheard words, e.g. `CAPEX: [cap x]` |
| **Hotkeys** |||
| `hotkey.recording_hotkey` | `ctrl+win` / `fn+ctrl` | Windows / macOS |
| `hotkey.stop_key` | empty / `fn` | Optional extra stop key; the recording hotkey pressed again always stops |
| `hotkey.auto_send_key` | `shift+win` / `option` | Stop + paste + Enter |
| `hotkey.cancel_combination` | `esc` / `shift` | Cancel recording |
| `hotkey.recording_mode` | `toggle` | toggle or push_to_talk |
| `hotkey.command_hotkey` | `alt+win` / `fn+command` | Voice command mode |
| **Voice Activity Detection** |||
| `vad.vad_precheck_enabled` | `true` | Prevent hallucinations on silence |
| `vad.vad_onset_threshold` | `0.7` | Speech detection start (0.0-1.0) |
| `vad.vad_offset_threshold` | `0.55` | Speech detection end (0.0-1.0) |
| `vad.vad_min_speech_duration` | `0.1` | Min speech segment (seconds) |
| `vad.vad_realtime_enabled` | `true` | Auto-stop on silence |
| `vad.vad_silence_timeout_seconds` | `30.0` | Seconds before auto-stop |
| **Audio** |||
| `audio.source` | `default_input` | `default_input` = system default microphone; `default_output` = system playback (Windows only); `device` = specific device |
| `audio.host` | `null` | Audio backend for a specific device, e.g. `Windows WASAPI` or `Core Audio` |
| `audio.channels` | `1` | 1 = mono, 2 = stereo |
| `audio.dtype` | `float32` | float32/int16/int24/int32 |
| `audio.max_duration` | `900` | Max recording seconds (0 = unlimited) |
| `audio.input_device` | `null` | Name of specific device to record from |
| **Clipboard** |||
| `clipboard.auto_paste` | `true` | false = clipboard only |
| `clipboard.delivery_method` | `paste` | paste (Ctrl+V) or type (direct injection) |
| `clipboard.paste_hotkey` | `ctrl+v` / `cmd+v` | Paste key simulation |
| `clipboard.paste_pre_paste_delay` | `0.05` | Delay after copy, before paste hotkey (seconds) |
| `clipboard.paste_preserve_clipboard` | `true` | Put back what was on the clipboard after the paste (text, formatted text, images, files) |
| `clipboard.paste_clipboard_restore_delay` | `0.5` | Delay before clipboard restore (seconds) |
| `clipboard.type_also_copy_to_clipboard` | `false` | Also copy to clipboard in type mode |
| `clipboard.type_auto_enter_delay` | `0.15` | Delay before ENTER after typing (seconds) |
| `clipboard.type_auto_enter_delay_per_100_chars` | `0.1` | Extra ENTER delay per 100 typed chars (seconds) |
| **Logging** |||
| `logging.level` | `INFO` | DEBUG/INFO/WARNING/ERROR/CRITICAL |
| `logging.file.enabled` | `false` | Write technical details to app.log (off by default; when off, an old app.log is deleted at startup) |
| `logging.log_transcriptions` | `false` | Include transcribed text in log (privacy) |
| `logging.console.enabled` | `true` | Print to console |
| `logging.console.level` | `WARNING` | Console verbosity |
| **Audio Feedback** |||
| `audio_feedback.enabled` | `true` | Play sounds on record/stop |
| `audio_feedback.transcription_complete_enabled` | `false` | Play sound on transcription complete |
| `audio_feedback.ready_enabled` | `true` | Play sound when app finishes loading |
| `audio_feedback.start_sound` | `assets/sounds/...` | Custom sound file path |
| `audio_feedback.stop_sound` | `assets/sounds/...` | Custom sound file path |
| `audio_feedback.cancel_sound` | `assets/sounds/...` | Custom sound file path |
| `audio_feedback.transcription_complete_sound` | `assets/sounds/...` | Custom sound file path |
| `audio_feedback.ready_sound` | `assets/sounds/...` | Custom sound file path |
| **System Tray** |||
| `system_tray.enabled` | `true` | Show tray icon |
| `system_tray.tooltip` | `Transcribe Key` | Hover text |
| **Terminal Title** |||
| `terminal_title.idle` | `""` | Tab title prefix when idle: static string or `[prefix, seconds]` animation frames |
| `terminal_title.recording` | 🔴 blink | Tab title prefix while recording |
| `terminal_title.processing` | `""` | Tab title prefix while transcribing |
| **Console** |||
| `console.start_hidden` | `false` | Hide console after startup (whisper-key-hideable.exe only) |
| **Voice Commands** |||
| `voice_commands.enabled` | `true` | Enable voice command mode |

## 📁 Model Cache

With `transcribe-key.bat`, models live in the `models` folder of the install folder. Otherwise, the default Hugging Face cache (`HF_HOME` is respected):
- **Windows:** `%USERPROFILE%\.cache\huggingface\hub\`
- **macOS:** `~/.cache/huggingface/hub/`

Once downloaded, models load from the cache without any network access.

## Credits

Built on [Whisper Key](https://github.com/PinW/whisper-key-local) by Pin Wang (MIT). Speech recognition by [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Apache 2.0) through Hugging Face Transformers.

## 📦 Dependencies

**Cross-platform:**
`torch` · `transformers` · `accelerate` · `numpy` · `sounddevice` · `soxr` · `pyperclip` (macOS) · `ruamel.yaml` · `pystray` · `Pillow` · `playsound3` · `ten-vad` · `hf-xet`

**Windows:** `global-hotkeys` · `pywin32`

**macOS:** `pyobjc-framework-Quartz` · `pyobjc-framework-ApplicationServices`
