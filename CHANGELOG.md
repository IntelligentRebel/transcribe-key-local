# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),

## [1.3.0] - 2026-12-22

### Fixed
- The app closed by itself after a dictation when the clipboard held a whole number (a code, an amount, a year). pywin32 reads such text as a memory handle, Windows then finds a corrupted heap and kills the process. The clipboard is now written with direct Windows calls that never interpret the text
- An image, files or formatted text on the clipboard were lost at each dictation, only plain text was put back. They now come back too (up to 256 MB)
- Something copied while the dictation was being pasted is no longer overwritten
- Hotkeys were dead during transcription and pasting: a press was silently ignored. Transcription now runs in its own thread, and the next recording can start while the previous one is transcribed; texts arrive in order
- An error in a hotkey action stopped all hotkeys until restart
- Loading two models at the same time could break every later load
- Trimming `crash.log` doubled its line endings on Windows

### Added
- An unplugged or failing microphone no longer loses the dictation: what was recorded is transcribed
- GPU memory full: the same recording is transcribed again in smaller parts. Other GPU errors: the model is reloaded and the same recording is tried again
- A sound (the cancel sound) tells you when a recording, transcription or paste failed
- Pasting waits until Ctrl, Shift, Alt and Win are released, so Shift+Win really sends Enter and not Shift+Enter
- Closing the app lets the current dictation finish (5 seconds at most)
- `transcribe-key.bat` offers to delete the Windows crash dumps already summarized in `crash.log`

### Performance
- The speech check before transcription stops at the first speech instead of scanning the whole recording: about 6 ms instead of 370 ms for one minute (measured on 2 CPU cores)
- The weights file is read while the libraries load, which hides its disk time at a cold start
- After a pause of more than a minute, the GPU is woken up while you speak; a GPU that no longer answers is found then, and the model reloads during the recording
- The end of a recording is noticed within 20 ms instead of 100 ms, and the next 60 ms are recorded, so the last syllable is kept

## [1.2.2] - 2026-12-21

### Added
- `crash.log` in the settings folder, always on and tiny: one line when the app starts and one when it stops, with the reason (tray Exit, Ctrl+C, console window closed, Windows shutdown or logoff, unexpected error). A run with no stop line ended in a crash or was killed
- Native crashes (inside PyTorch, CUDA, PortAudio...) write the Python stack of every thread to `crash.log`; unhandled errors in any thread are written with their traceback
- At startup, Windows crash dumps of Transcribe Key (`%LOCALAPPDATA%\CrashDumps\python*.dmp`) from the last 30 days are summarized in `crash.log`: exception, module where it happened, modules on the crashing thread's stack. Only the dump headers are read
- `crash.log` never holds dictated text: error messages are left out, except those written by Windows, PortAudio, CUDA and PyTorch about devices, memory and modules. It is trimmed to its last 256 KB when it passes 512 KB, also while the app runs

## [1.2.1] - 2026-12-17

### Fixed
- Loading on an NVIDIA GPU failed with `No module named 'triton'`: Transformers 5.27 turns on Hub kernels by default, and loading straight onto the GPU (1.2.0) made it download a Liger RMSNorm kernel that needs triton, which Windows does not have. Hub kernels are now off (`use_kernels=False`, `USE_HUB_KERNELS=NO`), so no layer code is ever downloaded from Hugging Face

### Changed
- No CPU fallback anywhere: the model loads on the chosen device (`cuda` by default, `mps` on macOS) or not at all, with the reason in the console and a full traceback for unexpected errors. `cpu` stays available as an explicit choice; `auto` now means the platform's GPU

## [1.2.0] - 2026-12-17

### Changed
- The model loads in the background: the tray icon appears at once, hotkeys work as soon as PyTorch is loaded, and a dictation made while the model is still loading is transcribed when it is ready
- Weights load straight onto the GPU (`device_map`, needs the new `accelerate` dependency) instead of going through RAM first
- The console shows how long loading took per step (libraries, weights, warm-up), the free GPU memory, and a warning when the app runs on CPU although a CUDA build of PyTorch is installed
- A model change asked while another load is running is queued instead of ignored; a failed load is tried again at the next dictation
- Installer: on updates the model is no longer loaded into memory just to check that it is downloaded

## [1.1.0] - 2026-12-09

### Changed
- Windows hotkeys: `Ctrl+Win` starts and stops (no more lone `Ctrl` stop, which fired on `Ctrl+Tab`); `Shift+Win` stops, pastes and sends Enter (was `Alt`, which fired on `Alt+Tab`); the command hotkey also stops command mode when pressed again
- Installer renamed `transcribe-key.bat` (was `install-windows.bat`); it installs and updates, closes a running Transcribe Key before updating and keeps the installed PyTorch on updates
- No log file by default (`logging.file.enabled: false`); a leftover app.log is deleted at startup and logging settings are no longer imported from Whisper Key
- Security hardening after an independent review (clipboard history exclusion, safetensors-only loading, installer path validation)

### Added
- `uninstall-whisper-key.bat` to remove the original Whisper Key app (its private PyApp Python and cache), its faster-whisper models, its settings once imported and the downloaded exe

## [1.0.0] - 2026-12-09 (Transcribe Key fork)

### Changed
- Transcription engine: Cohere Transcribe 2.0 and 2.0 Nano through Hugging Face Transformers, replacing faster-whisper
- New `transcription` settings section: `model`, `device` (auto/cuda/cpu/mps), `dtype`, `language` (14 languages or auto), `transcript_mode` (clean/verbatim), `beam_size`
- GPU support through PyTorch; GPU load failures fall back to CPU automatically
- Settings live in `%APPDATA%\transcribekey` (macOS `~/.transcribekey`); Whisper Key settings and voice commands are imported on first launch
- Cached models load without network access

### Added
- `install-windows.bat`: one-click install (Python environment, PyTorch CUDA or CPU, model download, shortcuts), in a folder you choose (defaults to the drive with the most free space); models, pip downloads and temporary files stay in that folder
- A `models` folder next to the app's Python environment is used as the Hugging Face cache

### Removed
- Whisper models, `initial_prompt` and `hotwords` (not supported by Cohere Transcribe)
- CTranslate2 GPU onboarding and PyPI update checks

## [0.8.4] - 2026-11-04

### Added
- Automatic audio device refresh (#70, #71)
- System default input and Windows output capture (#72)

### Changed
- Audio devices saved by name; reselect old numeric selections in the tray
- Simplified source menu; new installs use system default input

### Fixed
- macOS tray crash when starting recording (#67)
- Auto-paste compatibility with RustDesk and similar apps (#69)

## [0.8.3] - 2026-09-27

### Fixed
- NVIDIA GPU setup now checks that cuBLAS libraries can load and finds pip-installed CUDA DLLs at startup (#68)
- AMD GPU detection now recognizes Strix Halo APUs (8040S/8050S/8060S), handles RX names without spaces, and avoids misclassifying RX 580 cards
- Added pipx-specific ROCm SDK installation instructions (#63)

## [0.8.2] - 2026-06-13

### Added
- **Text corrections** - Fix recurring misheard words with a user-defined list (`post_processing.corrections`): variants match case-insensitively and are replaced with your exact spelling — a deterministic backstop for jargon `whisper.hotwords` can't fix (#59, #60)
- **Terminal tab title status** - Tab title blinks a red dot while recording; indicator and animation per state are customizable via the new `terminal_title` config section (#61)
- **Startup ready sound** - Plays a short chime when the app finishes loading (`audio_feedback.ready_enabled`) (#62)
- **GPU failure recovery** - When GPU model loading fails, the app now offers to re-run GPU setup or fall back to CPU instead of crashing
- `post_processing.strip_trailing_period` config option to strip a trailing period from transcription output (#55)

### Changed
- **`recording_mode` now applies to the command hotkey** - push-to-talk works the same for voice commands as for transcription (#56)
- New `post_processing` config section owns output text transforms; transcribed text is now printed/logged after post-processing so the console always shows what gets pasted

## [0.8.1] - 2026-04-18

### Added
- **Push-to-talk mode** - New `hotkey.recording_mode` config: hold the recording hotkey to record, release to stop and transcribe (#45)
- **Console window management** - Two exe variants:
  - `whisper-key.exe` - runs in Windows Terminal with full color (same as before)
  - `whisper-key-hideable.exe` - conhost with hide-to-tray support (`console.start_hidden` config option) (#50)

### Fixed
- Stop key requiring two presses in toggle mode (#54)

## [0.8.0] - 2026-03-17

### Added
- **GPU onboarding** - Detects your GPU on first launch and offers one-press install of CUDA or ROCm runtime libraries. Supports NVIDIA, AMD RDNA 2+, and RDNA 1 (manual setup) (#44)
- **Auto-update** - Checks PyPI for new versions on startup with option to update in-place (#43)
- **GPU and runtime detection** - Shows GPU model and runtime status on startup (#41)
- **Overlay config** - Config updates now merge cleanly without overwriting user comments or structure (#40)
- `initial_prompt` config option to bias Whisper transcription toward expected content (#39)
- `log_transcriptions` config option (default: off) for privacy

### Changed
- **Replaced PyInstaller with pyapp** - Windows exe is now a single `whisper-key.exe` that bootstraps its own Python environment. No more zip extraction or separate AMD variant (#42)
- Updated README for new install flow

### Removed
- PyInstaller build system and related runtime hooks

## [0.7.1] - 2026-03-08

### Added
- **Transcription complete sound** - Optional audio notification when transcription finishes (`audio_feedback.transcription_complete_enabled`) (#35)
- **Custom hotwords** - Bias transcription toward specific words/phrases via `whisper.hotwords` config (#34)
- **Open model cache** shortcut in system tray menu
- CONTRIBUTING.md with PR guidelines

### Fixed
- **Portable exe crash on startup** - `commands.defaults.yaml` was not bundled in PyInstaller build, causing `[WinError 2]` crash when voice commands initialize (#37)
- Startup error handler now logs full traceback for better crash diagnostics

## [0.7.0] - 2026-02-27

### Added
- **Voice command mode** - Dedicated hotkey (`Alt+Win` / `Fn+Command`) records speech and matches against user-defined trigger phrases in `commands.yaml` (#33)
  - `run` action — execute shell commands (e.g., "open notepad" → `notepad.exe`)
  - `hotkey` action — send keyboard shortcuts (e.g., "undo" → `Ctrl+Z`)
  - `type` action — deliver pre-written text (e.g., "my email" → `user@example.com`)
  - Case-insensitive substring matching with longest-trigger-first priority
  - Auto-send support — press `Alt` to stop and send ENTER after type commands
- **Commands file shortcuts** in system tray menu for quick editing
- Terminal tab title set to "Whisper Key" on startup

### Changed
- **Hotkey config refactored** — replaced `stop_with_modifier` toggle with explicit `stop_key` and `auto_send_key` settings
- Recording hotkey is now start-only (no longer toggles)
- Cleaner console messages: one-line-per-hotkey format, indented recording output
- Renamed `documentation/` folder to `docs/`
- macOS config path moved to `~/.whisperkey`
- Updated GPU setup guide: simplified ROCm instructions, updated wheel versions

### Fixed
- ROCm runtime hook now finds pip-installed HIP SDK

## [0.6.3] - 2026-02-17

### Added
- **Direct text injection** - New `type` delivery method using native ctypes `SendInput` with `KEYEVENTF_UNICODE`, bypassing clipboard entirely (Windows only) (#21)
- **Configurable delivery method** - Choose between `paste` (clipboard + Ctrl+V) and `type` (direct key injection) via `clipboard.delivery_method`
- **Pre-paste delay** - `paste_pre_paste_delay` setting (50ms default) fixes intermittent empty paste caused by Windows Clipboard History service contention (#21)
- **Scaling auto-enter delay** - Type mode delay before Enter now scales with text length: `type_auto_enter_delay + chars/100 * type_auto_enter_delay_per_100_chars`
- **Real-time speech preview** - Experimental streaming transcription using sherpa-onnx (enable with `streaming.streaming_enabled: true`; downloads a small ~20MB model on first use)
- **Application icon** - PyInstaller exe now has a proper app icon
- **`wk` CLI alias** - Short command alias for `whisper-key`

### Fixed
- **Auto-paste empty text bug** - Clipboard race condition where Windows Clipboard History service contests clipboard between copy and paste, causing target app to receive nothing (#21)

### Changed
- Replaced pyautogui with native ctypes `SendInput` for keyboard simulation on Windows (smaller dependency footprint, atomic key injection)
- Restructured clipboard config: `paste_*` prefix for paste-mode settings, `type_*` for type-mode settings, `macos_*` for macOS-only
- Delivery method validation moved into platform keyboard modules
- Default `paste_clipboard_restore_delay` set to 0.5s

### Removed
- **pyautogui** dependency — replaced by native ctypes

## [0.6.2] - 2026-02-09

### Added
- **AMD GPU portable exe** - Separate ROCm build variant for AMD RX 5000+ GPUs
- **CPU/GPU mode display** - Shows device mode and compute type on startup
- **Distil-whisper models** - Added distil-medium.en and distil-small.en to default config

### Fixed
- **Model load crash** - Bundled correct MSVCP140.dll instead of PyInstaller's incompatible version (#22)
- **Tray icon path** - Fixed icon resolution for PyInstaller builds using `resolve_asset_path()`

### Changed
- Updated GPU setup guide with pip, pipx, and portable exe instructions for AMD GPUs
- Updated README with AMD GPU download variant

## [0.6.1] - 2026-02-04

### Added
- **macOS support** - Full platform abstraction layer with native integration for hotkeys (NSEvent), keyboard simulation (Quartz CGEvent), and system tray (#23)
  - Fn key modifier support for hotkeys
  - Accessibility permission prompt for auto-paste
  - Platform-specific default hotkeys: fn+ctrl (record), shift (cancel), cmd+v (paste)
- `--test` flag for running a separate test instance alongside the main app
- CUDA setup instructions in config file comments (cuDNN no longer required)

### Changed
- Reduced console verbosity by removing config update messages
- ten-vad is now a standard PyPI dependency (no separate install step needed)
- Updated README with macOS installation and usage instructions

### Fixed
- UTF-8 stdout encoding for special characters on Windows
- Audio feedback sounds going silent after idle periods on Windows (switched to winmm backend)
- PyPI package missing platform-specific tray icons
- PyInstaller build: ten_vad path and Windows platform assets

### Dependencies
- **ten-vad**: Now `>=1.0.6` (was git-only)
- **pyobjc-framework-Quartz**: Added for macOS (keyboard simulation)
- **pyobjc-framework-ApplicationServices**: Added for macOS (Accessibility permissions)

## [0.5.3] - 2026-01-19

### Fixed
- PyInstaller crash with ctranslate2 4.6.3 due to bundled MSVCP140.dll version mismatch

### Changed
- Replaced scipy with soxr for audio resampling (smaller bundle size)

### Dependencies
- **scipy**: Removed - no longer required
- **soxr**: Added `>=0.5.0` for high-quality audio resampling

## [0.5.2] - 2026-01-16

### Fixed
- Single-key hotkeys (e.g., F13) causing "hotkey already registered" error when `stop_with_modifier_enabled` was true (#14)

## [0.5.1] - 2026-01-16

### Fixed
- User settings file was showing "DO NOT EDIT THIS FILE" header from the defaults template

### Added
- Configurable paste hotkey setting (`clipboard.paste_hotkey`) - workaround for Claude Code changing CTRL+V to CTRL+SHIFT+V (possibly a bug)
- Console messages when opening log file and settings from system tray

## [0.5.0] - 2026-01-15

### Added
- **Custom local model support** - Load any Whisper model from a local folder or HuggingFace path (#10)
- **New models**: large-v3-turbo and distil-large-v3.5
- **View Log** shortcut in system tray menu (#9)
- **Advanced Settings** shortcut in system tray menu

### Changed
- Config key renamed from `whisper.model_size` to `whisper.model`
- Model menu in system tray now built dynamically with grouped separators
- Updated model download sizes to reflect actual faster-whisper downloads

### Fixed
- Cache detection for non-Systran models (e.g., large-v3-turbo showed "Downloading..." when already cached)
- Config section headers duplicating on save

### Dependencies
- **faster-whisper**: `>=1.1.1` → `>=1.2.1`
  Required for distil-large-v3.5 support
- **ctranslate2**: Added explicit `>=4.6.3` requirement
  May fix GPU crashes on systems without cuDNN installed (#15)

## [0.4.0] - 2026-01-14

### Added
- Audio source selection from system tray menu (WASAPI devices)
- WASAPI loopback support with bundled custom PortAudio DLL for recording system audio
- Version display in startup message

### Fixed
- WASAPI devices that don't support 16kHz now work via automatic resampling
- WASAPI stream reopen race condition with OS-level cleanup delay
- User feedback when audio device switch fails

## [0.3.0] - 2025-08-19

### Added
- Complete PyPI package distribution support with robust asset resolution
- Audio recording duration display
- Cancel recording hotkey with distinct sound feedback

### Changed
- Unified version tracking from pyproject.toml
- Centralized user data directory with proper app.log location handling
- Enhanced release script to include git push and use version-specific changelog notes
- Updated README with new install instructions

### Fixed
- Various typos and documentation inconsistencies

## [0.2.0] - 2025-08-15

### Added
- Max recording duration with callback-based duration limiting for audio capture
- Intelligent hotkey conflict detection with automatic resolution
- Global exception handling with stderr redirection to app.log
- VAD configuration reorganization into dedicated Voice Activity Detection section
- Instance Manager component (renamed from single_instance.py for consistency)

### Changed
- Massive code reduction: 50% reduction across 11 core files (4,200 → 2,087 lines)
- Complete removal of redundant docstrings and beginner-friendly comments
- Simplified component interfaces and eliminated circular dependencies
- Enhanced build script with improved Start Menu compatibility and asset path resolution
- Updated automation workflow to focus on real issues over defensive programming
- Exception handling standardization across all components
- Import reorganization following PEP 8 standards
- Magic number extraction to named constants
- Component interface simplification with better separation of concerns

### Fixed
- Critical race conditions in transcription pipeline and pending model changes
- Bare except clause that could mask critical exceptions
- Inconsistent OptionalComponent usage in SystemTray type annotations

### Removed
- Entire test suite to focus on shipping over ceremony
- Defensive programming patterns and unnecessary validation
- Windows API clipboard fallback complexity
- Complex model loading progress tracking
- Redundant configuration options and unused settings
- Dead code and unused functions throughout codebase

## [0.1.3] - 2025-08-11

### Added
- Comprehensive CHANGELOG.md for project releases
- Version bump command for Claude AI assistant

### Changed
- Updated build instructions and removed redundant builder.py

### Fixed
- Single instance detector exit error in built executable

## [0.1.2] - 2025-08-11

### Added
- Single-instance detection with mutex to prevent multiple app instances
- TEN VAD (Voice Activity Detection) pre-check system with advanced post-processing
- Audio feedback component for recording events
- PyInstaller packaging system for Windows executable distribution
- Auto-enter hotkey functionality with configurable modifiers
- Stop-with-modifier hotkey functionality
- Alternative keycode checker tool for hotkey configuration
- Context manager for consistent error handling across components

### Changed
- Default Whisper model changed from `tiny` to `base` for better accuracy
- Default hotkeys updated to CTRL+WIN+SPACE (record) and CTRL+WIN+SHIFT+SPACE (stop)
- Renamed `auto_enter_delay` to `key_simulation_delay` for clarity
- Simplified clipboard copy operation for better performance
- Default console logging level set to warning for regular users
- Disabled UPX compression in PyInstaller to reduce antivirus false positives
- Improved system tray model selection to show actual model names
- Streamlined user feedback messages around clipboard actions and startup

### Fixed
- CTRL+C unresponsiveness by adding proper hotkey listener cleanup during shutdown
- Windows key support in hotkey detection
- Auto-enter hotkey now respects auto-paste setting
- Config validation now persists properly to user settings file
- YAML structure corruption by using clean config template
- Unicode logging errors on Windows
- Executable Start Menu launch bug with working directory
- Module imports after directory refactor

### Removed
- `suppress_warnings` config option and related code
- Redundant system tray print statements
- Duplicate "Ready to paste" message

## [0.1.1] - 2025-07-15

### Added
- Complete working whisper speech-to-text application
- Comprehensive configuration system with YAML support
- Interactive key helper utility for hotkey configuration
- Auto-paste feature with Windows API integration
- System tray icon functionality with visual recording status
- User settings system with system tray controls
- Clipboard preservation feature
- Model selection submenu in system tray
- English-specific model options
- Async model loading with responsive system tray
- Tool to clear application log file
- Tool to clear model cache

### Changed
- Refactored project structure and updated documentation
- Renamed main.py to whisper-key.py for better clarity
- Renamed log file from whisper_app.log to app.log
- Updated to use faster-whisper framework
- Improved model download messaging with cache detection

### Fixed
- Module imports and directory structure issues
- System tray menu organization and cleanup

## [0.1.0] - 2025-06-01

### Added
- Initial project setup
- Core speech-to-text functionality
- Basic hotkey detection
- Audio recording capabilities
- Clipboard integration
