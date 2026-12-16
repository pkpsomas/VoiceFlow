# Changelog

All notable changes to VoiceFlow are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [Unreleased]

### Added
- **Long recordings with session rotation** — the audio ring buffer was a hard-coded 5-minute cap, so anything longer (e.g. an hour-long call) silently overwrote its own start and only the last 5 minutes survived. Capacity is now configurable via `max_recording_seconds` (default ~21 min) and the app auto-rotates every `session_rotation_seconds` (default 20 min): when the interval is reached the current take is finalized as one session (transcribed + injected/saved) and a fresh recording starts immediately, so a multi-hour call is captured as consecutive sessions with no loss. The rotation point is clamped below the buffer capacity (the recorder's duration reading saturates at capacity), and the idle-monitor's hang timeout scales with the cap so long takes aren't flagged as hangs. Note: a 20-minute dual-channel recording holds ≈160 MB in RAM; Soniox's async limit is 300 min/file, far above the default.
- **Automatic re-transcription of failed uploads on startup** — when a Soniox upload fails, the recording is parked in `failed_uploads/` (see below). On the next launch (Soniox backend only), a background thread re-transcribes any parked recordings, writes the text to `%LOCALAPPDATA%\VoiceFlow\recovered\<name>.md` and `recovered_transcripts.jsonl`, and moves the WAV to `failed_uploads\recovered\`. A recording that still can't be sent is left in place to retry on a later launch. Toggle with `failed_upload_retry_enabled` (default on).
- **Multi-language transcription** — new `languages` config (ISO codes, e.g. `["en", "el"]`): one entry pins that language, multiple entries auto-detect per utterance restricted to the configured set; English-only models (`small.en`, `tiny.en`, distil) are automatically swapped for multilingual equivalents (`small`, `tiny`, `large-v3-turbo`) when a non-English language is configured
- **Audio source selection** — transcribe from the microphone, incoming system audio (WASAPI loopback of the default output device via `soundcard`), or both mixed into one track; switch from tray → Audio Source, persisted as `audio_input_source` in config
- **System audio pre-buffer** — loopback capture keeps the same 1.5 s pre-buffer as the mic, so incoming speech just before the hotkey press is not lost
- **"No speech detected" feedback** — empty transcriptions show a brief overlay/tray notice instead of silently going idle; recording log prints per-track RMS to expose silent sources; the notice names the silent source (mic vs system) when track levels are near zero
- **Microphone device selection** — new tray submenu (Microphone Device) and `input_device` config to record from a specific mic by name instead of the system default, e.g. when a headset's inline mute makes the default mic silent
- **Soniox cloud transcriber** — optional backend (`VOICEFLOW_TRANSCRIBER=soniox` env or `asr_backend` config, key via `SONIOX_API_KEY`) with native multilingual and code-switched speech support; `.env` at the repo root is now loaded at startup; uploaded audio/transcripts are deleted from the service after each request
- **Dock record toggle** — a Record/Stop button in the always-on dock starts and stops transcription hands-free, without holding the PTT keys
- **Mixed-language decode seeds** — configurable per-language seed prompts (`mixed_language_prompts`) bias local Whisper decodes to keep embedded English terms in Latin script; the tiny fast-path model is disabled when non-English languages are configured

### Changed
- **Dual-channel loopback via PyAudioWPatch** — replaced the `soundcard` dependency with **PyAudioWPatch** (PortAudio fork with WASAPI loopback). PortAudio negotiates the endpoint format natively, so loopback now opens on headsets in call/communications mode where `soundcard` threw a bare `AssertionError`. Captured loopback is downmixed to mono and resampled to 16 kHz.
- **"Both" mode is now two labeled channels** — instead of mixing mic + system into one track, the microphone ("You") and incoming system audio ("Them") are captured and transcribed **separately**, then injected as a labeled `You:` / `Them:` transcript. The mic track still flows through the full dictation pipeline; the incoming track is decoded with a lightweight pass. A window where only the other party speaks is still captured.

### Fixed
- **Injection focus — paste now lands in the target app** — a bare `SetForegroundWindow` is blocked by Windows' foreground lock when VoiceFlow isn't itself the foreground process (the usual case, running un-elevated), so refocus silently failed and injection always fell back to the clipboard. `_focus_target_window` now restores a minimized target and attaches the input queues of the current foreground thread and the target thread (`AttachThreadInput`) to lift the lock before `BringWindowToTop`/`SetForegroundWindow`/`SetFocus`, so the transcript is pasted into the target window. (Elevated/admin target windows still can't be focused by an un-elevated VoiceFlow and fall back to clipboard + saved history.)
- **Unpasted transcripts kept in history** — whenever a transcript can't be injected, it is appended to `%LOCALAPPDATA%\VoiceFlow\unpasted_transcripts.jsonl` (timestamp, target app, whether the clipboard fallback succeeded, and the text). The clipboard was previously the only copy and could be overwritten (or empty if the copy itself failed), so the text was recoverable even after a clipboard loss.
- **Soniox network resilience** — the cloud transcriber previously failed a request outright (with a raw traceback) on any transient network blip. Uploads now retry up to 3 times with backoff, use explicit connect/read timeouts, and surface a clean message instead of a stack trace; HTTP 401/403 point at the API key.
- **Longer upload timeout for large recordings** — the per-request write timeout was 90 s, so uploading a long recording (tens of MB) over a slow link could abort mid-upload with a `WriteTimeout` and the transcription was lost (audio saved to `failed_uploads`). The upload-body timeout is now 300 s (`SonioxBackend.UPLOAD_WRITE_TIMEOUT`), so a slow upload gets time to finish; anything that still fails is recovered by the startup re-transcription above.
- **Recording saved on upload failure** — when a Soniox upload can't go through after all retries (or returns an error status), the recording is written to `%LOCALAPPDATA%\VoiceFlow\failed_uploads\recording_<timestamp>.wav` and the path is included in the error, so spoken audio is never lost.
- **Hotkey crash on nameless key events** — some keyboard events (certain media/consumer-control or synthetic keys) arrive with `event.name == None`, raising `AttributeError: 'NoneType' object has no attribute 'lower'` on every such keypress. `_normalize_key_name` now guards against a missing name.
- **System-audio loopback crash-loop** — the loopback capture thread previously retried a failing open once per second forever and captured nothing. Capture now gives up after 3 attempts, degrades to mic-only, and surfaces a clear reason; re-selecting a system source retries fresh. Mic RMS is logged even when the system track is empty.

### Fixed
- **Missing dependency** — `psutil` is imported by `process_monitor` but was absent from `pyproject.toml`; fresh installs crashed at launch

---

## [3.2.1] — 2026-04-06

### Added
- **Spring physics waveform** — each of 28 bars has individual stiffness/damping; burst energy injected on speech onset with random velocity kicks
- **Sympathetic vibration** — neighboring bars mutually influence targets each frame, creating traveling ripple propagation
- **Spark particle system** — pool of 28 sparks spawned on burst onset and dripped continuously during speech; outward arcs from edge bars with drag and hangtime
- **Streaming preview quality** — filler words (uh/um/er) stripped in real-time; safe cleanup applied to live preview so it reads like final output
- **Corrected text during COMPLETE** — final cleaned text visible in preview overlay during the 2-second completion window
- **Focus hardening** — overlay re-lifts every 300 ms during active recording to survive UAC dialogs and notification banners

### Fixed
- **Launcher crash** — `_app_entry.py` bypasses false-positive single-instance detection caused by py.exe shim spawning real Python child with identical cmdline; `VoiceFlow.bat` updated to use it
- **Hint label blur** — transparent background on "Ctrl+Shift" label caused Windows compositing anti-aliasing artifacts at small font sizes; fixed to opaque panel surface
- **Memory growth on long sessions** — `queue.Queue(maxsize=500)` caps audio frame backlog during Whisper inference; high-frequency updates drop silently when full

### Changed
- Overlay max height reduced to 215 px (was 290 px)
- Preview box shows 3 comfortable lines of text
- Overlay positioned tighter to dock with reduced gap

---

## [3.2.0] — 2026-04-04

### Added
- **Ripple-ring animation** — center orb with expanding concentric rings; ring expansion rate and brightness respond to audio level in real time
- **Streaming preview overlay** — partial transcription visible while speaking, updates word-by-word
- **Audio preprocessing pipeline** — VAD filter, silence trimming, and chunk compaction before ASR
- **Adaptive learning daily reports** — nightly batch writes `daily_learning_reports/daily_learning_YYYY-MM-DD_*.json` summarizing learned patterns
- **Idle-aware monitoring** — hang detection and memory warning callbacks for 24/7 operation
- **Audio start/stop beeps** — brief confirmation tones on recording start and stop
- **Continual learning audit trail** — `adaptive_audit.jsonl` tracks every raw→final delta with learned pairs

### Changed
- **UI layout** — overlay now 108–144 px tall (was 142–182 px); wave canvas shrunk to 58 px; overlay-to-dock gap reduced to 2 px
- **Animation** — replaced cluttered bar+orb+spark+trail stack with clean ripple-ring design
- **Streaming context window** — expanded to 8 s with VAD filter for more accurate partial results
- **AGC scaling** — dynamic silence-floor estimation gives calmer idle visual and sharper speech reactivity
- **Cleanup defaults** — light typo correction and safe second-pass cleanup now on by default

### Fixed
- Duplicate-instance watchdog now correctly keeps oldest leaf process instead of newest
- Bootstrap-parent watchdog no longer fires spuriously on fast startup paths
- `transcription_corrections.jsonl` path now resolves correctly under `%LOCALAPPDATA%\VoiceFlow\` (migration from old `LocalFlow` directory name handled automatically)
- Canvas items that fade to zero opacity are moved off-screen rather than drawn at size 0

### Removed
- Geometric node/arc motif animation
- Spark particle system
- Trailing sine-wave overlay
- "Space HUD" look with star field and arcs

---

## [3.1.8] — 2026-03-15

### Added
- GPU acceleration with CUDA 11.8+ support
- Setup wizard with hardware detection and profile selection
- Cold-start elimination via model pre-warming
- Text injection via Windows clipboard (pywin32)

### Changed
- Switched ASR backend to faster-whisper (Distil-Whisper Large v3.5)
- Tray redesigned as primary control surface

### Fixed
- Hotkey listener race condition on rapid press/release
- Overlay positioning on multi-monitor setups

---

## [3.0.0] — 2026-01-20

### Added
- Initial public release
- Push-to-talk with Ctrl+Shift hotkey
- Local whisper inference (no cloud)
- Basic tray icon and setup wizard
- Windows-only text injection
