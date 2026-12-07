# VoiceClean Technical Architecture

## 1. Real-Time Audio Pipeline (48 kHz · 10 ms Frames)

```text
WASAPI Mic (IAudioClient3 / cpal)
  └─► [SincResampler -> 48 kHz] ─► [SPSC Ring] ─► DSP Thread (audio-dsp)
                                                     ├─ 1. 2nd-order Butterworth HPF (75 Hz)
                                                     ├─ 2. DeepFilterNet 3 (480 samples / 10 ms)
                                                     ├─ 3. Optional Soft Gate (configurable floor / hold / thresh)
                                                     ├─ 4. Smooth Clean Gain ramp (-12 to +18 dB)
                                                     ├─ 5. Soft Limiter (0.92 knee, +/-0.999 ceiling)
                                                     ├─    └─► (Optional) 5 s A/B Test pre-mute tap
                                                     └─ 6. Smooth Mute ramp (10 ms to exact 0.0)
                                                          └─► [SPSC Ring] ─► [SincResampler] ─► VB-Cable (CABLE Input)
                                                                          └─► (Optional) Headphone monitor
```

### Latency & Stability Guarantees
- Low-latency WASAPI (`IAudioClient3`): each audio endpoint opens on a dedicated COM MTA thread (`wasapi-ll-in` / `wasapi-ll-out`) elevated to MMCSS `Pro Audio` (`avrt.dll`, falling back to `THREAD_PRIORITY_TIME_CRITICAL`). `GetSharedModeEnginePeriod` selects the device's minimum hardware shared period (commonly 2–3 ms vs 10 ms default). Any unsupported driver or format falls back automatically to `cpal`.
- Zero-allocation resampling: non-48 kHz endpoints use a precomputed 16-tap Blackman-windowed polyphase sinc resampler (256 phases with linear phase interpolation and anti-aliasing low-pass scaling when downsampling). Native 48 kHz endpoints run in pass-through mode.
- Lock-free callbacks: capture and playback threads perform no heap allocations or mutex locks, transferring audio solely through SPSC ring buffers (`ringbuf`).
- Burst-safe low-latency output priming: because DeepFilterNet 3 emits 480-sample (10 ms) bursts while `IAudioClient3` callbacks may consume 96–144 frames (2–3 ms), `prepare_output_block_ring` primes at `max(needed_in, 480)` and trims excess only above `480 + max(needed_in, 240)` to avoid underruns between hops while bounding delay.
- Event-driven DSP scheduling: `audio-dsp` runs at `THREAD_PRIORITY_HIGHEST` and blocks on `thread::park_timeout` until the capture thread unparks it upon reaching 480 queued samples.
- Supervisor resilience & default-device tracking: `audio-supervisor` detects `AUDCLNT_E_DEVICE_INVALIDATED` / stream errors, rebuilds streams every 1.5 s without reloading `deepfilter.dll`, polls the Windows default output every 1 s for live VB-Cable warning updates, and auto-switches when Windows' default microphone changes (ignoring `CABLE Output` to prevent feedback loops).
- Safe local A/B test: `AbRecorder` pre-allocates its 5-second (`240,000`-sample) raw and clean buffers on the UI thread before enabling an atomic flag. `audio-dsp` uses a single relaxed atomic check when idle and `try_lock()` while recording, tapping the clean signal prior to mute so users can test quietly without broadcasting. Audition playback strictly excludes VB-Cable endpoints and applies a 64-sample linear crossfade on `Original` / `Clean` switching.

## 2. Win32 Tray, Global Hotkeys & Single Instance

- Single-instance guard: `CreateMutexW("Local\\VoiceClean_SingleInstance_Mutex")` prevents duplicate audio pipelines. Launching a second instance locates the hidden window `"VoiceClean_SingleInstance_IPC"` and posts `WM_APP_SHOW` to restore and focus the running window.
- Dedicated `win32-tray-thread`: owns `TrayIcon`, `Menu`, `CheckMenuItem` handles, `RegisterHotKey` registrations (`MOD_NOREPEAT`), and the IPC window inside a standard Win32 `GetMessageW` loop. Posting custom `WM_APP_*` messages to the hidden window prevents dropped notifications during modal popup menu loops and ensures icon color (cyan/amber/red), checkmarks, tooltips, and EN/ES menu labels update immediately even while the `egui` viewport is hidden.
- Rotating diagnostic log: `logger.rs` writes UTC-timestamped entries and panic hook reports to `%APPDATA%\VoiceClean\config\voiceclean.log`, rotating to `voiceclean.log.1` at 512 KB.

## 3. Measured Performance (AMD Ryzen 7 5700X)

| Metric | Observed Value |
| :--- | :--- |
| Inference backend | CPU (DeepFilterNet 3) |
| Mean DSP time per 10 ms frame | ~0.55–0.65 ms (RTF ~ 0.06) |
| Executable size (`voiceclean.exe`) | ~6 MB (+ 13.7 MB `deepfilter.dll` + 8.0 MB ONNX archive) |
| Typical runtime memory | ~30–60 MB |
