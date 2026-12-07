<p align="center">
  <img src="docs/icon.png" width="110" alt="VoiceClean Icon" />
</p>

<h1 align="center">VoiceClean — Background Sound Filter</h1>

<p align="center">
  Real-time microphone noise suppression for Windows, written in Rust and powered by DeepFilterNet 3.<br/>
  Low-overhead CPU processing · Low-latency WASAPI (IAudioClient3) · Global hotkeys · 5 s A/B tester · EN/ES UI.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-1.100+-orange?logo=rust" alt="Rust" />
  <img src="https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6?logo=windows" alt="Windows" />
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT License" />
</p>

---

## Overview

VoiceClean is a lightweight desktop noise suppressor designed to deliver clean speech enhancement with low compute overhead. It removes steady and transient background noise (mechanical keyboards, fans, mouse clicks, room hum) in real time without clipping speech syllables or requiring a GPU.

- Low-compute CPU inference: runs DeepFilterNet 3 on the CPU (~0.55–0.65 ms per 10 ms frame on a Ryzen 7 5700X, RTF ~ 0.06).
- Low-latency WASAPI (`IAudioClient3`): requests the device's minimum shared-mode hardware engine period (typically 2–3 ms) with Pro Audio MMCSS priority, falling back transparently to standard `cpal` WASAPI if unsupported.
- Windowed-sinc resampling: 16-tap Blackman-windowed polyphase sinc resampler (256 phases) for non-48 kHz devices, with zero-overhead pass-through at 48 kHz.
- Three presets and live DSP tuning:
  - `Natural` (`35 dB` attenuation limit, no post-filter, no gate) for maximum vocal fidelity.
  - `Balanced` (`60 dB` attenuation limit, `0.02` post-filter, no gate) as the default setting.
  - `Strong` (`100 dB` attenuation limit, `0.03` post-filter, soft gate) for quiet pauses between phrases.
  - Live sliders for attenuation limit (`10–100 dB`), post-filter strength, `75 Hz` high-pass filter, configurable soft gate (floor, hold time, and threshold), and smooth clean digital gain (`-12` to `+18 dB`) before the soft limiter.
- Quick mute, bypass, and global hotkeys:
  - Smooth 10 ms click-free mute ramp (applies even in bypass mode).
  - System-wide shortcuts via Win32 `RegisterHotKey` (`Ctrl+Alt+B` for bypass, `Ctrl+Alt+M` for mute by default), customizable with conflict detection.
- Built-in 5-second A/B test: record up to 5 seconds of your microphone and switch instantaneously between `Original` and `Clean` (with a click-free 64-sample crossfade). Playback is restricted to physical speakers or headphones and never routed to VB-Cable.
- Live telemetry: peak-hold dB meters, DSP frame time, active noise reduction (`NR dB`), estimated end-to-end latency pill with hover breakdown, active WASAPI periods, and `XRUN` counter.
- Automatic device handling: recovers from USB mic unplugs or system sleep, automatically follows Windows default microphone changes when set to default, and warns live if Windows switches default playback to `CABLE Input`.
- System tray and single-instance guard: closing the window hides it to the tray and stops UI rendering; a dedicated Win32 tray thread updates icon colors (cyan active, amber bypass, red muted), checkmarks, and language immediately even while hidden. Launching a second copy focuses the existing window.
- Bilingual resizable interface: English and Spanish with Windows UI language auto-detection and a header `ES | EN` toggle.
- Diagnostic logging: rotating log file at `%APPDATA%\VoiceClean\config\voiceclean.log` (512 KB cap, `.log.1` rotation) with panic capture and a footer `Log` shortcut.

---

## Quick Setup (Windows x64)

### 1. Download
From [Releases](https://github.com/hsilvosa/background-sound-filter/releases), choose either:
- Windows installer: `VoiceClean-vX.Y.Z-setup-x64.exe` (per-user install into `%LOCALAPPDATA%\Programs\VoiceClean`, no admin rights required, optional desktop shortcut and autostart).
- Portable archive: `VoiceClean-vX.Y.Z-windows-x64.zip` (extract anywhere and run `voiceclean.exe`).

Verify checksums against `SHA256SUMS.txt` if desired.

### 2. Virtual Microphone Routing (VB-Cable)
1. Install the free [VB-Cable](https://vb-audio.com/Cable/) virtual audio driver (a shortcut button is also shown inside the app if not detected).
2. *(Important after installing VB-Cable)*: Windows often switches your default playback device to `CABLE Input`. Switch your Windows output back to your real speakers or headphones from the taskbar sound menu (VoiceClean displays a live warning banner if `CABLE Input` is selected as the Windows default output).
3. In VoiceClean:
   - Microphone: leave on `Default (WASAPI)` (tracks default mic changes automatically) or pick a specific microphone.
   - Virtual Output: leave on `Auto (CABLE Input)` (prefers 2-channel `CABLE Input` over `CABLE In 16ch`).
4. In Discord, OBS, Teams, or games: choose `CABLE Output (VB-Audio Virtual Cable)` as your input device.
5. *(Optional, for minimum delay)*: VB-Cable defaults to a `7168`-sample buffer (~75–110 ms typical roundtrip). To reduce delay, open `C:\Program Files\VB\CABLE\VBCABLE_ControlPanel.exe` as Administrator (or click `VB-Cable Panel` in the app's warning banner), set `Options -> Set Max Latency` to `1024` (or `2048`), and run `Options -> Restart Audio Engine`.

---

## Build from Source

Requirements on Windows:
- [Rust](https://rustup.rs/) (`stable-x86_64-pc-windows-msvc`) and Visual Studio C++ Build Tools.
- [uv](https://docs.astral.sh/uv/) (Python 3.12) to fetch `deepfilter.dll`, `DeepFilterNet3_onnx.tar.gz`, and generate icon assets.
- *(Optional)* [Inno Setup 6](https://jrsoftware.org/isinfo.php) (`ISCC.exe`) if you also want to build the `.exe` installer locally (GitHub Actions installs it automatically when tagging a release).

```powershell
# 1. Install Python dependencies (including deepfilternet-slim) and generate icons
uv sync --no-install-project
uv run --no-project python scripts/generate_icon.py

# 2. Run Rust tests, build release binary, and package dist/VoiceClean + ZIP (+ installer if ISCC.exe is present)
.\scripts\build_app.ps1

# 3. Verify the packaged binary and inspect IAudioClient3 minimum periods
.\dist\VoiceClean\voiceclean.exe --self-check
```

Configuration and logs are stored in `%APPDATA%\VoiceClean\config\config.json` and `%APPDATA%\VoiceClean\config\voiceclean.log`.

---

## Project Structure

```text
├── app/                         # Native Rust Windows desktop application
│   ├── assets/                  # Multi-resolution .ico and embedded 64x64 RGBA icon
│   ├── src/
│   │   ├── main.rs              # GUI entry point, single-instance guard, and --self-check CLI
│   │   ├── df_ffi.rs            # FFI bindings to deepfilter.dll (libDF)
│   │   ├── dsp.rs               # HPF -> DeepFilterNet 3 -> Soft Gate -> Gain -> Mute -> Limiter
│   │   ├── resampler.rs         # 16-tap Blackman-windowed polyphase sinc resampler
│   │   ├── wasapi_ll.rs         # Low-latency shared-mode WASAPI streams via IAudioClient3
│   │   ├── audio.rs             # Lock-free ring pipeline, cpal fallback, auto-reconnect supervisor
│   │   ├── ab_test.rs           # 5-second local A/B recorder and crossfading audition player
│   │   ├── tray.rs              # Dedicated Win32 tray thread, global hotkeys, and IPC wakeup
│   │   ├── ui.rs                # Bilingual resizable eframe/egui dark-mode control panel
│   │   ├── i18n.rs              # English / Spanish string tables with OS language detection
│   │   ├── logger.rs            # Rotating file logger (%APPDATA%\VoiceClean\config\voiceclean.log)
│   │   └── config.rs            # JSON persistence, hotkey specs, and Windows autostart
│   ├── build.rs                 # Embeds application icon and Windows version metadata
│   └── Cargo.toml
├── installer/
│   └── VoiceClean.iss           # Per-user Inno Setup 6 Windows x64 installer script
├── src/voiceclean/              # Python CLI prototype for offline A/B evaluation
├── tests/                       # Automated tests for the Python prototype
├── scripts/
│   ├── build_app.ps1            # Test, build, and release ZIP/installer/SHA256SUMS packager
│   ├── generate_icon.py         # PNG / ICO / RGBA icon generator
│   └── test_cuda_studio.py      # Experimental CUDA benchmark (Resemble-Enhance / LavaSR)
├── docs/
│   ├── ARCHITECTURE.md          # Audio pipeline design and latency breakdown
│   └── icon.png                 # Application icon
├── .github/workflows/release.yml
├── LICENSE                      # MIT License
└── THIRD_PARTY_NOTICES.md       # Third-party licenses and academic citations
```

---

## Citations & Credits

VoiceClean uses the DeepFilterNet 3 speech enhancement model created by Hendrik Schröter et al. ([Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), dual-licensed under MIT or Apache-2.0), bundled without PyTorch via [`deepfilternet-slim`](https://github.com/kiwi-data/deepfilternet-slim) (MIT).

```bibtex
@inproceedings{schroeter2023deepfilternet3,
  title={{DeepFilterNet3}: Perceptually Motivated Real-Time Speech Enhancement},
  author={Schr{\"o}ter, Hendrik and Rosenkranz, Tobias and Escalante-B., Alberto N. and Maier, Andreas},
  booktitle={INTERSPEECH 2023},
  year={2023},
  eprint={2305.08227}
}
```

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the full citation list (`arXiv:2110.05588`, `arXiv:2205.05474`, `arXiv:2305.08227`) and all dependency licenses.

---

## License

Released under the [MIT License](LICENSE).
