<p align="center">
  <img src="docs/icon.png" width="110" alt="VoiceClean Icon" />
</p>

<h1 align="center">VoiceClean — Background Sound Filter</h1>

<p align="center">
  Real-time microphone noise suppression for Windows, written in Rust and powered by DeepFilterNet 3.<br/>
  Low-overhead CPU processing · Natural voice preservation · System tray · WASAPI auto-reconnect.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-1.100+-orange?logo=rust" alt="Rust" />
  <img src="https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6?logo=windows" alt="Windows" />
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT License" />
</p>

---

## Overview

VoiceClean is a lightweight desktop noise suppressor designed to deliver high-quality speech enhancement with minimal compute overhead. It removes steady and transient background noise (mechanical keyboards, fans, mouse clicks, room hum) in real time without clipping speech syllables or needing a GPU.

- Low-compute CPU inference: runs on the CPU using DeepFilterNet 3 (~0.55 ms per 10 ms frame on a Ryzen 7 5700X, RTF ~ 0.055), no GPU required.
- Three presets and live tuning:
  - `Natural` (`35 dB` attenuation limit, no post-filter, no gate) for maximum vocal fidelity.
  - `Balanced` (`60 dB` attenuation limit, `0.02` post-filter, no gate) as the default everyday setting.
  - `Strong` (`100 dB` attenuation limit, `0.03` post-filter, `-18 dB` soft gate) for silence between phrases.
  - Live sliders for attenuation limit (`10–100 dB`), post-filter strength, `75 Hz` high-pass filter, and an instant bypass toggle.
- Lock-free WASAPI audio pipeline: SPSC ring buffers between capture, DSP, and playback threads with clock-drift trimming and automatic recovery if a USB mic is unplugged or Windows wakes from sleep.
- System tray integration: closing the window hides it to the tray and stops UI rendering while hidden, with active/bypass status icons and quick menu controls.
- Optional headphone monitor: audition your processed voice locally before routing it to Discord, OBS, or games via VB-Cable.

---

## Quick Setup (Windows x64)

### 1. Download
Grab the latest `VoiceClean-vX.Y.Z-windows-x64.zip` archive from [Releases](https://github.com/hsilvosa/background-sound-filter/releases), extract it anywhere, and launch `voiceclean.exe`.

### 2. Virtual Microphone Routing (VB-Cable)
1. Install the free [VB-Cable](https://vb-audio.com/Cable/) virtual audio driver (a shortcut button is also included inside the app).
2. *(Important after installing VB-Cable)*: Windows often switches your default playback device to `CABLE Input`. Switch your Windows output back to your real speakers or headphones from the taskbar sound menu (VoiceClean displays a warning banner if `CABLE Input` is still selected as the Windows default output).
3. In VoiceClean:
   - Microphone: select your physical microphone.
   - Virtual Output: leave on `Auto (CABLE Input)` (automatically prefers 2-channel `CABLE Input`).
4. In Discord, OBS, Teams, or games: choose `CABLE Output (VB-Audio Virtual Cable)` as your input device.
5. *(Optional, for minimum delay)*: VB-Cable defaults to a `7168`-sample buffer (~75–110 ms roundtrip). If you notice a slight delay in Discord, open `C:\Program Files\VB\CABLE\VBCABLE_ControlPanel.exe` as Administrator (or click `Panel VB-Cable` in VoiceClean's warning banner), set `Options -> Set Max Latency` to `1024` (or `2048`), and run `Options -> Restart Audio Engine`.

---

## Build from Source

Requirements on Windows:
- [Rust](https://rustup.rs/) (`stable-x86_64-pc-windows-msvc`) and Visual Studio C++ Build Tools.
- [uv](https://docs.astral.sh/uv/) (Python 3.12) to fetch `deepfilter.dll`, `DeepFilterNet3_onnx.tar.gz`, and generate icon assets.

```powershell
# 1. Install Python dependencies (including deepfilternet-slim) and generate icons
uv sync --no-install-project
uv run --no-project python scripts/generate_icon.py

# 2. Run Rust tests, build release binary, and package dist/VoiceClean + ZIP
.\scripts\build_app.ps1

# 3. Verify the packaged binary
.\dist\VoiceClean\voiceclean.exe --self-check
```

---

## Project Structure

```text
├── app/                         # Native Rust Windows desktop application
│   ├── assets/                  # Multi-resolution .ico and embedded 64x64 RGBA icon
│   ├── src/
│   │   ├── main.rs              # GUI entry point and --self-check CLI benchmark
│   │   ├── df_ffi.rs            # FFI bindings to deepfilter.dll (libDF)
│   │   ├── dsp.rs               # 75 Hz HPF -> DeepFilterNet 3 -> Soft Gate -> Limiter
│   │   ├── audio.rs             # Lock-free WASAPI I/O and auto-reconnect supervisor
│   │   ├── tray.rs              # System tray menu, dynamic icons, and Win32 window control
│   │   ├── ui.rs                # Dark eframe/egui control panel with peak-hold meters
│   │   └── config.rs            # %APPDATA% JSON persistence and Windows autostart
│   ├── build.rs                 # Embeds application icon and Windows metadata
│   └── Cargo.toml
├── src/voiceclean/              # Python CLI prototype for offline A/B evaluation
├── tests/                       # Automated tests for the Python prototype
├── scripts/
│   ├── build_app.ps1            # Test, build, and release ZIP/SHA256SUMS packager
│   ├── generate_icon.py         # PNG / ICO / RGBA icon generator
│   └── test_cuda_studio.py      # Experimental CUDA benchmark (Resemble-Enhance / LavaSR)
├── docs/
│   ├── ARCHITECTURE.md          # Audio pipeline design and latency benchmarks
│   └── icon.png                 # Application icon
├── .github/workflows/release.yml
├── LICENSE                      # MIT License
└── THIRD_PARTY_NOTICES.md       # Third-party licenses and academic citations
```

---

## Citations & Credits

VoiceClean uses the DeepFilterNet 3 speech enhancement model created by Hendrik Schröter et al. ([Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), dual-licensed under MIT or Apache-2.0), bundled cleanly without PyTorch via [`deepfilternet-slim`](https://github.com/kiwi-data/deepfilternet-slim) (MIT).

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

Released under the [MIT License](LICENSE), chosen for maximum compatibility with DeepFilterNet (`MIT OR Apache-2.0`) and the underlying Rust crates.
