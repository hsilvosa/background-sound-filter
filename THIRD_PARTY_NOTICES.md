# Third-Party Notices & Attributions

This project (`VoiceClean` / `background-sound-filter`) is licensed under the MIT License (see [`LICENSE`](LICENSE)).
It redistributes or interfaces with the following open-source libraries, neural models, and optional external drivers:

---

## 1. DeepFilterNet 3 (Core Noise Suppression Engine)

- Upstream repository: <https://github.com/Rikorose/DeepFilterNet>
- Author & copyright: Copyright (c) Hendrik Schröter and contributors
- License: Dual-licensed under MIT or Apache-2.0
- Bundled artifacts: `deepfilter.dll` (`libDF` C API runtime) and `DeepFilterNet3_onnx.tar.gz` (DeepFilterNet3 weights), packaged via [`deepfilternet-slim`](https://github.com/kiwi-data/deepfilternet-slim) (MIT License, Copyright (c) 2026 kiwi-data).

### Academic Citations

If you use this software in academic work or derivative publications, please cite the DeepFilterNet papers:

```bibtex
@inproceedings{schroeter2022deepfilternet,
  title={{DeepFilterNet}: A Low Complexity Speech Enhancement Framework for Full-Band Audio based on Deep Filtering},
  author={Schr{\"o}ter, Hendrik and Escalante-B., Alberto N. and Rosenkranz, Tobias and Maier, Andreas},
  booktitle={ICASSP 2022 - IEEE International Conference on Acoustics, Speech and Signal Processing},
  year={2022},
  eprint={2110.05588}
}

@inproceedings{schroeter2022deepfilternet2,
  title={{DeepFilterNet2}: Towards Real-Time Speech Enhancement on Embedded Devices for Full-Band Audio},
  author={Schr{\"o}ter, Hendrik and Escalante-B., Alberto N. and Rosenkranz, Tobias and Maier, Andreas},
  booktitle={IWAENC 2022 - International Workshop on Acoustic Signal Enhancement},
  year={2022},
  eprint={2205.05474}
}

@inproceedings{schroeter2023deepfilternet3,
  title={{DeepFilterNet3}: Perceptually Motivated Real-Time Speech Enhancement},
  author={Schr{\"o}ter, Hendrik and Rosenkranz, Tobias and Escalante-B., Alberto N. and Maier, Andreas},
  booktitle={INTERSPEECH 2023},
  year={2023},
  eprint={2305.08227}
}
```

---

## 2. Rust Crates (`app/Cargo.toml`)

All Rust dependencies used by the native `VoiceClean` Windows application are permissively licensed:

| Crate | License | Purpose |
| :--- | :--- | :--- |
| `cpal` | Apache-2.0 | Cross-platform / Windows WASAPI fallback audio I/O |
| `windows` | MIT OR Apache-2.0 | Low-latency Windows `IAudioClient3` WASAPI bindings |
| `eframe` / `egui` | MIT OR Apache-2.0 | Native immediate-mode UI framework |
| `tray-icon` / `muda` | MIT OR Apache-2.0 | Windows system tray icon and context menu |
| `ringbuf` | MIT OR Apache-2.0 | Lock-free SPSC ring buffers |
| `crossbeam-channel` | MIT OR Apache-2.0 | Multi-producer/consumer message channels |
| `libloading` | ISC | Dynamic loading of `deepfilter.dll` |
| `serde` / `serde_json` | MIT OR Apache-2.0 | Persistent JSON configuration |
| `directories` | MIT OR Apache-2.0 | Standard `%APPDATA%` path resolution |
| `winreg` | MIT | Windows `HKCU` autostart registry entry |
| `open` | MIT | Opening external URLs / Windows Sound settings |
| `winres` *(build)* | MIT | Embedding application icon & version metadata |

---

## 3. Virtual Audio Driver (Not Bundled)

- VB-Cable (VB-Audio Virtual Cable): <https://vb-audio.com/Cable/>
- License: Freeware / Donationware by VB-Audio Software (Vincent Burel).
- VB-Cable is not redistributed in this repository or release archives; users install it separately on Windows.

---

## 4. Python Prototype & Experimental Benchmarks (`src/` & `scripts/`)

The repository preserves the Python CLI prototype (`src/voiceclean/`) and experimental quality benchmarks (`scripts/test_cuda_studio.py`), which interface with optional open-source models downloaded at runtime only when explicitly invoked:

- DPDFNet (`Ceva-IP/DPDFNet`): <https://github.com/ceva-ip/DPDFNet> — Apache-2.0 License
- LavaSR (`ysharma3501/LavaSR` / `Topping1/LavaSR-ONNX`): <https://github.com/ysharma3501/LavaSR> — Apache-2.0 License
- Resemble Enhance (`resemble-ai/resemble-enhance`): <https://github.com/resemble-ai/resemble-enhance> — MIT License
- NumPy / SciPy / sounddevice / psutil / onnxruntime-directml: BSD-3-Clause / MIT Licenses
