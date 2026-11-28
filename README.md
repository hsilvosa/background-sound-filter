<p align="center">
  <img src="docs/icon.png" width="110" alt="VoiceClean Icon" />
</p>

<h1 align="center">VoiceClean — Background Sound Filter</h1>

<p align="center">
  Supresor de ruido de micrófono en tiempo real para Windows, nativo en <strong>Rust</strong> y potenciado por <strong>DeepFilterNet 3</strong>.<br/>
  <strong>0 % uso de GPU</strong> · Voz natural y fluida · Bandeja del sistema · Auto-reconexión WASAPI.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-1.100+-orange?logo=rust" alt="Rust" />
  <img src="https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6?logo=windows" alt="Windows" />
  <img src="https://img.shields.io/badge/GPU%20Usage-0%25-10B981" alt="0% GPU" />
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT License" />
</p>

---

## Por qué VoiceClean

**VoiceClean** nace como alternativa ligera, abierta y estable a **NVIDIA Broadcast** para eliminar ruido de fondo (teclado mecánico, ventiladores, clics, tráfico) manteniendo tu voz **natural y sin recortes de sílabas**:

- **0 % de GPU siempre:** corre 100 % en CPU usando la red neuronal **DeepFilterNet 3** (~`0,615 ms` por bloque de 10 ms en un Ryzen 7 5700X, `RTF = 0,061`). No ocupa Tensor Cores ni VRAM ni impide que la gráfica entre en reposo.
- **3 modos + control fino en vivo:**
  - `Natural` (`35 dB`, sin post-filtro, sin gate) — máxima fidelidad vocal.
  - `Balanced` (`60 dB`, post-filtro `0,02`, sin gate) — equilibrio estándar recomendado.
  - `Strong` (`100 dB`, post-filtro `0,03`, *Soft Gate* `-18 dB`) — silencio total en pausas.
  - Deslizadores de atenuación (`10–100 dB`), *post-filter*, filtro paso alto a `75 Hz` (vibraciones/golpes de mesa) y botón **Bypass** instantáneo.
- **Fiable en el día a día:** anillos *lock-free* sobre Windows WASAPI, control de deriva de reloj y **auto-reconexión** automática al desconectar dispositivos USB o suspender Windows.
- **Bandeja del sistema inteligente:** al cerrar la ventana se minimiza a la bandeja pausando el renderizado (**0 % GPU en reposo**), con icono dinámico (cian activo / ámbar bypass) y menú contextual rápido.
- **Monitor opcional ("Escucharme"):** prueba tu voz limpia en auriculares antes de enviarla a Discord, OBS o juegos vía **VB-Cable**.

---

## Comparativa real

| Característica | VoiceClean (DeepFilterNet 3) | NVIDIA Broadcast (Noise Removal) |
| :--- | :--- | :--- |
| **Uso de GPU / VRAM** | **0 % GPU / 0 MB VRAM** | Alto (Tensor Cores + ~500–1000 MB VRAM) |
| **Tiempo DSP por frame (10 ms)** | **~0,62 ms** (`RTF ~ 0,06`) | Variable según carga de GPU |
| **Naturalidad de voz** | Alta (sin cortes agresivos de sílabas) | Agresivo en entornos ruidosos |
| **Auto-reconexión USB / suspensión** | Integrada (supervisor WASAPI) | Propensa a quedarse muda |
| **Peso / Licencia** | ~26 MB portable · **MIT** | Instalador pesado · Propietario |

---

## Instalación rápida (Windows x64)

### 1. Descargar la app
Descarga el último `VoiceClean-vX.Y.Z-windows-x64.zip` desde [**Releases**](https://github.com/hsilvosa/background-sound-filter/releases), descomprímelo y ejecuta `voiceclean.exe`.

### 2. Configurar micrófono virtual (VB-Cable)
1. Descarga e instala el driver gratuito [**VB-Cable**](https://vb-audio.com/Cable/) (también hay acceso directo dentro de VoiceClean).
2. *(Importante tras instalar VB-Cable)*: Windows suele cambiar tus altavoces por defecto a `CABLE Input`. En la barra de tareas (icono de altavoz), vuelve a seleccionar tus **altavoces o auriculares reales** como salida de Windows (VoiceClean te mostrará un aviso si detecta que sigue en `CABLE Input`).
3. En **VoiceClean**:
   - **Micrófono:** tu micrófono físico.
   - **Salida virtual:** `Auto (VB-Cable Input)` (prioriza automáticamente `CABLE Input` de 2 canales).
4. En **Discord / OBS / Teams / Juegos:** selecciona **`CABLE Output (VB-Audio Virtual Cable)`** como dispositivo de entrada.

---

## Compilar desde código fuente

Requisitos en Windows:
- [Rust](https://rustup.rs/) (`stable-x86_64-pc-windows-msvc`) + Visual Studio Build Tools (C++).
- [uv](https://docs.astral.sh/uv/) (Python 3.12) para extraer `deepfilter.dll`, `DeepFilterNet3_onnx.tar.gz` y generar los iconos.

```powershell
# 1. Instalar dependencias Python (incluye deepfilternet-slim) y generar iconos
uv sync --no-install-project
uv run --no-project python scripts/generate_icon.py

# 2. Pasar tests, compilar --release y empaquetar dist/VoiceClean + ZIP
.\scripts\build_app.ps1

# 3. Verificación rápida de la app compilada
.\dist\VoiceClean\voiceclean.exe --self-check
```

---

## Estructura del proyecto

```text
├── app/                         # Aplicación nativa de escritorio en Rust
│   ├── assets/                  # Icono multi-resolución (.ico) y RGBA embebido
│   ├── src/
│   │   ├── main.rs              # Punto de entrada GUI + --self-check
│   │   ├── df_ffi.rs            # Bindings FFI seguros hacia deepfilter.dll (libDF)
│   │   ├── dsp.rs               # Cadena HPF 75Hz -> DF3 -> Soft Gate -> Limitador
│   │   ├── audio.rs             # Captura/salida WASAPI lock-free + auto-reconexión
│   │   ├── tray.rs              # Bandeja del sistema e icono dinámico activo/bypass
│   │   ├── ui.rs                # Interfaz oscura eframe/egui con vúmetros peak-hold
│   │   └── config.rs            # Persistencia en %APPDATA% y autoinicio en Windows
│   ├── build.rs                 # Embebe icono y metadatos en voiceclean.exe
│   └── Cargo.toml
├── src/voiceclean/              # Prototipo CLI en Python para pruebas A/B y benchmarks
├── tests/                       # Suite de pruebas automatizadas del prototipo Python
├── scripts/
│   ├── build_app.ps1            # Build, test y empaquetado Release ZIP + SHA256SUMS
│   ├── generate_icon.py         # Generador de iconos PNG / ICO / RGBA
│   └── test_cuda_studio.py      # Benchmark experimental CUDA (Resemble-Enhance / LavaSR)
├── docs/
│   ├── ARCHITECTURE.md          # Detalles técnicos de latencia y arquitectura WASAPI
│   └── icon.png                 # Logotipo de la aplicación
├── .github/workflows/release.yml
├── LICENSE                      # Licencia MIT
└── THIRD_PARTY_NOTICES.md       # Atribuciones, licencias y citas académicas
```

---

## Citas académicas y créditos

Este proyecto utiliza el motor y modelo **DeepFilterNet 3** desarrollado por **Hendrik Schröter et al.** ([Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), licencia dual MIT / Apache-2.0), empaquetado sin PyTorch gracias a [`deepfilternet-slim`](https://github.com/kiwi-data/deepfilternet-slim) (MIT).

```bibtex
@inproceedings{schroeter2023deepfilternet3,
  title={{DeepFilterNet3}: Perceptually Motivated Real-Time Speech Enhancement},
  author={Schr{\"o}ter, Hendrik and Rosenkranz, Tobias and Escalante-B., Alberto N. and Maier, Andreas},
  booktitle={INTERSPEECH 2023},
  year={2023},
  eprint={2305.08227}
}
```

Consulta [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) para ver todas las citas completas (`arXiv:2110.05588`, `arXiv:2205.05474`, `arXiv:2305.08227`) y las licencias de cada dependencia.

---

## Licencia

Distribuido bajo la licencia **MIT** — la más permisiva y compatible con el núcleo DeepFilterNet (`MIT OR Apache-2.0`) y los *crates* Rust utilizados. Consulta [`LICENSE`](LICENSE) para más detalles.
