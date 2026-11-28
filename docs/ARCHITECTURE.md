# Arquitectura técnica de VoiceClean

## 1. Cadena de audio en tiempo real (48 kHz · 10 ms)

```text
Micrófono WASAPI ──► [RingBuffer SPSC] ──► Hilo DSP (audio-dsp) ──► [RingBuffer SPSC] ──► VB-Cable (CABLE Input)
                                                 │                                              │
                                                 ├─ 1. Paso alto Butterworth 2º orden (75 Hz)   └─► (Opcional) Monitor auriculares
                                                 ├─ 2. DeepFilterNet 3 (df_process_frame, 480 muestras)
                                                 ├─ 3. Soft Gate opcional (-18 dB, hold 350 ms)
                                                 └─ 4. Limitador suave (knee 0.92, techo ±0.999)
```

### Garantías de latencia y estabilidad
- **Callbacks WASAPI sin bloqueos (*lock-free*):** los callbacks de `cpal` nunca hacen asignaciones dinámicas ni esperan mutex; solo empujan/leen muestras en anillos SPSC (`ringbuf`).
- **Control de deriva de reloj (*clock-drift guard*):** si el micrófono USB y `CABLE Input` acumulan deriva tras horas de uso (> 100 ms en el anillo de entrada), el hilo DSP recorta el excedente manteniendo la latencia acotada.
- **Auto-reconexión WASAPI:** el hilo supervisor (`audio-supervisor`) posee los `cpal::Stream`, detecta errores de flujo (desconexión USB o suspensión de Windows) y reconstruye los streams cada 1,5 s sin recargar `deepfilter.dll`.
- **Protección contra bucles VB-Cable:**
  - En selección automática de salida se prioriza siempre `CABLE Input` de 2 canales (evitando `CABLE In 16ch`).
  - En selección automática de entrada se ignora `CABLE Output` si Windows lo hubiera fijado por error.
- **0 % GPU en segundo plano:** al minimizar a la bandeja del sistema (`ViewportCommand::Visible(false)`), `eframe` deja de programar repintados; un hilo dedicado escucha `MenuEvent` y `TrayIconEvent` para despertar la ventana bajo demanda.

## 2. Rendimiento medido (AMD Ryzen 7 5700X)

| Métrica | Valor observado |
| :--- | :--- |
| Uso de GPU | **0 %** (inferencia 100 % en CPU) |
| Tiempo medio por bloque de 10 ms | **~0,615 ms** (`RTF = 0,061`) |
| Tamaño del binario `voiceclean.exe` | **~5,3 MB** (+ `deepfilter.dll` 13 MB + modelo 7,6 MB) |
| Tamaño de ventana / RAM típico | Ligero (~30–60 MB en ejecución) |
