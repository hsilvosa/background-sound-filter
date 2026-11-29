# VoiceClean Technical Architecture

## 1. Real-Time Audio Pipeline (48 kHz · 10 ms Frames)

```text
WASAPI Mic ──► [SPSC RingBuffer] ──► DSP Thread (audio-dsp) ──► [SPSC RingBuffer] ──► VB-Cable (CABLE Input)
                                              │                                                │
                                              ├─ 1. 2nd-order Butterworth HPF (75 Hz)          └─► (Optional) Headphone monitor
                                              ├─ 2. DeepFilterNet 3 (df_process_frame, 480 samples)
                                              ├─ 3. Optional Soft Gate (-18 dB, 350 ms hold)
                                              └─ 4. Soft Limiter (0.92 knee, +/-0.999 ceiling)
```

### Latency & Stability Guarantees
- Lock-free WASAPI callbacks: `cpal` audio callbacks perform no heap allocations or mutex waits, only reading and writing lock-free SPSC ring buffers (`ringbuf`).
- Event-driven DSP scheduling: `audio-dsp` runs at `THREAD_PRIORITY_HIGHEST` on Windows and sleeps via `thread::park_timeout` until the capture callback unparks it as soon as 480 samples (10 ms) arrive.
- Bounded ring buffering: playback starts draining immediately on 1-frame prime, while input (> 30 ms) and output (> 10 ms excess) clock-drift trimmers keep end-to-end buffering tight.
- WASAPI auto-reconnect: the `audio-supervisor` thread owns `cpal::Stream` instances, detects stream errors on device unplug or system sleep, and rebuilds streams every 1.5 s without reloading `deepfilter.dll`.
- VB-Cable loop protection & latency check:
  - Auto output selection prioritizes 2-channel `CABLE Input` over `CABLE In 16ch`.
  - Auto input selection skips `CABLE Output` if Windows accidentally sets it as default microphone.
  - Reads `VBAudioCableWDM_Latency` from the Windows registry and warns if VB-Cable is still at its high default (`7168` samples).
- Idle tray mode: hiding the window stops `egui` repaints, while dedicated tray listener threads handle menu actions and wake/close the Win32 `HWND` directly (`ShowWindow`, `SetForegroundWindow`, `PostMessageW`).

## 2. Measured Performance (AMD Ryzen 7 5700X)

| Metric | Observed Value |
| :--- | :--- |
| Inference backend | CPU (DeepFilterNet 3, no GPU required) |
| Mean DSP time per 10 ms frame | ~0.53–0.61 ms (RTF ~ 0.05–0.06) |
| Executable size (`voiceclean.exe`) | ~5.8 MB (+ 13.7 MB `deepfilter.dll` + 8.0 MB ONNX archive) |
| Typical runtime memory | ~30–60 MB |
