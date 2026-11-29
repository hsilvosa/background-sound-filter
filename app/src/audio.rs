//! Windows WASAPI audio capture/playback, lock-free SPSC rings, monitor, and auto-reconnect.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{BufferSize, Device, Host, SampleFormat, SampleRate, Stream, StreamConfig};
use crossbeam_channel::{unbounded, Receiver, Sender};
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};

use crate::config::AppConfig;
use crate::dsp::{FrameTelemetry, VoiceCleanDsp, FRAME_SIZE, SAMPLE_RATE};

const RING_CAPACITY: usize = SAMPLE_RATE as usize / 2; // 500 ms lock-free ring
const DRIFT_TRIM_THRESHOLD: usize = FRAME_SIZE * 3; // 30 ms max input backlog

#[derive(Debug, Clone)]
pub struct AudioDeviceInfo {
    pub name: String,
    pub is_default: bool,
    pub is_vbcable: bool,
}

#[derive(Debug, Clone, Default)]
pub struct DeviceList {
    pub inputs: Vec<AudioDeviceInfo>,
    pub outputs: Vec<AudioDeviceInfo>,
    pub has_vbcable: bool,
    pub windows_default_output_is_vbcable: bool,
    pub vbcable_latency_samples: Option<u32>,
}

#[cfg(target_os = "windows")]
fn read_vbcable_latency_samples() -> Option<u32> {
    use winreg::enums::HKEY_LOCAL_MACHINE;
    use winreg::RegKey;
    let hklm = RegKey::predef(HKEY_LOCAL_MACHINE);
    let key = hklm
        .open_subkey("SYSTEM\\CurrentControlSet\\Services\\VB-Cable")
        .ok()?;
    key.get_value::<u32, _>("VBAudioCableWDM_Latency").ok()
}

#[cfg(not(target_os = "windows"))]
fn read_vbcable_latency_samples() -> Option<u32> {
    None
}

#[cfg(target_os = "windows")]
fn elevate_dsp_thread_priority() {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadPriority(h_thread: isize, n_priority: i32) -> i32;
    }
    const THREAD_PRIORITY_HIGHEST: i32 = 2;
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
}

#[cfg(not(target_os = "windows"))]
fn elevate_dsp_thread_priority() {}

pub fn wasapi_host() -> Host {
    cpal::host_from_id(cpal::HostId::Wasapi).unwrap_or_else(|_| cpal::default_host())
}

fn is_vbcable_primary_input(name: &str) -> bool {
    let low = name.to_lowercase();
    low.contains("cable input") && !low.contains("16ch")
}

fn is_vbcable_output(name: &str) -> bool {
    let low = name.to_lowercase();
    low.contains("cable input") || low.contains("cable in") || low.contains("vb-audio")
}

fn is_vbcable_mic(name: &str) -> bool {
    let low = name.to_lowercase();
    low.contains("cable output") || low.contains("vb-audio")
}

pub fn list_wasapi_devices() -> DeviceList {
    let host = wasapi_host();
    let def_in = host.default_input_device().and_then(|d| d.name().ok());
    let def_out = host.default_output_device().and_then(|d| d.name().ok());
    let windows_default_output_is_vbcable = def_out
        .as_deref()
        .map(is_vbcable_output)
        .unwrap_or(false);

    let mut inputs = Vec::new();
    if let Ok(devs) = host.input_devices() {
        for dev in devs {
            if let Ok(name) = dev.name() {
                let is_default = def_in.as_deref() == Some(name.as_str());
                inputs.push(AudioDeviceInfo {
                    is_vbcable: is_vbcable_mic(&name),
                    name,
                    is_default,
                });
            }
        }
    }

    let mut outputs = Vec::new();
    let mut has_vbcable = false;
    if let Ok(devs) = host.output_devices() {
        for dev in devs {
            if let Ok(name) = dev.name() {
                let is_default = def_out.as_deref() == Some(name.as_str());
                let is_vb = is_vbcable_output(&name);
                if is_vb {
                    has_vbcable = true;
                }
                outputs.push(AudioDeviceInfo {
                    name,
                    is_default,
                    is_vbcable: is_vb,
                });
            }
        }
    }

    let vbcable_latency_samples = if has_vbcable {
        read_vbcable_latency_samples()
    } else {
        None
    };

    DeviceList {
        inputs,
        outputs,
        has_vbcable,
        windows_default_output_is_vbcable,
        vbcable_latency_samples,
    }
}

pub struct Telemetry {
    in_rms_db_x10: AtomicI32,
    out_rms_db_x10: AtomicI32,
    lsnr_db_x10: AtomicI32,
    avg_proc_us: AtomicU32,
    xruns: AtomicU64,
    status_code: AtomicU8, // 0 = reconnecting, 1 = active, 2 = error
    status_msg: Mutex<String>,
}

impl Telemetry {
    fn new() -> Self {
        Self {
            in_rms_db_x10: AtomicI32::new(-900),
            out_rms_db_x10: AtomicI32::new(-900),
            lsnr_db_x10: AtomicI32::new(0),
            avg_proc_us: AtomicU32::new(0),
            xruns: AtomicU64::new(0),
            status_code: AtomicU8::new(0),
            status_msg: Mutex::new("Iniciando audio WASAPI...".to_string()),
        }
    }

    fn set_status(&self, code: u8, msg: impl Into<String>) {
        self.status_code.store(code, Ordering::Relaxed);
        if let Ok(mut guard) = self.status_msg.lock() {
            *guard = msg.into();
        }
    }

    fn record_frame(&self, t: &FrameTelemetry, proc_us: u32) {
        self.in_rms_db_x10
            .store((t.in_rms_db * 10.0) as i32, Ordering::Relaxed);
        self.out_rms_db_x10
            .store((t.out_rms_db * 10.0) as i32, Ordering::Relaxed);
        self.lsnr_db_x10
            .store((t.lsnr_db * 10.0) as i32, Ordering::Relaxed);
        let prev = self.avg_proc_us.load(Ordering::Relaxed);
        let ema = if prev == 0 {
            proc_us
        } else {
            (prev * 19 + proc_us) / 20
        };
        self.avg_proc_us.store(ema, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> TelemetrySnapshot {
        let msg = self
            .status_msg
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        TelemetrySnapshot {
            in_rms_db: self.in_rms_db_x10.load(Ordering::Relaxed) as f32 / 10.0,
            out_rms_db: self.out_rms_db_x10.load(Ordering::Relaxed) as f32 / 10.0,
            lsnr_db: self.lsnr_db_x10.load(Ordering::Relaxed) as f32 / 10.0,
            avg_proc_ms: self.avg_proc_us.load(Ordering::Relaxed) as f32 / 1000.0,
            xruns: self.xruns.load(Ordering::Relaxed),
            status_code: self.status_code.load(Ordering::Relaxed),
            status_msg: msg,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TelemetrySnapshot {
    pub in_rms_db: f32,
    pub out_rms_db: f32,
    pub lsnr_db: f32,
    pub avg_proc_ms: f32,
    pub xruns: u64,
    pub status_code: u8,
    pub status_msg: String,
}

enum DspMsg {
    UpdateConfig(AppConfig),
    AttachRings {
        in_cons: HeapCons<f32>,
        out_prod: HeapProd<f32>,
        mon_prod: Option<HeapProd<f32>>,
    },
    DetachRings,
    Shutdown,
}

enum SupMsg {
    UpdateDevices(AppConfig),
    Restart,
    Shutdown,
}

#[derive(Clone)]
pub struct AudioControlHandle {
    dsp_tx: Sender<DspMsg>,
    sup_tx: Sender<SupMsg>,
    shutdown: Arc<AtomicBool>,
    dsp_thread: Arc<OnceLock<thread::Thread>>,
}

impl AudioControlHandle {
    pub fn update_dsp_config(&self, cfg: AppConfig) {
        let _ = self.dsp_tx.send(DspMsg::UpdateConfig(cfg));
        if let Some(t) = self.dsp_thread.get() {
            t.unpark();
        }
    }

    pub fn request_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let _ = self.sup_tx.send(SupMsg::Shutdown);
        let _ = self.dsp_tx.send(DspMsg::Shutdown);
        if let Some(t) = self.dsp_thread.get() {
            t.unpark();
        }
    }
}

pub struct AudioController {
    dsp_tx: Sender<DspMsg>,
    sup_tx: Sender<SupMsg>,
    pub telemetry: Arc<Telemetry>,
    shutdown: Arc<AtomicBool>,
    dsp_thread: Arc<OnceLock<thread::Thread>>,
    handles: Vec<JoinHandle<()>>,
}

impl AudioController {
    pub fn start(initial_cfg: AppConfig) -> Result<Self, String> {
        let dsp = VoiceCleanDsp::new(&initial_cfg)?;
        let telemetry = Arc::new(Telemetry::new());
        let shutdown = Arc::new(AtomicBool::new(false));
        let dsp_thread = Arc::new(OnceLock::new());

        let (dsp_tx, dsp_rx) = unbounded::<DspMsg>();
        let (sup_tx, sup_rx) = unbounded::<SupMsg>();

        let dsp_handle = {
            let tel = Arc::clone(&telemetry);
            let shut = Arc::clone(&shutdown);
            let dt = Arc::clone(&dsp_thread);
            thread::Builder::new()
                .name("audio-dsp".to_string())
                .spawn(move || run_dsp_worker(dsp, dsp_rx, tel, shut, dt))
                .map_err(|e| format!("No se pudo lanzar hilo DSP: {e}"))?
        };

        let sup_handle = {
            let tel = Arc::clone(&telemetry);
            let shut = Arc::clone(&shutdown);
            let dt = Arc::clone(&dsp_thread);
            let dsp_tx_clone = dsp_tx.clone();
            thread::Builder::new()
                .name("audio-supervisor".to_string())
                .spawn(move || run_supervisor(initial_cfg, sup_rx, dsp_tx_clone, tel, shut, dt))
                .map_err(|e| format!("No se pudo lanzar hilo supervisor: {e}"))?
        };

        Ok(Self {
            dsp_tx,
            sup_tx,
            telemetry,
            shutdown,
            dsp_thread,
            handles: vec![sup_handle, dsp_handle],
        })
    }

    pub fn control_handle(&self) -> AudioControlHandle {
        AudioControlHandle {
            dsp_tx: self.dsp_tx.clone(),
            sup_tx: self.sup_tx.clone(),
            shutdown: Arc::clone(&self.shutdown),
            dsp_thread: Arc::clone(&self.dsp_thread),
        }
    }

    pub fn request_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let _ = self.sup_tx.send(SupMsg::Shutdown);
        let _ = self.dsp_tx.send(DspMsg::Shutdown);
        if let Some(t) = self.dsp_thread.get() {
            t.unpark();
        }
    }

    pub fn update_dsp_config(&self, cfg: AppConfig) {
        let _ = self.dsp_tx.send(DspMsg::UpdateConfig(cfg));
        if let Some(t) = self.dsp_thread.get() {
            t.unpark();
        }
    }

    pub fn update_devices(&self, cfg: AppConfig) {
        let _ = self.sup_tx.send(SupMsg::UpdateDevices(cfg));
    }

    pub fn restart_streams(&self) {
        let _ = self.sup_tx.send(SupMsg::Restart);
    }

    pub fn stop(&mut self) {
        if self.shutdown.swap(true, Ordering::SeqCst) {
            return;
        }
        let _ = self.sup_tx.send(SupMsg::Shutdown);
        let _ = self.dsp_tx.send(DspMsg::Shutdown);
        if let Some(t) = self.dsp_thread.get() {
            t.unpark();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for AudioController {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_dsp_worker(
    mut dsp: VoiceCleanDsp,
    rx: Receiver<DspMsg>,
    telemetry: Arc<Telemetry>,
    shutdown: Arc<AtomicBool>,
    dsp_thread: Arc<OnceLock<thread::Thread>>,
) {
    elevate_dsp_thread_priority();
    let _ = dsp_thread.set(thread::current());

    let mut in_cons: Option<HeapCons<f32>> = None;
    let mut out_prod: Option<HeapProd<f32>> = None;
    let mut mon_prod: Option<HeapProd<f32>> = None;

    let mut frame_in = [0.0f32; FRAME_SIZE];
    let mut frame_out = [0.0f32; FRAME_SIZE];

    while !shutdown.load(Ordering::Relaxed) {
        while let Ok(msg) = rx.try_recv() {
            match msg {
                DspMsg::UpdateConfig(cfg) => dsp.update_settings(&cfg),
                DspMsg::AttachRings {
                    in_cons: ic,
                    out_prod: op,
                    mon_prod: mp,
                } => {
                    dsp.reset();
                    in_cons = Some(ic);
                    out_prod = Some(op);
                    mon_prod = mp;
                }
                DspMsg::DetachRings => {
                    in_cons = None;
                    out_prod = None;
                    mon_prod = None;
                }
                DspMsg::Shutdown => return,
            }
        }

        let Some(ic) = in_cons.as_mut() else {
            thread::park_timeout(Duration::from_millis(5));
            continue;
        };

        if ic.occupied_len() < FRAME_SIZE {
            thread::park_timeout(Duration::from_millis(5));
            continue;
        }

        // Clock-drift guard on input ring (keep <= 30 ms buffered)
        let occ = ic.occupied_len();
        if occ > DRIFT_TRIM_THRESHOLD {
            let drop_n = occ - FRAME_SIZE;
            ic.skip(drop_n);
            telemetry.xruns.fetch_add(1, Ordering::Relaxed);
        }

        for slot in frame_in.iter_mut() {
            *slot = ic.try_pop().unwrap_or(0.0);
        }

        let t0 = Instant::now();
        let tel = dsp.process_frame(&frame_in, &mut frame_out);
        let proc_us = t0.elapsed().as_micros() as u32;
        telemetry.record_frame(&tel, proc_us);

        if let Some(op) = out_prod.as_mut() {
            for &s in frame_out.iter() {
                if op.try_push(s).is_err() {
                    telemetry.xruns.fetch_add(1, Ordering::Relaxed);
                    break;
                }
            }
        }

        if let Some(mp) = mon_prod.as_mut() {
            for &s in frame_out.iter() {
                if mp.try_push(s).is_err() {
                    break;
                }
            }
        }
    }
}

struct ActiveStreams {
    _in_stream: Stream,
    _out_stream: Stream,
    _mon_stream: Option<Stream>,
    error_flag: Arc<AtomicBool>,
}

fn run_supervisor(
    mut cfg: AppConfig,
    rx: Receiver<SupMsg>,
    dsp_tx: Sender<DspMsg>,
    telemetry: Arc<Telemetry>,
    shutdown: Arc<AtomicBool>,
    dsp_thread: Arc<OnceLock<thread::Thread>>,
) {
    let mut active: Option<ActiveStreams> = None;
    let mut next_retry = Instant::now();

    while !shutdown.load(Ordering::Relaxed) {
        let mut need_restart = false;
        while let Ok(msg) = rx.try_recv() {
            match msg {
                SupMsg::UpdateDevices(new_cfg) => {
                    cfg = new_cfg;
                    need_restart = true;
                }
                SupMsg::Restart => {
                    need_restart = true;
                }
                SupMsg::Shutdown => {
                    let _ = dsp_tx.send(DspMsg::DetachRings);
                    drop(active);
                    return;
                }
            }
        }

        if let Some(ref st) = active {
            if st.error_flag.load(Ordering::Relaxed) {
                telemetry.set_status(0, "Dispositivo desconectado; reconectando...");
                need_restart = true;
            }
        }

        if need_restart {
            let _ = dsp_tx.send(DspMsg::DetachRings);
            active = None;
            next_retry = Instant::now();
        }

        if active.is_none() && Instant::now() >= next_retry {
            match open_streams(&cfg, &dsp_tx, &telemetry, &dsp_thread) {
                Ok(streams) => {
                    active = Some(streams);
                }
                Err(err) => {
                    telemetry.set_status(2, format!("Esperando audio ({err})"));
                    next_retry = Instant::now() + Duration::from_millis(1500);
                }
            }
        }

        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(SupMsg::Shutdown) => {
                let _ = dsp_tx.send(DspMsg::DetachRings);
                drop(active);
                return;
            }
            Ok(SupMsg::UpdateDevices(new_cfg)) => {
                cfg = new_cfg;
                let _ = dsp_tx.send(DspMsg::DetachRings);
                active = None;
                next_retry = Instant::now();
            }
            Ok(SupMsg::Restart) => {
                let _ = dsp_tx.send(DspMsg::DetachRings);
                active = None;
                next_retry = Instant::now();
            }
            Err(_) => {}
        }
    }

    let _ = dsp_tx.send(DspMsg::DetachRings);
    drop(active);
}

fn resolve_input(host: &Host, spec: Option<&str>) -> Result<Device, String> {
    if let Some(target) = spec {
        if let Ok(devs) = host.input_devices() {
            for dev in devs {
                if dev.name().ok().as_deref() == Some(target) {
                    return Ok(dev);
                }
            }
        }
    }

    if let Some(def) = host.default_input_device() {
        let is_loop = def
            .name()
            .ok()
            .map(|n| is_vbcable_mic(&n))
            .unwrap_or(false);
        if !is_loop {
            return Ok(def);
        }
    }

    // Avoid loopback onto CABLE Output when Windows default input was switched
    if let Ok(devs) = host.input_devices() {
        for dev in devs {
            if let Ok(name) = dev.name() {
                if !is_vbcable_mic(&name) {
                    return Ok(dev);
                }
            }
        }
    }

    host.default_input_device()
        .ok_or_else(|| "Sin microfono de entrada".to_string())
}

fn resolve_output(host: &Host, spec: Option<&str>, prefer_vbcable: bool) -> Result<Device, String> {
    if let Some(target) = spec {
        if let Ok(devs) = host.output_devices() {
            for dev in devs {
                if dev.name().ok().as_deref() == Some(target) {
                    return Ok(dev);
                }
            }
        }
    }
    if prefer_vbcable {
        // Prefer 2-channel CABLE Input over 16-channel CABLE In 16ch
        if let Ok(devs) = host.output_devices() {
            let mut fallback_vb: Option<Device> = None;
            for dev in devs {
                if let Ok(name) = dev.name() {
                    if is_vbcable_primary_input(&name) {
                        return Ok(dev);
                    }
                    if fallback_vb.is_none() && is_vbcable_output(&name) {
                        fallback_vb = Some(dev);
                    }
                }
            }
            if let Some(vb) = fallback_vb {
                return Ok(vb);
            }
        }
    }

    if let Some(def) = host.default_output_device() {
        if prefer_vbcable || !def.name().ok().map(|n| is_vbcable_output(&n)).unwrap_or(false) {
            return Ok(def);
        }
    }

    if !prefer_vbcable {
        if let Ok(devs) = host.output_devices() {
            for dev in devs {
                if let Ok(name) = dev.name() {
                    if !is_vbcable_output(&name) {
                        return Ok(dev);
                    }
                }
            }
        }
    }

    host.default_output_device()
        .ok_or_else(|| "Sin dispositivo de salida".to_string())
}

fn pick_stream_format_and_config(
    is_input: bool,
    device: &Device,
) -> Result<(StreamConfig, SampleFormat), String> {
    let default_cfg = if is_input {
        device
            .default_input_config()
            .map_err(|e| format!("default_input_config: {e}"))?
    } else {
        device
            .default_output_config()
            .map_err(|e| format!("default_output_config: {e}"))?
    };

    let sample_format = default_cfg.sample_format();
    let mut cfg: StreamConfig = default_cfg.into();

    // Prefer 48 kHz if supported in shared mode
    if cfg.sample_rate.0 != SAMPLE_RATE {
        let supports_48k = if is_input {
            device
                .supported_input_configs()
                .ok()
                .map(|it| {
                    it.into_iter().any(|r| {
                        r.min_sample_rate().0 <= SAMPLE_RATE && r.max_sample_rate().0 >= SAMPLE_RATE
                    })
                })
                .unwrap_or(false)
        } else {
            device
                .supported_output_configs()
                .ok()
                .map(|it| {
                    it.into_iter().any(|r| {
                        r.min_sample_rate().0 <= SAMPLE_RATE && r.max_sample_rate().0 >= SAMPLE_RATE
                    })
                })
                .unwrap_or(false)
        };
        if supports_48k {
            cfg.sample_rate = SampleRate(SAMPLE_RATE);
        }
    }

    cfg.buffer_size = BufferSize::Default;
    Ok((cfg, sample_format))
}

fn open_streams(
    cfg: &AppConfig,
    dsp_tx: &Sender<DspMsg>,
    telemetry: &Arc<Telemetry>,
    dsp_thread: &Arc<OnceLock<thread::Thread>>,
) -> Result<ActiveStreams, String> {
    let host = wasapi_host();
    let in_dev = resolve_input(&host, cfg.input_device.as_deref())?;
    let out_dev = resolve_output(&host, cfg.output_device.as_deref(), true)?;

    let in_name = in_dev.name().unwrap_or_else(|_| "Entrada".to_string());
    let out_name = out_dev.name().unwrap_or_else(|_| "Salida".to_string());

    let (in_cfg, in_fmt) = pick_stream_format_and_config(true, &in_dev)?;
    let (out_cfg, out_fmt) = pick_stream_format_and_config(false, &out_dev)?;

    let (in_prod, in_cons) = HeapRb::<f32>::new(RING_CAPACITY).split();
    let (out_prod, out_cons) = HeapRb::<f32>::new(RING_CAPACITY).split();

    let error_flag = Arc::new(AtomicBool::new(false));

    let in_stream = build_input_stream(
        &in_dev,
        &in_cfg,
        in_fmt,
        in_prod,
        Arc::clone(&error_flag),
        Arc::clone(dsp_thread),
    )?;
    let out_stream = build_output_stream(
        &out_dev,
        &out_cfg,
        out_fmt,
        out_cons,
        Arc::clone(&error_flag),
        Arc::clone(telemetry),
    )?;

    let mut mon_prod_opt = None;
    let mut mon_stream_opt = None;
    if cfg.monitor_enabled {
        if let Ok(mon_dev) = resolve_output(&host, cfg.monitor_device.as_deref(), false) {
            let mon_name = mon_dev.name().unwrap_or_default();
            if mon_name != out_name {
                if let Ok((mon_cfg, mon_fmt)) = pick_stream_format_and_config(false, &mon_dev) {
                    let (mp, mc) = HeapRb::<f32>::new(RING_CAPACITY).split();
                    if let Ok(ms) = build_output_stream(
                        &mon_dev,
                        &mon_cfg,
                        mon_fmt,
                        mc,
                        Arc::clone(&error_flag),
                        Arc::clone(telemetry),
                    ) {
                        mon_prod_opt = Some(mp);
                        mon_stream_opt = Some(ms);
                    }
                }
            }
        }
    }

    let _ = dsp_tx.send(DspMsg::AttachRings {
        in_cons,
        out_prod,
        mon_prod: mon_prod_opt,
    });
    if let Some(t) = dsp_thread.get() {
        t.unpark();
    }

    // Start playback sinks before capture so the very first processed frame drains with zero startup backlog.
    out_stream
        .play()
        .map_err(|e| format!("No se pudo iniciar salida: {e}"))?;
    if let Some(ref ms) = mon_stream_opt {
        let _ = ms.play();
    }
    in_stream
        .play()
        .map_err(|e| format!("No se pudo iniciar captura: {e}"))?;

    telemetry.set_status(1, format!("{in_name}  ->  {out_name}"));

    Ok(ActiveStreams {
        _in_stream: in_stream,
        _out_stream: out_stream,
        _mon_stream: mon_stream_opt,
        error_flag,
    })
}

fn push_mono_resampled(
    mono_samples: &[f32],
    src_sr: u32,
    prod: &mut HeapProd<f32>,
    phase: &mut f64,
    prev_sample: &mut f32,
) {
    if src_sr == SAMPLE_RATE {
        for &s in mono_samples {
            let _ = prod.try_push(s);
        }
        return;
    }

    let step = src_sr as f64 / SAMPLE_RATE as f64;
    let len = mono_samples.len();
    while *phase < len as f64 {
        let idx = phase.floor() as isize;
        let frac = (*phase - idx as f64) as f32;
        let s0 = if idx < 0 {
            *prev_sample
        } else {
            mono_samples[idx as usize]
        };
        let s1 = if idx + 1 < len as isize {
            mono_samples[(idx + 1) as usize]
        } else {
            s0
        };
        let _ = prod.try_push(s0 + frac * (s1 - s0));
        *phase += step;
    }
    *phase -= len as f64;
    if let Some(&last) = mono_samples.last() {
        *prev_sample = last;
    }
}

fn build_input_stream(
    dev: &Device,
    cfg: &StreamConfig,
    fmt: SampleFormat,
    mut prod: HeapProd<f32>,
    err_flag: Arc<AtomicBool>,
    dsp_thread: Arc<OnceLock<thread::Thread>>,
) -> Result<Stream, String> {
    let ch = cfg.channels as usize;
    let sr = cfg.sample_rate.0;
    let mut phase = 0.0f64;
    let mut prev_sample = 0.0f32;
    let mut mono_buf = Vec::<f32>::with_capacity(2048);
    let err_cb = move |_err| err_flag.store(true, Ordering::Relaxed);

    match fmt {
        SampleFormat::F32 => dev.build_input_stream(
            cfg,
            move |data: &[f32], _| {
                mono_buf.clear();
                for frame in data.chunks_exact(ch) {
                    let sum: f32 = frame.iter().copied().sum();
                    mono_buf.push(sum / ch as f32);
                }
                push_mono_resampled(&mono_buf, sr, &mut prod, &mut phase, &mut prev_sample);
                if prod.occupied_len() >= FRAME_SIZE {
                    if let Some(t) = dsp_thread.get() {
                        t.unpark();
                    }
                }
            },
            err_cb,
            None,
        ),
        SampleFormat::I16 => dev.build_input_stream(
            cfg,
            move |data: &[i16], _| {
                mono_buf.clear();
                for frame in data.chunks_exact(ch) {
                    let sum: f32 = frame.iter().map(|&s| s as f32 / 32768.0).sum();
                    mono_buf.push(sum / ch as f32);
                }
                push_mono_resampled(&mono_buf, sr, &mut prod, &mut phase, &mut prev_sample);
                if prod.occupied_len() >= FRAME_SIZE {
                    if let Some(t) = dsp_thread.get() {
                        t.unpark();
                    }
                }
            },
            err_cb,
            None,
        ),
        SampleFormat::U16 => dev.build_input_stream(
            cfg,
            move |data: &[u16], _| {
                mono_buf.clear();
                for frame in data.chunks_exact(ch) {
                    let sum: f32 = frame.iter().map(|&s| (s as f32 - 32768.0) / 32768.0).sum();
                    mono_buf.push(sum / ch as f32);
                }
                push_mono_resampled(&mono_buf, sr, &mut prod, &mut phase, &mut prev_sample);
                if prod.occupied_len() >= FRAME_SIZE {
                    if let Some(t) = dsp_thread.get() {
                        t.unpark();
                    }
                }
            },
            err_cb,
            None,
        ),
        other => return Err(format!("Formato entrada no soportado: {other:?}")),
    }
    .map_err(|e| format!("build_input_stream: {e}"))
}

fn prepare_output_block(
    cons: &mut HeapCons<f32>,
    frames_needed: usize,
    dst_sr: u32,
    cur_sample: &mut f32,
    next_sample: &mut f32,
    primed: &mut bool,
) -> bool {
    let needed_in = if dst_sr == SAMPLE_RATE {
        frames_needed
    } else {
        ((frames_needed as f64 * SAMPLE_RATE as f64) / dst_sr as f64).ceil() as usize + 2
    };

    let occ = cons.occupied_len();
    if !*primed {
        if occ < needed_in {
            return false;
        }
        if occ > needed_in + FRAME_SIZE / 2 {
            cons.skip(occ - needed_in);
        }
        if dst_sr != SAMPLE_RATE {
            *cur_sample = cons.try_pop().unwrap_or(0.0);
            *next_sample = cons.try_pop().unwrap_or(*cur_sample);
        }
        *primed = true;
        return true;
    }

    if occ > needed_in + FRAME_SIZE {
        cons.skip(occ - (needed_in + FRAME_SIZE / 4));
    }
    true
}

fn pop_mono_resampled(
    cons: &mut HeapCons<f32>,
    dst_sr: u32,
    phase: &mut f64,
    cur_sample: &mut f32,
    next_sample: &mut f32,
    telemetry: &Telemetry,
) -> f32 {
    if dst_sr == SAMPLE_RATE {
        match cons.try_pop() {
            Some(s) => {
                *cur_sample = s;
                s
            }
            None => {
                telemetry.xruns.fetch_add(1, Ordering::Relaxed);
                0.0
            }
        }
    } else {
        let step = SAMPLE_RATE as f64 / dst_sr as f64;
        while *phase >= 1.0 {
            *cur_sample = *next_sample;
            *next_sample = cons.try_pop().unwrap_or(*cur_sample);
            *phase -= 1.0;
        }
        let frac = *phase as f32;
        let out = *cur_sample + frac * (*next_sample - *cur_sample);
        *phase += step;
        out
    }
}

fn build_output_stream(
    dev: &Device,
    cfg: &StreamConfig,
    fmt: SampleFormat,
    mut cons: HeapCons<f32>,
    err_flag: Arc<AtomicBool>,
    telemetry: Arc<Telemetry>,
) -> Result<Stream, String> {
    let ch = cfg.channels as usize;
    let sr = cfg.sample_rate.0;
    let mut phase = 0.0f64;
    let mut cur_sample = 0.0f32;
    let mut next_sample = 0.0f32;
    let mut primed = false;
    let err_cb = move |_err| err_flag.store(true, Ordering::Relaxed);

    match fmt {
        SampleFormat::F32 => dev.build_output_stream(
            cfg,
            move |data: &mut [f32], _| {
                let frames_needed = data.len() / ch;
                if !prepare_output_block(
                    &mut cons,
                    frames_needed,
                    sr,
                    &mut cur_sample,
                    &mut next_sample,
                    &mut primed,
                ) {
                    data.fill(0.0);
                    return;
                }
                for frame in data.chunks_exact_mut(ch) {
                    let s = pop_mono_resampled(
                        &mut cons,
                        sr,
                        &mut phase,
                        &mut cur_sample,
                        &mut next_sample,
                        &telemetry,
                    );
                    frame.fill(s);
                }
            },
            err_cb,
            None,
        ),
        SampleFormat::I16 => dev.build_output_stream(
            cfg,
            move |data: &mut [i16], _| {
                let frames_needed = data.len() / ch;
                if !prepare_output_block(
                    &mut cons,
                    frames_needed,
                    sr,
                    &mut cur_sample,
                    &mut next_sample,
                    &mut primed,
                ) {
                    data.fill(0);
                    return;
                }
                for frame in data.chunks_exact_mut(ch) {
                    let s = pop_mono_resampled(
                        &mut cons,
                        sr,
                        &mut phase,
                        &mut cur_sample,
                        &mut next_sample,
                        &telemetry,
                    );
                    let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                    frame.fill(q);
                }
            },
            err_cb,
            None,
        ),
        SampleFormat::U16 => dev.build_output_stream(
            cfg,
            move |data: &mut [u16], _| {
                let frames_needed = data.len() / ch;
                if !prepare_output_block(
                    &mut cons,
                    frames_needed,
                    sr,
                    &mut cur_sample,
                    &mut next_sample,
                    &mut primed,
                ) {
                    data.fill(32768);
                    return;
                }
                for frame in data.chunks_exact_mut(ch) {
                    let s = pop_mono_resampled(
                        &mut cons,
                        sr,
                        &mut phase,
                        &mut cur_sample,
                        &mut next_sample,
                        &telemetry,
                    );
                    let q = ((s.clamp(-1.0, 1.0) * 32767.0) + 32768.0).round() as u16;
                    frame.fill(q);
                }
            },
            err_cb,
            None,
        ),
        other => return Err(format!("Formato salida no soportado: {other:?}")),
    }
    .map_err(|e| format!("build_output_stream: {e}"))
}
