//! Windows WASAPI audio capture/playback (`IAudioClient3` low-latency with `cpal` fallback),
//! lock-free SPSC rings, sinc resampling, A/B test tap, monitor, and auto-reconnect/default-mic tracking.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{BufferSize, Device, Host, SampleFormat, SampleRate, Stream, StreamConfig};
use crossbeam_channel::{unbounded, Receiver, Sender};
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};

use crate::ab_test::AbRecorder;
use crate::config::AppConfig;
use crate::dsp::{FrameTelemetry, VoiceCleanDsp, FRAME_SIZE, SAMPLE_RATE};
use crate::logger;
use crate::resampler::SincResampler;
use crate::wasapi_ll::LlStream;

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
    pub vbcable_latency_samples: Option<u32>,
}

#[cfg(target_os = "windows")]
pub fn read_vbcable_latency_samples() -> Option<u32> {
    use winreg::enums::HKEY_LOCAL_MACHINE;
    use winreg::RegKey;
    let hklm = RegKey::predef(HKEY_LOCAL_MACHINE);
    let key = hklm
        .open_subkey("SYSTEM\\CurrentControlSet\\Services\\VB-Cable")
        .ok()?;
    key.get_value::<u32, _>("VBAudioCableWDM_Latency").ok()
}

#[cfg(not(target_os = "windows"))]
pub fn read_vbcable_latency_samples() -> Option<u32> {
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

pub fn is_vbcable_primary_input(name: &str) -> bool {
    let low = name.to_lowercase();
    low.contains("cable input") && !low.contains("16ch")
}

pub fn is_vbcable_output_name(name: &str) -> bool {
    let low = name.to_lowercase();
    low.contains("cable input") || low.contains("cable in") || low.contains("vb-audio")
}

pub fn is_vbcable_mic_name(name: &str) -> bool {
    let low = name.to_lowercase();
    low.contains("cable output") || low.contains("vb-audio")
}

pub fn list_wasapi_devices() -> DeviceList {
    let host = wasapi_host();
    let def_in = host.default_input_device().and_then(|d| d.name().ok());
    let def_out = host.default_output_device().and_then(|d| d.name().ok());

    let mut inputs = Vec::new();
    if let Ok(devs) = host.input_devices() {
        for dev in devs {
            if let Ok(name) = dev.name() {
                let is_default = def_in.as_deref() == Some(name.as_str());
                inputs.push(AudioDeviceInfo {
                    is_vbcable: is_vbcable_mic_name(&name),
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
                let is_vb = is_vbcable_output_name(&name);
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
        vbcable_latency_samples,
    }
}

/// Shared prime + drift-trimmer helper used by both `IAudioClient3` and `cpal` playback paths.
/// Keeps enough buffered audio to survive 10 ms (480-sample) DeepFilterNet 3 burst production
/// even when `IAudioClient3` renders 2–3 ms (`96–144` frame) callbacks.
pub fn prepare_output_block_ring(
    cons: &mut HeapCons<f32>,
    frames_needed: usize,
    resampler: &SincResampler,
    primed: &mut bool,
) -> bool {
    let needed_in = resampler.required_input_frames(frames_needed);
    let prime_min = needed_in.max(FRAME_SIZE);
    let trim_cap = FRAME_SIZE + needed_in.max(240);

    let occ = cons.occupied_len();
    if !*primed {
        if occ < prime_min {
            return false;
        }
        if occ > prime_min + FRAME_SIZE / 2 {
            cons.skip(occ - prime_min);
        }
        *primed = true;
        return true;
    }

    if occ > trim_cap {
        let target = prime_min + (needed_in / 4).min(120);
        if occ > target {
            cons.skip(occ - target);
        }
    }
    true
}

pub struct Telemetry {
    in_rms_db_x10: AtomicI32,
    out_rms_db_x10: AtomicI32,
    lsnr_db_x10: AtomicI32,
    atten_db_x10: AtomicI32,
    avg_proc_us: AtomicU32,
    in_period_us: AtomicU32,
    out_period_us: AtomicU32,
    in_buf_us: AtomicU32,
    out_buf_us: AtomicU32,
    in_ring_samples: Arc<AtomicU32>,
    out_ring_samples: Arc<AtomicU32>,
    ring_ema_samples: AtomicU32,
    using_iac3: AtomicBool,
    default_output_is_vbcable: AtomicBool,
    xruns: Arc<AtomicU64>,
    status_code: AtomicU8, // 0 = reconnecting, 1 = active, 2 = error
    status_detail: Mutex<String>,
    active_output_name: Mutex<String>,
}

impl Telemetry {
    fn new(initial_def_out_vb: bool) -> Self {
        Self {
            in_rms_db_x10: AtomicI32::new(-900),
            out_rms_db_x10: AtomicI32::new(-900),
            lsnr_db_x10: AtomicI32::new(0),
            atten_db_x10: AtomicI32::new(0),
            avg_proc_us: AtomicU32::new(0),
            in_period_us: AtomicU32::new(10_000),
            out_period_us: AtomicU32::new(10_000),
            in_buf_us: AtomicU32::new(20_000),
            out_buf_us: AtomicU32::new(20_000),
            in_ring_samples: Arc::new(AtomicU32::new(0)),
            out_ring_samples: Arc::new(AtomicU32::new(0)),
            ring_ema_samples: AtomicU32::new(FRAME_SIZE as u32),
            using_iac3: AtomicBool::new(false),
            default_output_is_vbcable: AtomicBool::new(initial_def_out_vb),
            xruns: Arc::new(AtomicU64::new(0)),
            status_code: AtomicU8::new(0),
            status_detail: Mutex::new(String::new()),
            active_output_name: Mutex::new(String::new()),
        }
    }

    fn set_status(&self, code: u8, detail: impl Into<String>) {
        self.status_code.store(code, Ordering::Relaxed);
        if let Ok(mut guard) = self.status_detail.lock() {
            *guard = detail.into();
        }
    }

    fn set_active_stream_metrics(
        &self,
        out_name: &str,
        in_period_ms: f32,
        out_period_ms: f32,
        in_buf_ms: f32,
        out_buf_ms: f32,
        using_iac3: bool,
    ) {
        if let Ok(mut g) = self.active_output_name.lock() {
            *g = out_name.to_string();
        }
        self.in_period_us
            .store((in_period_ms * 1000.0).round() as u32, Ordering::Relaxed);
        self.out_period_us
            .store((out_period_ms * 1000.0).round() as u32, Ordering::Relaxed);
        self.in_buf_us
            .store((in_buf_ms * 1000.0).round() as u32, Ordering::Relaxed);
        self.out_buf_us
            .store((out_buf_ms * 1000.0).round() as u32, Ordering::Relaxed);
        self.using_iac3.store(using_iac3, Ordering::Relaxed);
    }

    fn record_frame(&self, t: &FrameTelemetry, proc_us: u32) {
        self.in_rms_db_x10
            .store((t.in_rms_db * 10.0) as i32, Ordering::Relaxed);
        self.out_rms_db_x10
            .store((t.out_rms_db * 10.0) as i32, Ordering::Relaxed);
        self.lsnr_db_x10
            .store((t.lsnr_db * 10.0) as i32, Ordering::Relaxed);

        let cur_att = (t.atten_db * 10.0) as i32;
        if cur_att <= 0 {
            self.atten_db_x10.store(0, Ordering::Relaxed);
        } else {
            let prev_att = self.atten_db_x10.load(Ordering::Relaxed);
            let ema_att = (prev_att * 7 + cur_att) / 8;
            self.atten_db_x10.store(ema_att, Ordering::Relaxed);
        }

        let prev = self.avg_proc_us.load(Ordering::Relaxed);
        let ema = if prev == 0 {
            proc_us
        } else {
            (prev * 19 + proc_us) / 20
        };
        self.avg_proc_us.store(ema, Ordering::Relaxed);

        let ring_sum = self.in_ring_samples.load(Ordering::Relaxed)
            + self.out_ring_samples.load(Ordering::Relaxed);
        let prev_ring = self.ring_ema_samples.load(Ordering::Relaxed);
        let ring_ema = (prev_ring * 15 + ring_sum) / 16;
        self.ring_ema_samples.store(ring_ema, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> TelemetrySnapshot {
        let status_detail = self
            .status_detail
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let active_output_name = self
            .active_output_name
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        TelemetrySnapshot {
            in_rms_db: self.in_rms_db_x10.load(Ordering::Relaxed) as f32 / 10.0,
            out_rms_db: self.out_rms_db_x10.load(Ordering::Relaxed) as f32 / 10.0,
            lsnr_db: self.lsnr_db_x10.load(Ordering::Relaxed) as f32 / 10.0,
            atten_db: self.atten_db_x10.load(Ordering::Relaxed) as f32 / 10.0,
            avg_proc_ms: self.avg_proc_us.load(Ordering::Relaxed) as f32 / 1000.0,
            in_period_ms: self.in_period_us.load(Ordering::Relaxed) as f32 / 1000.0,
            out_period_ms: self.out_period_us.load(Ordering::Relaxed) as f32 / 1000.0,
            in_buf_ms: self.in_buf_us.load(Ordering::Relaxed) as f32 / 1000.0,
            out_buf_ms: self.out_buf_us.load(Ordering::Relaxed) as f32 / 1000.0,
            ring_ms: self.ring_ema_samples.load(Ordering::Relaxed) as f32
                / (SAMPLE_RATE as f32 / 1000.0),
            using_iac3: self.using_iac3.load(Ordering::Relaxed),
            default_output_is_vbcable: self.default_output_is_vbcable.load(Ordering::Relaxed),
            xruns: self.xruns.load(Ordering::Relaxed),
            status_code: self.status_code.load(Ordering::Relaxed),
            status_detail,
            active_output_name,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TelemetrySnapshot {
    pub in_rms_db: f32,
    pub out_rms_db: f32,
    pub lsnr_db: f32,
    pub atten_db: f32,
    pub avg_proc_ms: f32,
    pub in_period_ms: f32,
    pub out_period_ms: f32,
    pub in_buf_ms: f32,
    pub out_buf_ms: f32,
    pub ring_ms: f32,
    pub using_iac3: bool,
    pub default_output_is_vbcable: bool,
    pub xruns: u64,
    pub status_code: u8,
    pub status_detail: String,
    pub active_output_name: String,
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
    pub ab: Arc<AbRecorder>,
    shutdown: Arc<AtomicBool>,
    dsp_thread: Arc<OnceLock<thread::Thread>>,
    handles: Vec<JoinHandle<()>>,
}

impl AudioController {
    pub fn start(initial_cfg: AppConfig) -> Result<Self, String> {
        let dsp = VoiceCleanDsp::new(&initial_cfg)?;
        let initial_def_out_vb = wasapi_host()
            .default_output_device()
            .and_then(|d| d.name().ok())
            .map(|n| is_vbcable_output_name(&n))
            .unwrap_or(false);
        let telemetry = Arc::new(Telemetry::new(initial_def_out_vb));
        let ab = Arc::new(AbRecorder::new());
        let shutdown = Arc::new(AtomicBool::new(false));
        let dsp_thread = Arc::new(OnceLock::new());

        let (dsp_tx, dsp_rx) = unbounded::<DspMsg>();
        let (sup_tx, sup_rx) = unbounded::<SupMsg>();

        let dsp_handle = {
            let tel = Arc::clone(&telemetry);
            let ab_c = Arc::clone(&ab);
            let shut = Arc::clone(&shutdown);
            let dt = Arc::clone(&dsp_thread);
            thread::Builder::new()
                .name("audio-dsp".to_string())
                .spawn(move || run_dsp_worker(dsp, dsp_rx, tel, ab_c, shut, dt))
                .map_err(|e| format!("Failed to spawn DSP thread: {e}"))?
        };

        let sup_handle = {
            let tel = Arc::clone(&telemetry);
            let shut = Arc::clone(&shutdown);
            let dt = Arc::clone(&dsp_thread);
            let dsp_tx_clone = dsp_tx.clone();
            thread::Builder::new()
                .name("audio-supervisor".to_string())
                .spawn(move || run_supervisor(initial_cfg, sup_rx, dsp_tx_clone, tel, shut, dt))
                .map_err(|e| format!("Failed to spawn supervisor thread: {e}"))?
        };

        Ok(Self {
            dsp_tx,
            sup_tx,
            telemetry,
            ab,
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
        self.ab.stop_playback();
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
        self.ab.stop_playback();
        if self.shutdown.swap(true, Ordering::SeqCst) {
            return;
        }
        logger::info("Stopping audio controller");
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
    ab: Arc<AbRecorder>,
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
    let mut frame_pre_mute = [0.0f32; FRAME_SIZE];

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

        // Clock-drift guard on input ring (keep <= 30 ms buffered).
        let occ = ic.occupied_len();
        if occ > DRIFT_TRIM_THRESHOLD {
            let drop_n = occ - FRAME_SIZE;
            ic.skip(drop_n);
            telemetry.xruns.fetch_add(1, Ordering::Relaxed);
        }

        for slot in frame_in.iter_mut() {
            *slot = ic.try_pop().unwrap_or(0.0);
        }
        telemetry
            .in_ring_samples
            .store(ic.occupied_len() as u32, Ordering::Relaxed);

        let recording_ab = ab.is_recording();
        let t0 = Instant::now();
        let tel = if recording_ab {
            dsp.process_frame_ex(&frame_in, &mut frame_out, Some(&mut frame_pre_mute))
        } else {
            dsp.process_frame_ex(&frame_in, &mut frame_out, None)
        };
        let proc_us = t0.elapsed().as_micros() as u32;
        telemetry.record_frame(&tel, proc_us);

        if recording_ab {
            ab.push_frame_from_dsp(&frame_in, &frame_pre_mute);
        }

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

enum ManagedStream {
    Cpal(Stream),
    WasapiLl(LlStream),
}

impl ManagedStream {
    fn start(&mut self) -> Result<(), String> {
        match self {
            Self::Cpal(s) => s.play().map_err(|e| format!("cpal play: {e}")),
            Self::WasapiLl(s) => s.start(),
        }
    }
}

struct ActiveStreams {
    _in_stream: ManagedStream,
    _out_stream: ManagedStream,
    _mon_stream: Option<ManagedStream>,
    active_input_name: String,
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
    let mut last_default_poll = Instant::now();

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
                logger::warn("WASAPI stream invalidated or disconnected; restarting streams");
                telemetry.set_status(0, "reconnecting");
                need_restart = true;
            }
        }

        // Poll Windows default input & output devices every 1.0 s.
        if last_default_poll.elapsed() >= Duration::from_secs(1) {
            last_default_poll = Instant::now();
            let host = wasapi_host();
            let def_out_vb = host
                .default_output_device()
                .and_then(|d| d.name().ok())
                .map(|n| is_vbcable_output_name(&n))
                .unwrap_or(false);
            telemetry
                .default_output_is_vbcable
                .store(def_out_vb, Ordering::Relaxed);

            if cfg.input_device.is_none() {
                if let Some(ref st) = active {
                    if let Some(def_in) = host.default_input_device().and_then(|d| d.name().ok()) {
                        if !is_vbcable_mic_name(&def_in) && def_in != st.active_input_name {
                            logger::info(&format!(
                                "Windows default microphone changed: '{}' -> '{}'; switching",
                                st.active_input_name, def_in
                            ));
                            telemetry.set_status(0, "reconnecting");
                            need_restart = true;
                        }
                    }
                }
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
                    logger::warn(&format!("open_streams failed (retrying in 1.5s): {err}"));
                    telemetry.set_status(2, err);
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
            .map(|n| is_vbcable_mic_name(&n))
            .unwrap_or(false);
        if !is_loop {
            return Ok(def);
        }
    }

    // Avoid loopback onto CABLE Output when Windows default input was switched.
    if let Ok(devs) = host.input_devices() {
        for dev in devs {
            if let Ok(name) = dev.name() {
                if !is_vbcable_mic_name(&name) {
                    return Ok(dev);
                }
            }
        }
    }

    host.default_input_device()
        .ok_or_else(|| "No input microphone found".to_string())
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
        // Prefer 2-channel CABLE Input over 16-channel CABLE In 16ch.
        if let Ok(devs) = host.output_devices() {
            let mut fallback_vb: Option<Device> = None;
            for dev in devs {
                if let Ok(name) = dev.name() {
                    if is_vbcable_primary_input(&name) {
                        return Ok(dev);
                    }
                    if fallback_vb.is_none() && is_vbcable_output_name(&name) {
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
        if prefer_vbcable
            || !def
                .name()
                .ok()
                .map(|n| is_vbcable_output_name(&n))
                .unwrap_or(false)
        {
            return Ok(def);
        }
    }

    if !prefer_vbcable {
        if let Ok(devs) = host.output_devices() {
            for dev in devs {
                if let Ok(name) = dev.name() {
                    if !is_vbcable_output_name(&name) {
                        return Ok(dev);
                    }
                }
            }
        }
    }

    host.default_output_device()
        .ok_or_else(|| "No output device found".to_string())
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

fn open_input_managed(
    dev: &Device,
    name: &str,
    try_iac3: bool,
    error_flag: Arc<AtomicBool>,
    dsp_thread: Arc<OnceLock<thread::Thread>>,
    in_ring_samples: Arc<AtomicU32>,
) -> Result<(ManagedStream, HeapCons<f32>, f32, f32, bool), String> {
    if try_iac3 {
        let (prod, cons) = HeapRb::<f32>::new(RING_CAPACITY).split();
        match LlStream::open_input(
            name.to_string(),
            prod,
            Arc::clone(&error_flag),
            Arc::clone(&dsp_thread),
            Arc::clone(&in_ring_samples),
        ) {
            Ok(ll) => {
                let p_ms = ll.info.period_ms();
                let b_ms = ll.info.buffer_ms();
                logger::info(&format!(
                    "Capture opened via IAudioClient3: '{name}' ({} Hz, period={} frames / {:.2} ms, default={}, buf={} frames / {:.2} ms)",
                    ll.info.sample_rate,
                    ll.info.period_frames,
                    p_ms,
                    ll.info.default_period_frames,
                    ll.info.buffer_frames,
                    b_ms
                ));
                return Ok((ManagedStream::WasapiLl(ll), cons, p_ms, b_ms, true));
            }
            Err(e) => {
                logger::warn(&format!(
                    "IAudioClient3 capture fallback to cpal for '{name}': {e}"
                ));
            }
        }
    }

    let (in_cfg, in_fmt) = pick_stream_format_and_config(true, dev)?;
    let (prod, cons) = HeapRb::<f32>::new(RING_CAPACITY).split();
    let st = build_cpal_input_stream(
        dev,
        &in_cfg,
        in_fmt,
        prod,
        error_flag,
        dsp_thread,
        in_ring_samples,
    )?;
    logger::info(&format!(
        "Capture opened via cpal WASAPI: '{name}' ({} Hz, {} ch)",
        in_cfg.sample_rate.0, in_cfg.channels
    ));
    Ok((ManagedStream::Cpal(st), cons, 10.0, 20.0, false))
}

fn open_output_managed(
    dev: &Device,
    name: &str,
    try_iac3: bool,
    error_flag: Arc<AtomicBool>,
    xruns: Arc<AtomicU64>,
    out_ring_samples: Option<Arc<AtomicU32>>,
    role: &str,
) -> Result<(ManagedStream, HeapProd<f32>, f32, f32, bool), String> {
    if try_iac3 {
        let (prod, cons) = HeapRb::<f32>::new(RING_CAPACITY).split();
        match LlStream::open_output(
            name.to_string(),
            cons,
            Arc::clone(&error_flag),
            Arc::clone(&xruns),
            out_ring_samples.clone(),
        ) {
            Ok(ll) => {
                let p_ms = ll.info.period_ms();
                let b_ms = ll.info.buffer_ms();
                logger::info(&format!(
                    "{role} opened via IAudioClient3: '{name}' ({} Hz, period={} frames / {:.2} ms, default={}, buf={} frames / {:.2} ms)",
                    ll.info.sample_rate,
                    ll.info.period_frames,
                    p_ms,
                    ll.info.default_period_frames,
                    ll.info.buffer_frames,
                    b_ms
                ));
                return Ok((ManagedStream::WasapiLl(ll), prod, p_ms, b_ms, true));
            }
            Err(e) => {
                logger::warn(&format!(
                    "IAudioClient3 {role} fallback to cpal for '{name}': {e}"
                ));
            }
        }
    }

    let (out_cfg, out_fmt) = pick_stream_format_and_config(false, dev)?;
    let (prod, cons) = HeapRb::<f32>::new(RING_CAPACITY).split();
    let st = build_cpal_output_stream(
        dev,
        &out_cfg,
        out_fmt,
        cons,
        error_flag,
        xruns,
        out_ring_samples,
    )?;
    logger::info(&format!(
        "{role} opened via cpal WASAPI: '{name}' ({} Hz, {} ch)",
        out_cfg.sample_rate.0, out_cfg.channels
    ));
    Ok((ManagedStream::Cpal(st), prod, 10.0, 20.0, false))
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

    let in_name = in_dev.name().unwrap_or_else(|_| "Input".to_string());
    let out_name = out_dev.name().unwrap_or_else(|_| "Output".to_string());

    let error_flag = Arc::new(AtomicBool::new(false));
    let try_iac3 = cfg.low_latency_wasapi;

    let (mut in_stream, in_cons, in_p_ms, in_b_ms, in_ll) = open_input_managed(
        &in_dev,
        &in_name,
        try_iac3,
        Arc::clone(&error_flag),
        Arc::clone(dsp_thread),
        Arc::clone(&telemetry.in_ring_samples),
    )?;

    let (mut out_stream, out_prod, out_p_ms, out_b_ms, out_ll) = open_output_managed(
        &out_dev,
        &out_name,
        try_iac3,
        Arc::clone(&error_flag),
        Arc::clone(&telemetry.xruns),
        Some(Arc::clone(&telemetry.out_ring_samples)),
        "Render",
    )?;

    let mut mon_prod_opt = None;
    let mut mon_stream_opt = None;
    if cfg.monitor_enabled {
        if let Ok(mon_dev) = resolve_output(&host, cfg.monitor_device.as_deref(), false) {
            let mon_name = mon_dev.name().unwrap_or_default();
            if mon_name != out_name {
                if let Ok((ms, mp, _, _, _)) = open_output_managed(
                    &mon_dev,
                    &mon_name,
                    try_iac3,
                    Arc::clone(&error_flag),
                    Arc::clone(&telemetry.xruns),
                    None,
                    "Monitor",
                ) {
                    mon_prod_opt = Some(mp);
                    mon_stream_opt = Some(ms);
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

    // Start playback sinks before capture so the very first processed frame drains with minimal backlog.
    out_stream
        .start()
        .map_err(|e| format!("Failed to start output: {e}"))?;
    if let Some(ref mut ms) = mon_stream_opt {
        let _ = ms.start();
    }
    in_stream
        .start()
        .map_err(|e| format!("Failed to start input: {e}"))?;

    telemetry.set_active_stream_metrics(
        &out_name,
        in_p_ms,
        out_p_ms,
        in_b_ms,
        out_b_ms,
        in_ll || out_ll,
    );
    telemetry.set_status(1, format!("{in_name}  ->  {out_name}"));

    Ok(ActiveStreams {
        _in_stream: in_stream,
        _out_stream: out_stream,
        _mon_stream: mon_stream_opt,
        active_input_name: in_name,
        error_flag,
    })
}

fn build_cpal_input_stream(
    dev: &Device,
    cfg: &StreamConfig,
    fmt: SampleFormat,
    mut prod: HeapProd<f32>,
    err_flag: Arc<AtomicBool>,
    dsp_thread: Arc<OnceLock<thread::Thread>>,
    in_ring_samples: Arc<AtomicU32>,
) -> Result<Stream, String> {
    let ch = cfg.channels as usize;
    let sr = cfg.sample_rate.0;
    let mut resampler = SincResampler::new(sr, SAMPLE_RATE);
    let mut mono_buf = Vec::<f32>::with_capacity(2048);
    let inv_ch = 1.0 / ch.max(1) as f32;
    let err_cb = move |_err| err_flag.store(true, Ordering::Relaxed);

    match fmt {
        SampleFormat::F32 => dev.build_input_stream(
            cfg,
            move |data: &[f32], _| {
                mono_buf.clear();
                for frame in data.chunks_exact(ch) {
                    let sum: f32 = frame.iter().copied().sum();
                    mono_buf.push(sum * inv_ch);
                }
                resampler.push_slice(&mono_buf, |s| {
                    let _ = prod.try_push(s);
                });
                let occ = prod.occupied_len();
                in_ring_samples.store(occ as u32, Ordering::Relaxed);
                if occ >= FRAME_SIZE {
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
                let scale = inv_ch / 32768.0;
                for frame in data.chunks_exact(ch) {
                    let sum: f32 = frame.iter().map(|&s| s as f32).sum();
                    mono_buf.push(sum * scale);
                }
                resampler.push_slice(&mono_buf, |s| {
                    let _ = prod.try_push(s);
                });
                let occ = prod.occupied_len();
                in_ring_samples.store(occ as u32, Ordering::Relaxed);
                if occ >= FRAME_SIZE {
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
                let scale = inv_ch / 32768.0;
                for frame in data.chunks_exact(ch) {
                    let sum: f32 = frame.iter().map(|&s| s as f32 - 32768.0).sum();
                    mono_buf.push(sum * scale);
                }
                resampler.push_slice(&mono_buf, |s| {
                    let _ = prod.try_push(s);
                });
                let occ = prod.occupied_len();
                in_ring_samples.store(occ as u32, Ordering::Relaxed);
                if occ >= FRAME_SIZE {
                    if let Some(t) = dsp_thread.get() {
                        t.unpark();
                    }
                }
            },
            err_cb,
            None,
        ),
        other => return Err(format!("Unsupported input format: {other:?}")),
    }
    .map_err(|e| format!("build_input_stream: {e}"))
}

fn build_cpal_output_stream(
    dev: &Device,
    cfg: &StreamConfig,
    fmt: SampleFormat,
    mut cons: HeapCons<f32>,
    err_flag: Arc<AtomicBool>,
    xruns: Arc<AtomicU64>,
    out_ring_samples: Option<Arc<AtomicU32>>,
) -> Result<Stream, String> {
    let ch = cfg.channels as usize;
    let sr = cfg.sample_rate.0;
    let mut resampler = SincResampler::new(SAMPLE_RATE, sr);
    let mut primed = false;
    let err_cb = move |_err| err_flag.store(true, Ordering::Relaxed);

    match fmt {
        SampleFormat::F32 => dev.build_output_stream(
            cfg,
            move |data: &mut [f32], _| {
                let frames_needed = data.len() / ch;
                if !prepare_output_block_ring(&mut cons, frames_needed, &resampler, &mut primed) {
                    data.fill(0.0);
                    return;
                }
                if let Some(ref tr) = out_ring_samples {
                    tr.store(cons.occupied_len() as u32, Ordering::Relaxed);
                }
                let mut had_underrun = false;
                for frame in data.chunks_exact_mut(ch) {
                    let (s, u) = resampler.pull_one(|| cons.try_pop());
                    if u {
                        had_underrun = true;
                    }
                    frame.fill(s);
                }
                if had_underrun {
                    xruns.fetch_add(1, Ordering::Relaxed);
                }
            },
            err_cb,
            None,
        ),
        SampleFormat::I16 => dev.build_output_stream(
            cfg,
            move |data: &mut [i16], _| {
                let frames_needed = data.len() / ch;
                if !prepare_output_block_ring(&mut cons, frames_needed, &resampler, &mut primed) {
                    data.fill(0);
                    return;
                }
                if let Some(ref tr) = out_ring_samples {
                    tr.store(cons.occupied_len() as u32, Ordering::Relaxed);
                }
                let mut had_underrun = false;
                for frame in data.chunks_exact_mut(ch) {
                    let (s, u) = resampler.pull_one(|| cons.try_pop());
                    if u {
                        had_underrun = true;
                    }
                    let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                    frame.fill(q);
                }
                if had_underrun {
                    xruns.fetch_add(1, Ordering::Relaxed);
                }
            },
            err_cb,
            None,
        ),
        SampleFormat::U16 => dev.build_output_stream(
            cfg,
            move |data: &mut [u16], _| {
                let frames_needed = data.len() / ch;
                if !prepare_output_block_ring(&mut cons, frames_needed, &resampler, &mut primed) {
                    data.fill(32768);
                    return;
                }
                if let Some(ref tr) = out_ring_samples {
                    tr.store(cons.occupied_len() as u32, Ordering::Relaxed);
                }
                let mut had_underrun = false;
                for frame in data.chunks_exact_mut(ch) {
                    let (s, u) = resampler.pull_one(|| cons.try_pop());
                    if u {
                        had_underrun = true;
                    }
                    let q = ((s.clamp(-1.0, 1.0) * 32767.0) + 32768.0).round() as u16;
                    frame.fill(q);
                }
                if had_underrun {
                    xruns.fetch_add(1, Ordering::Relaxed);
                }
            },
            err_cb,
            None,
        ),
        other => return Err(format!("Unsupported output format: {other:?}")),
    }
    .map_err(|e| format!("build_output_stream: {e}"))
}
