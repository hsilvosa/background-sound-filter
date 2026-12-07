//! Low-latency Windows WASAPI shared-mode audio streams via `IAudioClient3`.
//!
//! All COM objects are created, used, and released strictly inside their dedicated audio thread.
//! If a device or driver rejects `IAudioClient3`, callers fall back seamlessly to `cpal`.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};
use std::sync::{Arc, OnceLock};
use std::thread;

use ringbuf::{HeapCons, HeapProd};

#[derive(Debug, Clone, Copy)]
pub struct LlStreamInfo {
    pub sample_rate: u32,
    pub period_frames: u32,
    pub default_period_frames: u32,
    pub buffer_frames: u32,
}

impl LlStreamInfo {
    pub fn period_ms(self) -> f32 {
        if self.sample_rate == 0 {
            0.0
        } else {
            (self.period_frames as f32 * 1000.0) / self.sample_rate as f32
        }
    }

    pub fn buffer_ms(self) -> f32 {
        if self.sample_rate == 0 {
            0.0
        } else {
            (self.buffer_frames as f32 * 1000.0) / self.sample_rate as f32
        }
    }
}

#[cfg(target_os = "windows")]
mod imp {
    use super::*;
    use std::ffi::c_void;
    use std::sync::atomic::Ordering;
    use std::thread::JoinHandle;

    use crossbeam_channel::{bounded, Sender};
    use ringbuf::traits::{Consumer, Observer, Producer};
    use windows::core::{HRESULT, PCWSTR};
    use windows::Win32::Devices::Properties::DEVPKEY_Device_FriendlyName;
    use windows::Win32::Foundation::{CloseHandle, HANDLE, RPC_E_CHANGED_MODE, WAIT_OBJECT_0};
    use windows::Win32::Media::Audio::{
        eCapture, eConsole, eRender, IAudioCaptureClient, IAudioClient3, IAudioRenderClient,
        IMMDevice, IMMDeviceEnumerator, MMDeviceEnumerator, AUDCLNT_BUFFERFLAGS_SILENT,
        AUDCLNT_E_DEVICE_INVALIDATED, AUDCLNT_STREAMFLAGS_EVENTCALLBACK, DEVICE_STATE_ACTIVE,
        WAVEFORMATEX, WAVEFORMATEXTENSIBLE,
    };
    use windows::Win32::Media::KernelStreaming::{
        KSDATAFORMAT_SUBTYPE_PCM, WAVE_FORMAT_EXTENSIBLE,
    };
    use windows::Win32::Media::Multimedia::KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
    use windows::Win32::System::Com::StructuredStorage::PropVariantClear;
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_ALL,
        COINIT_MULTITHREADED, STGM_READ,
    };
    use windows::Win32::System::Threading::{
        CreateEventW, GetCurrentThread, SetEvent, SetThreadPriority, WaitForMultipleObjects,
        THREAD_PRIORITY_TIME_CRITICAL,
    };
    use windows::Win32::System::Variant::VT_LPWSTR;
    use windows::Win32::UI::Shell::PropertiesSystem::PROPERTYKEY;

    use crate::audio::prepare_output_block_ring;
    use crate::dsp::{FRAME_SIZE, SAMPLE_RATE};
    use crate::resampler::SincResampler;

    const WAVE_FORMAT_PCM_TAG: u16 = 1;
    const WAVE_FORMAT_IEEE_FLOAT_TAG: u16 = 3;

    #[derive(Clone, Copy)]
    enum SampleFmt {
        F32,
        I16,
    }

    struct ComGuard(bool);

    impl ComGuard {
        fn init_mta() -> Result<Self, String> {
            let hr: HRESULT = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
            if hr.is_ok() {
                Ok(Self(true))
            } else if hr == RPC_E_CHANGED_MODE {
                Ok(Self(false))
            } else {
                Err(format!("CoInitializeEx failed: {hr:?}"))
            }
        }
    }

    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }

    struct CoMemGuard(*mut WAVEFORMATEX);

    impl Drop for CoMemGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CoTaskMemFree(Some(self.0 as *const c_void)) };
            }
        }
    }

    struct HandleGuard(HANDLE);

    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_invalid() {
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    #[link(name = "avrt")]
    extern "system" {
        fn AvSetMmThreadCharacteristicsW(task_name: *const u16, task_index: *mut u32) -> isize;
        fn AvRevertMmThreadCharacteristics(avrt_handle: isize) -> i32;
    }

    struct MmcssGuard(isize);

    impl MmcssGuard {
        fn enter_pro_audio() -> Self {
            let task: Vec<u16> = "Pro Audio".encode_utf16().chain(Some(0)).collect();
            let mut task_index = 0u32;
            let handle = unsafe { AvSetMmThreadCharacteristicsW(task.as_ptr(), &mut task_index) };
            if handle == 0 {
                unsafe {
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
                }
            }
            Self(handle)
        }
    }

    impl Drop for MmcssGuard {
        fn drop(&mut self) {
            if self.0 != 0 {
                unsafe {
                    let _ = AvRevertMmThreadCharacteristics(self.0);
                }
            }
        }
    }

    fn device_friendly_name(dev: &IMMDevice) -> Option<String> {
        unsafe {
            let store = dev.OpenPropertyStore(STGM_READ).ok()?;
            let key = PROPERTYKEY {
                fmtid: DEVPKEY_Device_FriendlyName.fmtid,
                pid: DEVPKEY_Device_FriendlyName.pid,
            };
            let mut prop = store.GetValue(&key).ok()?;
            let name = {
                let inner = &prop.as_raw().Anonymous.Anonymous;
                if inner.vt == VT_LPWSTR.0 {
                    let pw = inner.Anonymous.pwszVal;
                    if !pw.is_null() {
                        PCWSTR(pw).to_string().ok()
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            let _ = PropVariantClear(&mut prop);
            name
        }
    }

    fn find_mm_device(is_input: bool, target_name: Option<&str>) -> Result<IMMDevice, String> {
        let flow = if is_input { eCapture } else { eRender };
        unsafe {
            let enumerator: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                    .map_err(|e| format!("CoCreateInstance(MMDeviceEnumerator): {e}"))?;

            if let Some(target) = target_name {
                let col = enumerator
                    .EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE)
                    .map_err(|e| format!("EnumAudioEndpoints: {e}"))?;
                let count = col.GetCount().map_err(|e| format!("GetCount: {e}"))?;
                for i in 0..count {
                    if let Ok(dev) = col.Item(i) {
                        if device_friendly_name(&dev).as_deref() == Some(target) {
                            return Ok(dev);
                        }
                    }
                }
                return Err(format!("MMDevice not found: {target}"));
            }

            enumerator
                .GetDefaultAudioEndpoint(flow, eConsole)
                .map_err(|e| format!("GetDefaultAudioEndpoint: {e}"))
        }
    }

    fn parse_wave_format(ptr: *const WAVEFORMATEX) -> Result<(u32, usize, SampleFmt), String> {
        if ptr.is_null() {
            return Err("GetMixFormat returned null".to_string());
        }
        unsafe {
            let wf = std::ptr::read_unaligned(ptr);
            let tag = wf.wFormatTag;
            let channels = wf.nChannels as usize;
            let sample_rate = wf.nSamplesPerSec;
            let bits = wf.wBitsPerSample;

            if channels == 0 || sample_rate == 0 {
                return Err(format!("Invalid mix format: ch={channels}, sr={sample_rate}"));
            }

            let fmt = if tag == WAVE_FORMAT_IEEE_FLOAT_TAG && bits == 32 {
                SampleFmt::F32
            } else if tag == WAVE_FORMAT_PCM_TAG && bits == 16 {
                SampleFmt::I16
            } else if tag == WAVE_FORMAT_EXTENSIBLE as u16 {
                let ext = std::ptr::read_unaligned(ptr as *const WAVEFORMATEXTENSIBLE);
                let sub = ext.SubFormat;
                if sub == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT && bits == 32 {
                    SampleFmt::F32
                } else if sub == KSDATAFORMAT_SUBTYPE_PCM && bits == 16 {
                    SampleFmt::I16
                } else {
                    return Err(format!(
                        "Unsupported WAVEFORMATEXTENSIBLE subformat/bits: bits={bits}"
                    ));
                }
            } else {
                return Err(format!(
                    "Unsupported WAVEFORMATEX tag={tag}, bits={bits}"
                ));
            };

            Ok((sample_rate, channels, fmt))
        }
    }

    pub fn probe_device_period(
        is_input: bool,
        device_name: Option<&str>,
    ) -> Result<(u32, u32, u32), String> {
        let _com = ComGuard::init_mta()?;
        let dev = find_mm_device(is_input, device_name)?;
        unsafe {
            let client: IAudioClient3 = dev
                .Activate(CLSCTX_ALL, None)
                .map_err(|e| format!("Activate(IAudioClient3): {e}"))?;
            let mix_ptr = client
                .GetMixFormat()
                .map_err(|e| format!("GetMixFormat: {e}"))?;
            let _mix_guard = CoMemGuard(mix_ptr);
            let (sr, _ch, _fmt) = parse_wave_format(mix_ptr)?;

            let mut default_p = 0u32;
            let mut fundamental_p = 0u32;
            let mut min_p = 0u32;
            let mut max_p = 0u32;
            client
                .GetSharedModeEnginePeriod(
                    mix_ptr,
                    &mut default_p,
                    &mut fundamental_p,
                    &mut min_p,
                    &mut max_p,
                )
                .map_err(|e| format!("GetSharedModeEnginePeriod: {e}"))?;
            Ok((sr, min_p, default_p))
        }
    }

    /// Raw Win32 event handle wrapped for cross-thread signaling (`SetEvent`).
    struct SendEvent(isize);
    unsafe impl Send for SendEvent {}
    impl SendEvent {
        fn new_from(h: HANDLE) -> Self {
            Self(h.0)
        }
        fn signal(&self) {
            if self.0 != 0 && self.0 != -1 {
                unsafe {
                    let _ = SetEvent(HANDLE(self.0));
                }
            }
        }
    }

    pub struct LlStream {
        pub info: LlStreamInfo,
        stop_ev: SendEvent,
        start_ev: SendEvent,
        start_res_rx: Option<crossbeam_channel::Receiver<Result<(), String>>>,
        started: bool,
        join: Option<JoinHandle<()>>,
    }

    impl LlStream {
        pub fn open_input(
            device_name: String,
            prod: HeapProd<f32>,
            error_flag: Arc<AtomicBool>,
            dsp_thread: Arc<OnceLock<thread::Thread>>,
            in_ring_samples: Arc<AtomicU32>,
        ) -> Result<Self, String> {
            let stop_h = unsafe { CreateEventW(None, true, false, PCWSTR::null()) }
                .map_err(|e| format!("CreateEventW(stop): {e}"))?;
            let start_h = unsafe { CreateEventW(None, true, false, PCWSTR::null()) }
                .map_err(|e| format!("CreateEventW(start): {e}"))?;

            let stop_raw = stop_h.0;
            let start_raw = start_h.0;
            let (init_tx, init_rx) = bounded::<Result<LlStreamInfo, String>>(1);
            let (start_tx, start_rx) = bounded::<Result<(), String>>(1);

            let join = thread::Builder::new()
                .name("wasapi-ll-in".to_string())
                .spawn(move || {
                    let _stop_guard = HandleGuard(HANDLE(stop_raw));
                    let _start_guard = HandleGuard(HANDLE(start_raw));
                    run_input_thread(
                        &device_name,
                        HANDLE(stop_raw),
                        HANDLE(start_raw),
                        init_tx,
                        start_tx,
                        prod,
                        error_flag,
                        dsp_thread,
                        in_ring_samples,
                    );
                })
                .map_err(|e| {
                    unsafe {
                        let _ = CloseHandle(stop_h);
                        let _ = CloseHandle(start_h);
                    }
                    format!("spawn wasapi-ll-in: {e}")
                })?;

            let info = match init_rx.recv() {
                Ok(Ok(info)) => info,
                Ok(Err(e)) => {
                    let _ = join.join();
                    return Err(e);
                }
                Err(_) => {
                    let _ = join.join();
                    return Err("wasapi-ll-in init channel closed".to_string());
                }
            };

            Ok(Self {
                info,
                stop_ev: SendEvent::new_from(stop_h),
                start_ev: SendEvent::new_from(start_h),
                start_res_rx: Some(start_rx),
                started: false,
                join: Some(join),
            })
        }

        pub fn open_output(
            device_name: String,
            cons: HeapCons<f32>,
            error_flag: Arc<AtomicBool>,
            xruns: Arc<AtomicU64>,
            out_ring_samples: Option<Arc<AtomicU32>>,
        ) -> Result<Self, String> {
            let stop_h = unsafe { CreateEventW(None, true, false, PCWSTR::null()) }
                .map_err(|e| format!("CreateEventW(stop): {e}"))?;
            let start_h = unsafe { CreateEventW(None, true, false, PCWSTR::null()) }
                .map_err(|e| format!("CreateEventW(start): {e}"))?;

            let stop_raw = stop_h.0;
            let start_raw = start_h.0;
            let (init_tx, init_rx) = bounded::<Result<LlStreamInfo, String>>(1);
            let (start_tx, start_rx) = bounded::<Result<(), String>>(1);

            let join = thread::Builder::new()
                .name("wasapi-ll-out".to_string())
                .spawn(move || {
                    let _stop_guard = HandleGuard(HANDLE(stop_raw));
                    let _start_guard = HandleGuard(HANDLE(start_raw));
                    run_output_thread(
                        &device_name,
                        HANDLE(stop_raw),
                        HANDLE(start_raw),
                        init_tx,
                        start_tx,
                        cons,
                        error_flag,
                        xruns,
                        out_ring_samples,
                    );
                })
                .map_err(|e| {
                    unsafe {
                        let _ = CloseHandle(stop_h);
                        let _ = CloseHandle(start_h);
                    }
                    format!("spawn wasapi-ll-out: {e}")
                })?;

            let info = match init_rx.recv() {
                Ok(Ok(info)) => info,
                Ok(Err(e)) => {
                    let _ = join.join();
                    return Err(e);
                }
                Err(_) => {
                    let _ = join.join();
                    return Err("wasapi-ll-out init channel closed".to_string());
                }
            };

            Ok(Self {
                info,
                stop_ev: SendEvent::new_from(stop_h),
                start_ev: SendEvent::new_from(start_h),
                start_res_rx: Some(start_rx),
                started: false,
                join: Some(join),
            })
        }

        pub fn start(&mut self) -> Result<(), String> {
            if self.started {
                return Ok(());
            }
            self.started = true;
            self.start_ev.signal();
            if let Some(rx) = self.start_res_rx.take() {
                match rx.recv() {
                    Ok(res) => res,
                    Err(_) => Err("IAudioClient3 start channel closed".to_string()),
                }
            } else {
                Ok(())
            }
        }
    }

    impl Drop for LlStream {
        fn drop(&mut self) {
            self.stop_ev.signal();
            if let Some(h) = self.join.take() {
                let _ = h.join();
            }
        }
    }

    fn init_audio_client3(
        is_input: bool,
        device_name: &str,
    ) -> Result<(IAudioClient3, HandleGuard, LlStreamInfo, usize, SampleFmt), String> {
        let dev = find_mm_device(is_input, Some(device_name))?;
        unsafe {
            let client: IAudioClient3 = dev
                .Activate(CLSCTX_ALL, None)
                .map_err(|e| format!("Activate(IAudioClient3): {e}"))?;
            let mix_ptr = client
                .GetMixFormat()
                .map_err(|e| format!("GetMixFormat: {e}"))?;
            let _mix_guard = CoMemGuard(mix_ptr);
            let (sample_rate, channels, fmt) = parse_wave_format(mix_ptr)?;

            let mut default_p = 0u32;
            let mut fundamental_p = 0u32;
            let mut min_p = 0u32;
            let mut max_p = 0u32;
            client
                .GetSharedModeEnginePeriod(
                    mix_ptr,
                    &mut default_p,
                    &mut fundamental_p,
                    &mut min_p,
                    &mut max_p,
                )
                .map_err(|e| format!("GetSharedModeEnginePeriod: {e}"))?;

            let req_period = min_p.max(1);
            client
                .InitializeSharedAudioStream(
                    AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                    req_period,
                    mix_ptr,
                    None,
                )
                .map_err(|e| format!("InitializeSharedAudioStream(period={req_period}): {e}"))?;

            let buffer_frames = client
                .GetBufferSize()
                .map_err(|e| format!("GetBufferSize: {e}"))?;

            let audio_ev = CreateEventW(None, false, false, PCWSTR::null())
                .map_err(|e| format!("CreateEventW(audio): {e}"))?;
            let audio_guard = HandleGuard(audio_ev);
            client
                .SetEventHandle(audio_ev)
                .map_err(|e| format!("SetEventHandle: {e}"))?;

            // Query actual period active on the shared engine after initialization.
            let mut cur_fmt_ptr = std::ptr::null_mut();
            let mut cur_period = req_period;
            if client
                .GetCurrentSharedModeEnginePeriod(&mut cur_fmt_ptr, &mut cur_period)
                .is_ok()
                && !cur_fmt_ptr.is_null()
            {
                let _cur_guard = CoMemGuard(cur_fmt_ptr);
            }

            let info = LlStreamInfo {
                sample_rate,
                period_frames: cur_period,
                default_period_frames: default_p,
                buffer_frames,
            };
            Ok((client, audio_guard, info, channels, fmt))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_input_thread(
        device_name: &str,
        stop_ev: HANDLE,
        start_ev: HANDLE,
        init_tx: Sender<Result<LlStreamInfo, String>>,
        start_tx: Sender<Result<(), String>>,
        mut prod: HeapProd<f32>,
        error_flag: Arc<AtomicBool>,
        dsp_thread: Arc<OnceLock<thread::Thread>>,
        in_ring_samples: Arc<AtomicU32>,
    ) {
        let _com = match ComGuard::init_mta() {
            Ok(g) => g,
            Err(e) => {
                let _ = init_tx.send(Err(e));
                return;
            }
        };

        let (client, audio_guard, info, channels, fmt) = match init_audio_client3(true, device_name)
        {
            Ok(v) => v,
            Err(e) => {
                let _ = init_tx.send(Err(e));
                return;
            }
        };

        let capture: IAudioCaptureClient = match unsafe { client.GetService() } {
            Ok(c) => c,
            Err(e) => {
                let _ = init_tx.send(Err(format!("GetService(IAudioCaptureClient): {e}")));
                return;
            }
        };

        let _ = init_tx.send(Ok(info));

        // Wait until caller calls start() (or drops LlStream).
        let wait_init = unsafe { WaitForMultipleObjects(&[stop_ev, start_ev], false, 10_000) };
        if wait_init.0 != WAIT_OBJECT_0.0 + 1 {
            return;
        }

        let _mmcss = MmcssGuard::enter_pro_audio();
        if let Err(e) = unsafe { client.Start() } {
            let _ = start_tx.send(Err(format!("IAudioClient3::Start(capture): {e}")));
            return;
        }
        let _ = start_tx.send(Ok(()));

        let mut resampler = SincResampler::new(info.sample_rate, SAMPLE_RATE);
        let mut mono_buf = Vec::<f32>::with_capacity(info.buffer_frames.max(2048) as usize);
        let handles = [stop_ev, audio_guard.0];
        let inv_ch = 1.0 / channels as f32;

        loop {
            let w = unsafe { WaitForMultipleObjects(&handles, false, 2000) };
            if w == WAIT_OBJECT_0 {
                break;
            }
            if w.0 != WAIT_OBJECT_0.0 + 1 {
                continue;
            }

            loop {
                let next_len = match unsafe { capture.GetNextPacketSize() } {
                    Ok(n) => n,
                    Err(e) => {
                        let _ = e.code() == AUDCLNT_E_DEVICE_INVALIDATED;
                        error_flag.store(true, Ordering::Relaxed);
                        unsafe {
                            let _ = client.Stop();
                        }
                        return;
                    }
                };
                if next_len == 0 {
                    break;
                }

                let mut data_ptr = std::ptr::null_mut();
                let mut num_frames = 0u32;
                let mut flags = 0u32;
                if unsafe {
                    capture.GetBuffer(&mut data_ptr, &mut num_frames, &mut flags, None, None)
                }
                .is_err()
                {
                    error_flag.store(true, Ordering::Relaxed);
                    unsafe {
                        let _ = client.Stop();
                    }
                    return;
                }

                let nf = num_frames as usize;
                let silent =
                    (flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32) != 0 || data_ptr.is_null();
                mono_buf.clear();
                if silent {
                    mono_buf.resize(nf, 0.0);
                } else {
                    match fmt {
                        SampleFmt::F32 => {
                            let slice =
                                unsafe { std::slice::from_raw_parts(data_ptr as *const f32, nf * channels) };
                            for frame in slice.chunks_exact(channels) {
                                let sum: f32 = frame.iter().copied().sum();
                                mono_buf.push(sum * inv_ch);
                            }
                        }
                        SampleFmt::I16 => {
                            let slice =
                                unsafe { std::slice::from_raw_parts(data_ptr as *const i16, nf * channels) };
                            let scale = inv_ch / 32768.0;
                            for frame in slice.chunks_exact(channels) {
                                let sum: f32 = frame.iter().map(|&s| s as f32).sum();
                                mono_buf.push(sum * scale);
                            }
                        }
                    }
                }

                if unsafe { capture.ReleaseBuffer(num_frames) }.is_err() {
                    error_flag.store(true, Ordering::Relaxed);
                    unsafe {
                        let _ = client.Stop();
                    }
                    return;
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
            }
        }

        unsafe {
            let _ = client.Stop();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_output_thread(
        device_name: &str,
        stop_ev: HANDLE,
        start_ev: HANDLE,
        init_tx: Sender<Result<LlStreamInfo, String>>,
        start_tx: Sender<Result<(), String>>,
        mut cons: HeapCons<f32>,
        error_flag: Arc<AtomicBool>,
        xruns: Arc<AtomicU64>,
        out_ring_samples: Option<Arc<AtomicU32>>,
    ) {
        let _com = match ComGuard::init_mta() {
            Ok(g) => g,
            Err(e) => {
                let _ = init_tx.send(Err(e));
                return;
            }
        };

        let (client, audio_guard, info, channels, fmt) =
            match init_audio_client3(false, device_name) {
                Ok(v) => v,
                Err(e) => {
                    let _ = init_tx.send(Err(e));
                    return;
                }
            };

        let render: IAudioRenderClient = match unsafe { client.GetService() } {
            Ok(r) => r,
            Err(e) => {
                let _ = init_tx.send(Err(format!("GetService(IAudioRenderClient): {e}")));
                return;
            }
        };

        // Pre-fill initial buffer with silence so event-driven shared WASAPI pumps reliably.
        unsafe {
            if let Ok(ptr) = render.GetBuffer(info.buffer_frames) {
                let bytes = info.buffer_frames as usize
                    * channels
                    * match fmt {
                        SampleFmt::F32 => 4,
                        SampleFmt::I16 => 2,
                    };
                if !ptr.is_null() {
                    std::ptr::write_bytes(ptr, 0, bytes);
                }
                let _ = render.ReleaseBuffer(info.buffer_frames, AUDCLNT_BUFFERFLAGS_SILENT.0 as u32);
            }
        }

        let _ = init_tx.send(Ok(info));

        let wait_init = unsafe { WaitForMultipleObjects(&[stop_ev, start_ev], false, 10_000) };
        if wait_init.0 != WAIT_OBJECT_0.0 + 1 {
            return;
        }

        let _mmcss = MmcssGuard::enter_pro_audio();
        if let Err(e) = unsafe { client.Start() } {
            let _ = start_tx.send(Err(format!("IAudioClient3::Start(render): {e}")));
            return;
        }
        let _ = start_tx.send(Ok(()));

        let mut resampler = SincResampler::new(SAMPLE_RATE, info.sample_rate);
        let mut primed = false;
        let handles = [stop_ev, audio_guard.0];

        loop {
            let w = unsafe { WaitForMultipleObjects(&handles, false, 2000) };
            if w == WAIT_OBJECT_0 {
                break;
            }
            if w.0 != WAIT_OBJECT_0.0 + 1 {
                continue;
            }

            let padding = match unsafe { client.GetCurrentPadding() } {
                Ok(p) => p,
                Err(_) => {
                    error_flag.store(true, Ordering::Relaxed);
                    unsafe {
                        let _ = client.Stop();
                    }
                    return;
                }
            };

            let avail = info.buffer_frames.saturating_sub(padding) as usize;
            if avail == 0 {
                continue;
            }

            let ptr = match unsafe { render.GetBuffer(avail as u32) } {
                Ok(p) => p,
                Err(_) => {
                    error_flag.store(true, Ordering::Relaxed);
                    unsafe {
                        let _ = client.Stop();
                    }
                    return;
                }
            };

            let ready = prepare_output_block_ring(&mut cons, avail, &resampler, &mut primed);
            if let Some(ref tracker) = out_ring_samples {
                tracker.store(cons.occupied_len() as u32, Ordering::Relaxed);
            }

            let mut had_underrun = false;
            if !ready {
                let bytes = avail
                    * channels
                    * match fmt {
                        SampleFmt::F32 => 4,
                        SampleFmt::I16 => 2,
                    };
                if !ptr.is_null() {
                    unsafe { std::ptr::write_bytes(ptr, 0, bytes) };
                }
            } else {
                match fmt {
                    SampleFmt::F32 => {
                        let slice = unsafe {
                            std::slice::from_raw_parts_mut(ptr as *mut f32, avail * channels)
                        };
                        for frame in slice.chunks_exact_mut(channels) {
                            let (s, u) = resampler.pull_one(|| cons.try_pop());
                            if u {
                                had_underrun = true;
                            }
                            frame.fill(s);
                        }
                    }
                    SampleFmt::I16 => {
                        let slice = unsafe {
                            std::slice::from_raw_parts_mut(ptr as *mut i16, avail * channels)
                        };
                        for frame in slice.chunks_exact_mut(channels) {
                            let (s, u) = resampler.pull_one(|| cons.try_pop());
                            if u {
                                had_underrun = true;
                            }
                            let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                            frame.fill(q);
                        }
                    }
                }
            }

            if had_underrun {
                xruns.fetch_add(1, Ordering::Relaxed);
            }

            let release_flags = if ready {
                0
            } else {
                AUDCLNT_BUFFERFLAGS_SILENT.0 as u32
            };
            if unsafe { render.ReleaseBuffer(avail as u32, release_flags) }.is_err() {
                error_flag.store(true, Ordering::Relaxed);
                unsafe {
                    let _ = client.Stop();
                }
                return;
            }
        }

        unsafe {
            let _ = client.Stop();
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod imp {
    use super::*;

    pub fn probe_device_period(
        _is_input: bool,
        _device_name: Option<&str>,
    ) -> Result<(u32, u32, u32), String> {
        Err("IAudioClient3 is only available on Windows".to_string())
    }

    pub struct LlStream {
        pub info: LlStreamInfo,
    }

    impl LlStream {
        pub fn open_input(
            _device_name: String,
            _prod: HeapProd<f32>,
            _error_flag: Arc<AtomicBool>,
            _dsp_thread: Arc<OnceLock<thread::Thread>>,
            _in_ring_samples: Arc<AtomicU32>,
        ) -> Result<Self, String> {
            Err("IAudioClient3 is only available on Windows".to_string())
        }

        pub fn open_output(
            _device_name: String,
            _cons: HeapCons<f32>,
            _error_flag: Arc<AtomicBool>,
            _xruns: Arc<AtomicU64>,
            _out_ring_samples: Option<Arc<AtomicU32>>,
        ) -> Result<Self, String> {
            Err("IAudioClient3 is only available on Windows".to_string())
        }

        pub fn start(&mut self) -> Result<(), String> {
            Err("IAudioClient3 is only available on Windows".to_string())
        }
    }
}

pub use imp::{probe_device_period, LlStream};
