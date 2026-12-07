//! 5-second local A/B voice recorder and looping Original/Clean audition player.
//!
//! Playback strictly refuses VB-Cable virtual endpoints so recorded samples are never sent to calls.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{BufferSize, Device, SampleFormat, SampleRate, Stream, StreamConfig};
use crossbeam_channel::{bounded, Sender};

use crate::audio::{is_vbcable_output_name, wasapi_host};
use crate::dsp::SAMPLE_RATE;
use crate::logger;
use crate::resampler::SincResampler;

pub const AB_MAX_SECONDS: usize = 5;
pub const AB_MAX_SAMPLES: usize = SAMPLE_RATE as usize * AB_MAX_SECONDS;
const CROSSFADE_SAMPLES: f32 = 64.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbState {
    Idle,
    Recording,
    Ready,
    Playing,
}

#[derive(Debug, Clone)]
pub struct AbSnapshot {
    pub state: AbState,
    pub recorded_samples: usize,
    pub playback_pos: usize,
    pub listen_clean: bool,
    pub last_error: Option<String>,
}

impl AbSnapshot {
    pub fn recorded_secs(&self) -> f32 {
        self.recorded_samples as f32 / SAMPLE_RATE as f32
    }

    pub fn progress(&self) -> f32 {
        match self.state {
            AbState::Idle => 0.0,
            AbState::Recording => (self.recorded_samples as f32 / AB_MAX_SAMPLES as f32).clamp(0.0, 1.0),
            AbState::Ready => 1.0,
            AbState::Playing => {
                if self.recorded_samples == 0 {
                    0.0
                } else {
                    (self.playback_pos as f32 / self.recorded_samples as f32).clamp(0.0, 1.0)
                }
            }
        }
    }
}

struct PlaybackHandle {
    stop_tx: Sender<()>,
    join: Option<JoinHandle<()>>,
}

impl PlaybackHandle {
    fn stop(&mut self) {
        let _ = self.stop_tx.send(());
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

impl Drop for PlaybackHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

struct AbInner {
    state: AbState,
    raw: Vec<f32>,
    clean: Vec<f32>,
    playback: Option<PlaybackHandle>,
    last_error: Option<String>,
}

pub struct AbRecorder {
    recording_flag: AtomicBool,
    recorded_count: AtomicUsize,
    playback_pos: Arc<AtomicUsize>,
    listen_clean: Arc<AtomicBool>,
    inner: Mutex<AbInner>,
}

impl AbRecorder {
    pub fn new() -> Self {
        Self {
            recording_flag: AtomicBool::new(false),
            recorded_count: AtomicUsize::new(0),
            playback_pos: Arc::new(AtomicUsize::new(0)),
            listen_clean: Arc::new(AtomicBool::new(true)),
            inner: Mutex::new(AbInner {
                state: AbState::Idle,
                raw: Vec::new(),
                clean: Vec::new(),
                playback: None,
                last_error: None,
            }),
        }
    }

    #[inline]
    pub fn is_recording(&self) -> bool {
        self.recording_flag.load(Ordering::Relaxed)
    }

    /// Lock-free fast path called from `audio-dsp`. Never blocks or allocates.
    pub fn push_frame_from_dsp(&self, raw_frame: &[f32], clean_frame: &[f32]) {
        if !self.recording_flag.load(Ordering::Relaxed) {
            return;
        }
        let Ok(mut guard) = self.inner.try_lock() else {
            return;
        };
        if guard.state != AbState::Recording {
            self.recording_flag.store(false, Ordering::Relaxed);
            return;
        }
        let rem = AB_MAX_SAMPLES.saturating_sub(guard.raw.len());
        let take = rem.min(raw_frame.len()).min(clean_frame.len());
        if take > 0 {
            guard.raw.extend_from_slice(&raw_frame[..take]);
            guard.clean.extend_from_slice(&clean_frame[..take]);
            self.recorded_count.store(guard.raw.len(), Ordering::Relaxed);
        }
        if guard.raw.len() >= AB_MAX_SAMPLES {
            guard.state = AbState::Ready;
            self.recording_flag.store(false, Ordering::Relaxed);
        }
    }

    pub fn start_recording(&self) {
        let old = if let Ok(mut guard) = self.inner.lock() {
            let old = guard.playback.take();
            guard.last_error = None;
            if guard.raw.capacity() < AB_MAX_SAMPLES {
                guard.raw = Vec::with_capacity(AB_MAX_SAMPLES);
            } else {
                guard.raw.clear();
            }
            if guard.clean.capacity() < AB_MAX_SAMPLES {
                guard.clean = Vec::with_capacity(AB_MAX_SAMPLES);
            } else {
                guard.clean.clear();
            }
            self.recorded_count.store(0, Ordering::Relaxed);
            self.playback_pos.store(0, Ordering::Relaxed);
            guard.state = AbState::Recording;
            self.recording_flag.store(true, Ordering::Release);
            logger::info("A/B test recording started (max 5 s)");
            old
        } else {
            None
        };
        drop(old);
    }

    pub fn stop_recording(&self) {
        self.recording_flag.store(false, Ordering::SeqCst);
        if let Ok(mut guard) = self.inner.lock() {
            if guard.state == AbState::Recording {
                guard.state = if guard.raw.is_empty() {
                    AbState::Idle
                } else {
                    AbState::Ready
                };
                logger::info(&format!(
                    "A/B test recording stopped ({:.2} s)",
                    guard.raw.len() as f32 / SAMPLE_RATE as f32
                ));
            }
        }
    }

    pub fn clear(&self) {
        self.recording_flag.store(false, Ordering::SeqCst);
        let old = if let Ok(mut guard) = self.inner.lock() {
            let old = guard.playback.take();
            guard.raw.clear();
            guard.clean.clear();
            guard.state = AbState::Idle;
            guard.last_error = None;
            self.recorded_count.store(0, Ordering::Relaxed);
            self.playback_pos.store(0, Ordering::Relaxed);
            old
        } else {
            None
        };
        drop(old);
    }

    pub fn set_listen_clean(&self, clean: bool) {
        self.listen_clean.store(clean, Ordering::Relaxed);
    }

    pub fn stop_playback(&self) {
        let old = if let Ok(mut guard) = self.inner.lock() {
            let old = guard.playback.take();
            if guard.state == AbState::Playing {
                guard.state = if guard.raw.is_empty() {
                    AbState::Idle
                } else {
                    AbState::Ready
                };
            }
            self.playback_pos.store(0, Ordering::Relaxed);
            old
        } else {
            None
        };
        drop(old);
    }

    pub fn start_playback(&self, preferred_monitor: Option<&str>) {
        self.recording_flag.store(false, Ordering::SeqCst);
        let (old, raw_arc, clean_arc) = {
            let Ok(mut guard) = self.inner.lock() else {
                return;
            };
            let old = guard.playback.take();
            guard.last_error = None;
            if guard.raw.is_empty() || guard.raw.len() != guard.clean.len() {
                guard.state = AbState::Idle;
                drop(guard);
                drop(old);
                return;
            }
            (old, Arc::new(guard.raw.clone()), Arc::new(guard.clean.clone()))
        };
        drop(old);

        let pref_owned = preferred_monitor.map(|s| s.to_string());
        let listen_clean = Arc::clone(&self.listen_clean);
        let playback_pos = Arc::clone(&self.playback_pos);
        let (init_tx, init_rx) = bounded::<Result<String, String>>(1);
        let (stop_tx, stop_rx) = bounded::<()>(1);

        let spawn_res = thread::Builder::new()
            .name("ab-test-playback".to_string())
            .spawn(move || {
                match open_local_playback_stream(
                    pref_owned.as_deref(),
                    raw_arc,
                    clean_arc,
                    listen_clean,
                    playback_pos,
                ) {
                    Ok((stream, dev_name)) => {
                        let _ = init_tx.send(Ok(dev_name));
                        let _ = stop_rx.recv();
                        drop(stream);
                    }
                    Err(err) => {
                        let _ = init_tx.send(Err(err));
                    }
                }
            });

        let result = match spawn_res {
            Ok(join) => match init_rx.recv() {
                Ok(Ok(dev_name)) => Ok((
                    PlaybackHandle {
                        stop_tx,
                        join: Some(join),
                    },
                    dev_name,
                )),
                Ok(Err(err)) => {
                    let _ = join.join();
                    Err(err)
                }
                Err(_) => {
                    let _ = join.join();
                    Err("A/B playback thread exited unexpectedly".to_string())
                }
            },
            Err(e) => Err(format!("Failed to spawn A/B playback thread: {e}")),
        };

        if let Ok(mut guard) = self.inner.lock() {
            match result {
                Ok((handle, dev_name)) => {
                    guard.playback = Some(handle);
                    guard.state = AbState::Playing;
                    guard.last_error = None;
                    logger::info(&format!("A/B test playback started on '{dev_name}'"));
                }
                Err(err) => {
                    guard.playback = None;
                    guard.state = AbState::Ready;
                    logger::warn(&format!("A/B test playback failed: {err}"));
                    guard.last_error = Some(err);
                }
            }
        }
    }

    pub fn snapshot(&self) -> AbSnapshot {
        let listen_clean = self.listen_clean.load(Ordering::Relaxed);
        let playback_pos = self.playback_pos.load(Ordering::Relaxed);
        if let Ok(guard) = self.inner.try_lock() {
            AbSnapshot {
                state: guard.state,
                recorded_samples: guard.raw.len(),
                playback_pos,
                listen_clean,
                last_error: guard.last_error.clone(),
            }
        } else {
            AbSnapshot {
                state: if self.recording_flag.load(Ordering::Relaxed) {
                    AbState::Recording
                } else {
                    AbState::Idle
                },
                recorded_samples: self.recorded_count.load(Ordering::Relaxed),
                playback_pos,
                listen_clean,
                last_error: None,
            }
        }
    }
}

impl Drop for AbRecorder {
    fn drop(&mut self) {
        self.stop_playback();
    }
}

fn find_non_vbcable_output(preferred: Option<&str>) -> Result<(Device, String), String> {
    let host = wasapi_host();

    if let Some(target) = preferred {
        if !is_vbcable_output_name(target) {
            if let Ok(devs) = host.output_devices() {
                for dev in devs {
                    if let Ok(name) = dev.name() {
                        if name == target {
                            return Ok((dev, name));
                        }
                    }
                }
            }
        }
    }

    if let Some(def) = host.default_output_device() {
        if let Ok(name) = def.name() {
            if !is_vbcable_output_name(&name) {
                return Ok((def, name));
            }
        }
    }

    if let Ok(devs) = host.output_devices() {
        for dev in devs {
            if let Ok(name) = dev.name() {
                if !is_vbcable_output_name(&name) {
                    return Ok((dev, name));
                }
            }
        }
    }

    Err("No physical speaker/headphone output found (VB-Cable is blocked for A/B playback).".to_string())
}

fn open_local_playback_stream(
    preferred_monitor: Option<&str>,
    raw: Arc<Vec<f32>>,
    clean: Arc<Vec<f32>>,
    listen_clean: Arc<AtomicBool>,
    playback_pos: Arc<AtomicUsize>,
) -> Result<(Stream, String), String> {
    let (dev, name) = find_non_vbcable_output(preferred_monitor)?;
    let default_cfg = dev
        .default_output_config()
        .map_err(|e| format!("default_output_config: {e}"))?;
    let sample_format = default_cfg.sample_format();
    let mut cfg: StreamConfig = default_cfg.into();

    if cfg.sample_rate.0 != SAMPLE_RATE {
        let supports_48k = dev
            .supported_output_configs()
            .ok()
            .map(|it| {
                it.into_iter().any(|r| {
                    r.min_sample_rate().0 <= SAMPLE_RATE && r.max_sample_rate().0 >= SAMPLE_RATE
                })
            })
            .unwrap_or(false);
        if supports_48k {
            cfg.sample_rate = SampleRate(SAMPLE_RATE);
        }
    }
    cfg.buffer_size = BufferSize::Default;

    let ch = cfg.channels as usize;
    let dst_sr = cfg.sample_rate.0;
    let len = raw.len().min(clean.len()).max(1);
    let mut pos = 0usize;
    let mut mix = if listen_clean.load(Ordering::Relaxed) {
        1.0f32
    } else {
        0.0f32
    };
    let step_mix = 1.0f32 / CROSSFADE_SAMPLES;
    let mut resampler = SincResampler::new(SAMPLE_RATE, dst_sr);
    let err_cb = |e| {
        logger::warn(&format!("A/B playback stream error: {e}"));
    };

    playback_pos.store(0, Ordering::Relaxed);

    let mut next_source_sample = move || -> Option<f32> {
        let target = if listen_clean.load(Ordering::Relaxed) {
            1.0f32
        } else {
            0.0f32
        };
        if mix < target {
            mix = (mix + step_mix).min(target);
        } else if mix > target {
            mix = (mix - step_mix).max(target);
        }
        let s = raw[pos] * (1.0 - mix) + clean[pos] * mix;
        pos += 1;
        if pos >= len {
            pos = 0;
        }
        playback_pos.store(pos, Ordering::Relaxed);
        Some(s)
    };

    let stream = match sample_format {
        SampleFormat::F32 => dev.build_output_stream(
            &cfg,
            move |data: &mut [f32], _| {
                for frame in data.chunks_exact_mut(ch) {
                    let (s, _) = resampler.pull_one(&mut next_source_sample);
                    frame.fill(s);
                }
            },
            err_cb,
            None,
        ),
        SampleFormat::I16 => dev.build_output_stream(
            &cfg,
            move |data: &mut [i16], _| {
                for frame in data.chunks_exact_mut(ch) {
                    let (s, _) = resampler.pull_one(&mut next_source_sample);
                    let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                    frame.fill(q);
                }
            },
            err_cb,
            None,
        ),
        SampleFormat::U16 => dev.build_output_stream(
            &cfg,
            move |data: &mut [u16], _| {
                for frame in data.chunks_exact_mut(ch) {
                    let (s, _) = resampler.pull_one(&mut next_source_sample);
                    let q = ((s.clamp(-1.0, 1.0) * 32767.0) + 32768.0).round() as u16;
                    frame.fill(q);
                }
            },
            err_cb,
            None,
        ),
        other => return Err(format!("Unsupported playback sample format: {other:?}")),
    }
    .map_err(|e| format!("build_output_stream: {e}"))?;

    stream
        .play()
        .map_err(|e| format!("playback start failed: {e}"))?;

    Ok((stream, name))
}
