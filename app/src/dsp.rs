//! Native Rust DSP chain: 75 Hz HPF -> DeepFilterNet 3 -> optional Soft Gate -> Soft Limiter.

use std::f32::consts::PI;

use crate::config::AppConfig;
use crate::df_ffi::DeepFilterEngine;

pub const SAMPLE_RATE: u32 = 48_000;
pub const FRAME_SIZE: usize = 480;

const LIMITER_KNEE: f32 = 0.92;
const LIMITER_MAX: f32 = 0.999;
const SOFT_GATE_FLOOR_GAIN: f32 = 0.125_892_54; // 10^(-18 / 20)
const SOFT_GATE_HOLD_FRAMES: usize = 35; // 350 ms
const SOFT_GATE_ATTACK_ALPHA: f32 = 0.85;
const SOFT_GATE_RELEASE_ALPHA: f32 = 0.12;

/// 2nd-order Butterworth high-pass biquad (Transposed Direct Form II).
pub struct HighPassFilter {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl HighPassFilter {
    pub fn new(cutoff_hz: f64, sample_rate: f64) -> Self {
        let w0 = 2.0 * (PI as f64) * cutoff_hz / sample_rate;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let alpha = sin_w0 / (2.0 * q);

        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w0) * 0.5) / a0,
            b1: (-(1.0 + cos_w0)) / a0,
            b2: ((1.0 + cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        for s in samples.iter_mut() {
            let x = *s as f64;
            let y = self.b0 * x + self.z1;
            self.z1 = self.b1 * x - self.a1 * y + self.z2;
            self.z2 = self.b2 * x - self.a2 * y;
            *s = y as f32;
        }
    }
}

pub fn rms_db(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -90.0;
    }
    let sum_sq: f64 = samples.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let rms = ((sum_sq / samples.len() as f64) + 1e-18).sqrt();
    20.0 * (rms.max(1e-9) as f32).log10()
}

pub fn soft_limit_in_place(samples: &mut [f32]) {
    let headroom = LIMITER_MAX - LIMITER_KNEE;
    for s in samples.iter_mut() {
        let abs_x = s.abs();
        if abs_x > LIMITER_KNEE {
            let sign = s.signum();
            let limited = sign * (LIMITER_KNEE + headroom * ((abs_x - LIMITER_KNEE) / headroom).tanh());
            *s = limited.clamp(-LIMITER_MAX, LIMITER_MAX);
        }
    }
}

pub struct FrameTelemetry {
    pub in_rms_db: f32,
    pub out_rms_db: f32,
    pub lsnr_db: f32,
}

pub struct VoiceCleanDsp {
    engine: DeepFilterEngine,
    hpf: HighPassFilter,
    hpf_enabled: bool,
    soft_gate_enabled: bool,
    bypass: bool,
    hold_counter: usize,
    gate_gain: f32,
    work_in: [f32; FRAME_SIZE],
    work_out: [f32; FRAME_SIZE],
}

impl VoiceCleanDsp {
    pub fn new(cfg: &AppConfig) -> Result<Self, String> {
        let engine = DeepFilterEngine::new(cfg.atten_lim_db, cfg.post_filter_beta)?;
        if engine.frame_length != FRAME_SIZE {
            return Err(format!(
                "Se esperaba frame_length={} de DeepFilterNet, pero devolvio {}",
                FRAME_SIZE, engine.frame_length
            ));
        }

        Ok(Self {
            engine,
            hpf: HighPassFilter::new(75.0, SAMPLE_RATE as f64),
            hpf_enabled: cfg.hpf_enabled,
            soft_gate_enabled: cfg.soft_gate_enabled,
            bypass: cfg.bypass,
            hold_counter: 0,
            gate_gain: 1.0,
            work_in: [0.0; FRAME_SIZE],
            work_out: [0.0; FRAME_SIZE],
        })
    }

    pub fn update_settings(&mut self, cfg: &AppConfig) {
        self.engine.set_atten_lim(cfg.atten_lim_db);
        self.engine.set_post_filter_beta(cfg.post_filter_beta);
        self.hpf_enabled = cfg.hpf_enabled;
        self.soft_gate_enabled = cfg.soft_gate_enabled;
        if !self.soft_gate_enabled {
            self.gate_gain = 1.0;
            self.hold_counter = 0;
        }
        self.bypass = cfg.bypass;
    }

    pub fn reset(&mut self) {
        self.hpf.reset();
        self.hold_counter = 0;
        self.gate_gain = 1.0;
    }

    pub fn process_frame(&mut self, input: &[f32], output: &mut [f32]) -> FrameTelemetry {
        debug_assert_eq!(input.len(), FRAME_SIZE);
        debug_assert_eq!(output.len(), FRAME_SIZE);

        let in_rms_db = rms_db(input);

        if self.bypass {
            output.copy_from_slice(input);
            for s in output.iter_mut() {
                *s = s.clamp(-LIMITER_MAX, LIMITER_MAX);
            }
            return FrameTelemetry {
                in_rms_db,
                out_rms_db: rms_db(output),
                lsnr_db: 0.0,
            };
        }

        self.work_in.copy_from_slice(input);
        if self.hpf_enabled {
            self.hpf.process_in_place(&mut self.work_in);
        }

        let lsnr_db = self.engine.process_frame(&mut self.work_in, &mut self.work_out);

        if self.soft_gate_enabled {
            let post_rms_db = rms_db(&self.work_out);
            let speech_active = lsnr_db > -5.0 || post_rms_db > -45.0;
            if speech_active {
                self.hold_counter = SOFT_GATE_HOLD_FRAMES;
            } else if self.hold_counter > 0 {
                self.hold_counter -= 1;
            }

            let target_gain = if self.hold_counter > 0 {
                1.0
            } else {
                SOFT_GATE_FLOOR_GAIN
            };
            let alpha = if target_gain > self.gate_gain {
                SOFT_GATE_ATTACK_ALPHA
            } else {
                SOFT_GATE_RELEASE_ALPHA
            };
            let prev_gain = self.gate_gain;
            let next_gain = prev_gain + alpha * (target_gain - prev_gain);
            self.gate_gain = next_gain;

            let denom = (FRAME_SIZE - 1) as f32;
            for (i, s) in self.work_out.iter_mut().enumerate() {
                let frac = i as f32 / denom;
                let g = prev_gain + frac * (next_gain - prev_gain);
                *s *= g;
            }
        }

        soft_limit_in_place(&mut self.work_out);
        output.copy_from_slice(&self.work_out);

        FrameTelemetry {
            in_rms_db,
            out_rms_db: rms_db(output),
            lsnr_db,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsp_attenuates_noise_preserves_speech_and_stays_fast() {
        let cfg = AppConfig::default();
        let mut dsp = VoiceCleanDsp::new(&cfg).expect("DeepFilterNet3 assets should load");

        let n_frames = 300; // 3 seconds
        let total = n_frames * FRAME_SIZE;
        let mut mixed = vec![0.0f32; total];

        // Deterministic broadband + 50 Hz hum noise + synthetic speech burst in 1.0..2.5 s
        let mut state: u64 = 0x1234_5678_9abc_def0;
        for (i, sample) in mixed.iter_mut().enumerate() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u1 = ((state >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;
            let t = i as f32 / SAMPLE_RATE as f32;
            let hum = 0.03 * (2.0 * PI * 50.0 * t).sin();
            let mut val = 0.04 * u1 + hum;

            if i >= SAMPLE_RATE as usize && i < (SAMPLE_RATE as usize * 5) / 2 {
                let f0 = 140.0 + 12.0 * (2.0 * PI * 2.0 * t).sin();
                val += 0.16 * (2.0 * PI * f0 * t).sin() + 0.05 * (4.0 * PI * f0 * t).sin();
            }
            *sample = val;
        }

        let mut cleaned = vec![0.0f32; total];
        let t0 = std::time::Instant::now();
        for f in 0..n_frames {
            let sl = f * FRAME_SIZE..(f + 1) * FRAME_SIZE;
            dsp.process_frame(&mixed[sl.clone()], &mut cleaned[sl]);
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let avg_ms = elapsed_ms / n_frames as f64;

        let noise_in = rms_db(&mixed[20 * FRAME_SIZE..80 * FRAME_SIZE]);
        let noise_out = rms_db(&cleaned[20 * FRAME_SIZE..80 * FRAME_SIZE]);
        let atten_db = noise_in - noise_out;
        let speech_out = rms_db(&cleaned[110 * FRAME_SIZE..230 * FRAME_SIZE]);

        assert!(atten_db > 10.0, "Expected >10 dB noise reduction, got {atten_db:.2} dB");
        assert!(speech_out > -28.0, "Speech overly attenuated: {speech_out:.2} dB");
        assert!(avg_ms < 2.5, "Too slow per 10ms frame: {avg_ms:.3} ms");
        assert!(cleaned.iter().all(|x| x.is_finite() && x.abs() <= 0.999));
    }
}
