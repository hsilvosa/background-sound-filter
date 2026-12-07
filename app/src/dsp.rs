//! Native Rust DSP chain: 75 Hz HPF -> DeepFilterNet 3 -> optional Soft Gate -> Clean Gain -> Mute -> Soft Limiter.

use std::f32::consts::PI;

use crate::config::AppConfig;
use crate::df_ffi::DeepFilterEngine;

pub const SAMPLE_RATE: u32 = 48_000;
pub const FRAME_SIZE: usize = 480;

const LIMITER_KNEE: f32 = 0.92;
const LIMITER_MAX: f32 = 0.999;
const SOFT_GATE_ATTACK_ALPHA: f32 = 0.85;
const SOFT_GATE_RELEASE_ALPHA: f32 = 0.12;

#[inline]
pub fn db_to_linear(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}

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
            let limited =
                sign * (LIMITER_KNEE + headroom * ((abs_x - LIMITER_KNEE) / headroom).tanh());
            *s = limited.clamp(-LIMITER_MAX, LIMITER_MAX);
        }
    }
}

#[inline]
fn apply_linear_ramp(samples: &mut [f32], start_gain: f32, end_gain: f32) {
    if (start_gain - end_gain).abs() < 1e-6 {
        if end_gain == 0.0 {
            samples.fill(0.0);
        } else if (end_gain - 1.0).abs() >= 1e-6 {
            for s in samples.iter_mut() {
                *s *= end_gain;
            }
        }
        return;
    }
    let denom = (samples.len().saturating_sub(1)).max(1) as f32;
    let delta = end_gain - start_gain;
    for (i, s) in samples.iter_mut().enumerate() {
        let g = start_gain + (i as f32 / denom) * delta;
        *s *= g;
    }
}

pub struct FrameTelemetry {
    pub in_rms_db: f32,
    pub out_rms_db: f32,
    pub lsnr_db: f32,
    pub atten_db: f32,
}

pub struct VoiceCleanDsp {
    engine: DeepFilterEngine,
    hpf: HighPassFilter,
    hpf_enabled: bool,
    soft_gate_enabled: bool,
    soft_gate_floor_gain: f32,
    soft_gate_hold_frames: usize,
    soft_gate_thresh_db: f32,
    target_gain_linear: f32,
    current_gain_linear: f32,
    muted: bool,
    current_mute_gain: f32,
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
                "Expected DeepFilterNet frame_length={}, got {}",
                FRAME_SIZE, engine.frame_length
            ));
        }

        let gain_lin = db_to_linear(cfg.gain_db.clamp(-12.0, 18.0));
        let mute_gain = if cfg.muted { 0.0 } else { 1.0 };

        Ok(Self {
            engine,
            hpf: HighPassFilter::new(75.0, SAMPLE_RATE as f64),
            hpf_enabled: cfg.hpf_enabled,
            soft_gate_enabled: cfg.soft_gate_enabled,
            soft_gate_floor_gain: db_to_linear(cfg.soft_gate_floor_db.clamp(-40.0, -6.0)),
            soft_gate_hold_frames: ((cfg.soft_gate_hold_ms.clamp(50, 1000) as f32) / 10.0)
                .round()
                .max(1.0) as usize,
            soft_gate_thresh_db: cfg.soft_gate_thresh_db.clamp(-65.0, -25.0),
            target_gain_linear: gain_lin,
            current_gain_linear: gain_lin,
            muted: cfg.muted,
            current_mute_gain: mute_gain,
            bypass: cfg.bypass,
            hold_counter: 0,
            gate_gain: 1.0,
            work_in: [0.0; FRAME_SIZE],
            work_out: [0.0; FRAME_SIZE],
        })
    }

    pub fn update_settings(&mut self, cfg: &AppConfig) {
        self.engine.set_atten_lim(cfg.atten_lim_db.clamp(10.0, 100.0));
        self.engine
            .set_post_filter_beta(cfg.post_filter_beta.clamp(0.0, 0.08));
        self.hpf_enabled = cfg.hpf_enabled;
        self.soft_gate_enabled = cfg.soft_gate_enabled;
        self.soft_gate_floor_gain = db_to_linear(cfg.soft_gate_floor_db.clamp(-40.0, -6.0));
        self.soft_gate_hold_frames = ((cfg.soft_gate_hold_ms.clamp(50, 1000) as f32) / 10.0)
            .round()
            .max(1.0) as usize;
        self.soft_gate_thresh_db = cfg.soft_gate_thresh_db.clamp(-65.0, -25.0);
        if !self.soft_gate_enabled {
            self.gate_gain = 1.0;
            self.hold_counter = 0;
        }
        self.target_gain_linear = db_to_linear(cfg.gain_db.clamp(-12.0, 18.0));
        self.muted = cfg.muted;
        self.bypass = cfg.bypass;
    }

    pub fn reset(&mut self) {
        self.hpf.reset();
        self.hold_counter = 0;
        self.gate_gain = 1.0;
        self.current_gain_linear = self.target_gain_linear;
        self.current_mute_gain = if self.muted { 0.0 } else { 1.0 };
    }

    pub fn process_frame(&mut self, input: &[f32], output: &mut [f32]) -> FrameTelemetry {
        self.process_frame_ex(input, output, None)
    }

    /// Processes one 480-sample (10 ms) frame.
    /// If `pre_mute_clean` is `Some`, writes the processed, gained, limited audio *before* mute
    /// so the local A/B tester can record even while the live mic output is muted.
    pub fn process_frame_ex(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        pre_mute_clean: Option<&mut [f32]>,
    ) -> FrameTelemetry {
        debug_assert_eq!(input.len(), FRAME_SIZE);
        debug_assert_eq!(output.len(), FRAME_SIZE);

        let in_rms_db = rms_db(input);
        let prev_mute = self.current_mute_gain;
        let next_mute = if self.muted { 0.0 } else { 1.0 };
        self.current_mute_gain = next_mute;

        let prev_gain = self.current_gain_linear;
        let next_gain = self.target_gain_linear;
        self.current_gain_linear = next_gain;

        if self.bypass {
            self.work_out.copy_from_slice(input);
            soft_limit_in_place(&mut self.work_out);

            if let Some(ab_buf) = pre_mute_clean {
                debug_assert_eq!(ab_buf.len(), FRAME_SIZE);
                ab_buf.copy_from_slice(&self.work_out);
            }

            apply_linear_ramp(&mut self.work_out, prev_mute, next_mute);
            output.copy_from_slice(&self.work_out);

            return FrameTelemetry {
                in_rms_db,
                out_rms_db: rms_db(output),
                lsnr_db: 0.0,
                atten_db: 0.0,
            };
        }

        self.work_in.copy_from_slice(input);
        if self.hpf_enabled {
            self.hpf.process_in_place(&mut self.work_in);
        }

        let lsnr_db = self.engine.process_frame(&mut self.work_in, &mut self.work_out);

        if self.soft_gate_enabled {
            let post_rms_db = rms_db(&self.work_out);
            let speech_active = lsnr_db > -5.0 || post_rms_db > self.soft_gate_thresh_db;
            if speech_active {
                self.hold_counter = self.soft_gate_hold_frames;
            } else if self.hold_counter > 0 {
                self.hold_counter -= 1;
            }

            let target_gate = if self.hold_counter > 0 {
                1.0
            } else {
                self.soft_gate_floor_gain
            };
            let alpha = if target_gate > self.gate_gain {
                SOFT_GATE_ATTACK_ALPHA
            } else {
                SOFT_GATE_RELEASE_ALPHA
            };
            let prev_gate = self.gate_gain;
            let next_gate = prev_gate + alpha * (target_gate - prev_gate);
            self.gate_gain = next_gate;

            apply_linear_ramp(&mut self.work_out, prev_gate, next_gate);
        }

        // Measure pure noise-reduction attenuation prior to user gain and mute.
        let post_df_rms_db = rms_db(&self.work_out);
        let atten_db = if self.muted {
            0.0
        } else {
            (in_rms_db - post_df_rms_db).max(0.0)
        };

        // Smooth per-sample digital clean gain -> soft limiter.
        apply_linear_ramp(&mut self.work_out, prev_gain, next_gain);
        soft_limit_in_place(&mut self.work_out);

        if let Some(ab_buf) = pre_mute_clean {
            debug_assert_eq!(ab_buf.len(), FRAME_SIZE);
            ab_buf.copy_from_slice(&self.work_out);
        }

        // Smooth 10 ms mute ramp (exact 0.0 once muted).
        apply_linear_ramp(&mut self.work_out, prev_mute, next_mute);
        output.copy_from_slice(&self.work_out);

        FrameTelemetry {
            in_rms_db,
            out_rms_db: rms_db(output),
            lsnr_db,
            atten_db,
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
        let mut last_noise_atten = 0.0f32;
        let t0 = std::time::Instant::now();
        for f in 0..n_frames {
            let sl = f * FRAME_SIZE..(f + 1) * FRAME_SIZE;
            let tel = dsp.process_frame(&mixed[sl.clone()], &mut cleaned[sl]);
            if f == 60 {
                last_noise_atten = tel.atten_db;
            }
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let avg_ms = elapsed_ms / n_frames as f64;

        let noise_in = rms_db(&mixed[20 * FRAME_SIZE..80 * FRAME_SIZE]);
        let noise_out = rms_db(&cleaned[20 * FRAME_SIZE..80 * FRAME_SIZE]);
        let atten_db = noise_in - noise_out;
        let speech_out = rms_db(&cleaned[110 * FRAME_SIZE..230 * FRAME_SIZE]);

        assert!(
            atten_db > 10.0,
            "Expected >10 dB noise reduction, got {atten_db:.2} dB"
        );
        assert!(
            last_noise_atten > 8.0,
            "Expected telemetry atten_db > 8 dB in noise segment, got {last_noise_atten:.2} dB"
        );
        assert!(
            speech_out > -28.0,
            "Speech overly attenuated: {speech_out:.2} dB"
        );
        assert!(avg_ms < 2.5, "Too slow per 10ms frame: {avg_ms:.3} ms");
        assert!(cleaned.iter().all(|x| x.is_finite() && x.abs() <= 0.999));
    }

    #[test]
    fn clean_gain_boosts_quiet_signal_and_limiter_caps_peaks() {
        let mut cfg = AppConfig::default();
        cfg.gain_db = 0.0;
        let mut dsp_unity = VoiceCleanDsp::new(&cfg).expect("DF3 init");
        cfg.gain_db = 12.0;
        let mut dsp_boost = VoiceCleanDsp::new(&cfg).expect("DF3 init");

        let n_frames = 40;
        let mut tone = vec![0.0f32; n_frames * FRAME_SIZE];
        for (i, s) in tone.iter_mut().enumerate() {
            let t = i as f32 / SAMPLE_RATE as f32;
            *s = 0.05 * (2.0 * PI * 300.0 * t).sin();
        }
        let mut out0 = vec![0.0f32; tone.len()];
        let mut out12 = vec![0.0f32; tone.len()];
        for f in 0..n_frames {
            let sl = f * FRAME_SIZE..(f + 1) * FRAME_SIZE;
            dsp_unity.process_frame(&tone[sl.clone()], &mut out0[sl.clone()]);
            dsp_boost.process_frame(&tone[sl.clone()], &mut out12[sl]);
        }
        let diff_db = rms_db(&out12[20 * FRAME_SIZE..]) - rms_db(&out0[20 * FRAME_SIZE..]);
        assert!(
            (diff_db - 12.0).abs() < 0.5,
            "Expected ~+12 dB gain boost, got {diff_db:.2} dB"
        );

        // Loud signal at +18 dB gain must remain strictly capped at <= 0.999
        cfg.gain_db = 18.0;
        dsp_boost.update_settings(&cfg);
        let mut loud = [0.0f32; FRAME_SIZE];
        for (i, s) in loud.iter_mut().enumerate() {
            let t = i as f32 / SAMPLE_RATE as f32;
            *s = 0.85 * (2.0 * PI * 440.0 * t).sin();
        }
        let mut out_loud = [0.0f32; FRAME_SIZE];
        for _ in 0..5 {
            dsp_boost.process_frame(&loud, &mut out_loud);
            assert!(
                out_loud.iter().all(|x| x.is_finite() && x.abs() <= LIMITER_MAX),
                "Limiter failed to cap output at {LIMITER_MAX}"
            );
        }
    }

    #[test]
    fn mute_ramps_to_exact_zero_in_active_and_bypass_modes() {
        let mut cfg = AppConfig::default();
        let mut dsp = VoiceCleanDsp::new(&cfg).expect("DF3 init");

        let make_speech_frame = |frame_idx: usize, dst: &mut [f32; FRAME_SIZE]| {
            for (i, s) in dst.iter_mut().enumerate() {
                let sample_idx = frame_idx * FRAME_SIZE + i;
                let t = sample_idx as f32 / SAMPLE_RATE as f32;
                let f0 = 145.0 + 14.0 * (2.0 * PI * 2.5 * t).sin();
                *s = 0.22 * (2.0 * PI * f0 * t).sin() + 0.08 * (4.0 * PI * f0 * t).sin();
            }
        };

        let mut frame = [0.0f32; FRAME_SIZE];
        let mut out = [0.0f32; FRAME_SIZE];
        let mut pre_mute = [0.0f32; FRAME_SIZE];

        // Warm up unmuted with continuous modulated harmonics (speech-like)
        for f in 0..20 {
            make_speech_frame(f, &mut frame);
            dsp.process_frame(&frame, &mut out);
        }

        // Engage mute: ramp frame reaches 0.0 at last sample, next frame is exact 0.0
        cfg.muted = true;
        dsp.update_settings(&cfg);
        make_speech_frame(20, &mut frame);
        dsp.process_frame_ex(&frame, &mut out, Some(&mut pre_mute));
        assert_eq!(out[FRAME_SIZE - 1], 0.0);
        let pre_db = rms_db(&pre_mute);
        assert!(
            pre_db > -30.0,
            "pre_mute_clean should stay active for local A/B test while muted (got {pre_db:.1} dB)"
        );

        make_speech_frame(21, &mut frame);
        let tel = dsp.process_frame_ex(&frame, &mut out, Some(&mut pre_mute));
        assert!(
            out.iter().all(|&x| x == 0.0),
            "Muted active frame must be exact 0.0"
        );
        assert_eq!(tel.atten_db, 0.0);

        // Also enforce mute during bypass mode
        cfg.bypass = true;
        dsp.update_settings(&cfg);
        make_speech_frame(22, &mut frame);
        dsp.process_frame(&frame, &mut out);
        assert!(
            out.iter().all(|&x| x == 0.0),
            "Muted bypass frame must be exact 0.0"
        );
    }

    #[test]
    fn configurable_soft_gate_floor_attenuates_quiet_floor() {
        let mut cfg_shallow = AppConfig::default();
        cfg_shallow.atten_lim_db = 10.0;
        cfg_shallow.soft_gate_enabled = true;
        cfg_shallow.soft_gate_hold_ms = 50;
        cfg_shallow.soft_gate_thresh_db = -25.0;
        cfg_shallow.soft_gate_floor_db = -6.0;

        let mut cfg_deep = cfg_shallow.clone();
        cfg_deep.soft_gate_floor_db = -36.0;

        let mut dsp_shallow = VoiceCleanDsp::new(&cfg_shallow).expect("DF3 init");
        let mut dsp_deep = VoiceCleanDsp::new(&cfg_deep).expect("DF3 init");

        let mut state: u64 = 0xfeed_face_cafe_babe;
        let mut frame = [0.0f32; FRAME_SIZE];
        let mut out_shallow = [0.0f32; FRAME_SIZE];
        let mut out_deep = [0.0f32; FRAME_SIZE];

        for _ in 0..80 {
            for s in frame.iter_mut() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((state >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;
                *s = 0.01 * u;
            }
            dsp_shallow.process_frame(&frame, &mut out_shallow);
            dsp_deep.process_frame(&frame, &mut out_deep);
        }

        let db_shallow = rms_db(&out_shallow);
        let db_deep = rms_db(&out_deep);
        assert!(
            db_shallow - db_deep > 18.0,
            "Expected deeper gate floor (-36 vs -6 dB) to lower level by >18 dB, got {:.2} dB (shallow={db_shallow:.1}, deep={db_deep:.1})",
            db_shallow - db_deep
        );
    }
}
