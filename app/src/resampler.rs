//! Zero-allocation-per-callback Blackman-windowed sinc resampler (16-tap, 256 phases).

use std::f64::consts::PI;

const TAPS: usize = 16;
const HALF: usize = TAPS / 2;
const PHASES: usize = 256;

/// Polyphase Blackman-windowed sinc resampler with linear interpolation between phases.
/// Pass-through (zero delay, zero math) when `src_sr == dst_sr`.
pub struct SincResampler {
    passthrough: bool,
    step: f64,
    phase: f64,
    hist: [f32; TAPS],
    write_idx: usize,
    /// `PHASES + 1` precomputed normalized kernel rows (`mu` in `[0.0, 1.0]`).
    table: Box<[[f32; TAPS]; PHASES + 1]>,
}

impl SincResampler {
    pub fn new(src_sr: u32, dst_sr: u32) -> Self {
        let passthrough = src_sr == dst_sr || src_sr == 0 || dst_sr == 0;
        let step = if passthrough {
            1.0
        } else {
            src_sr as f64 / dst_sr as f64
        };

        let mut table = Box::new([[0.0f32; TAPS]; PHASES + 1]);
        if !passthrough {
            // Apply mild anti-aliasing guard band when downsampling so stopband above dst Nyquist is strongly rejected.
            let ratio = dst_sr as f64 / src_sr as f64;
            let cutoff = if ratio < 1.0 { 0.88 * ratio } else { 1.0 };

            for (p, row) in table.iter_mut().enumerate() {
                let mu = p as f64 / PHASES as f64;
                let mut sum = 0.0f64;
                let mut tmp = [0.0f64; TAPS];
                for (k, slot) in tmp.iter_mut().enumerate() {
                    let d = (k as f64 - (HALF - 1) as f64) - mu;
                    let u = ((d + HALF as f64) / TAPS as f64).clamp(0.0, 1.0);
                    let window =
                        0.42 - 0.5 * (2.0 * PI * u).cos() + 0.08 * (4.0 * PI * u).cos();
                    let x = d * cutoff;
                    let sinc = if x.abs() < 1e-12 {
                        cutoff
                    } else {
                        (PI * x).sin() / (PI * d)
                    };
                    let w = sinc * window;
                    *slot = w;
                    sum += w;
                }
                let inv = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
                for k in 0..TAPS {
                    row[k] = (tmp[k] * inv) as f32;
                }
            }
        }

        Self {
            passthrough,
            step,
            phase: 1.0,
            hist: [0.0; TAPS],
            write_idx: 0,
            table,
        }
    }

    #[inline]
    fn push_hist(&mut self, sample: f32) {
        self.hist[self.write_idx] = sample;
        self.write_idx = (self.write_idx + 1) & (TAPS - 1);
    }

    #[inline]
    fn eval(&self, mu: f64) -> f32 {
        let pos = (mu.clamp(0.0, 1.0)) * PHASES as f64;
        let idx = (pos as usize).min(PHASES - 1);
        let frac = (pos - idx as f64) as f32;
        let r0 = &self.table[idx];
        let r1 = &self.table[idx + 1];

        let mut acc = 0.0f32;
        let base = self.write_idx;
        for k in 0..TAPS {
            let s = self.hist[(base + k) & (TAPS - 1)];
            let w = r0[k] + frac * (r1[k] - r0[k]);
            acc += s * w;
        }
        acc
    }

    /// Push a block of input samples and invoke `emit` for each produced output sample.
    #[inline]
    pub fn push_slice<F: FnMut(f32)>(&mut self, input: &[f32], mut emit: F) {
        if self.passthrough {
            for &s in input {
                emit(s);
            }
            return;
        }
        for &s in input {
            self.push_hist(s);
            self.phase -= 1.0;
            while self.phase < 1.0 {
                emit(self.eval(self.phase));
                self.phase += self.step;
            }
        }
    }

    /// Pull one resampled output sample using `next_input` to fetch source samples on demand.
    /// Returns `(sample, had_underrun)`.
    #[inline]
    pub fn pull_one<F: FnMut() -> Option<f32>>(&mut self, mut next_input: F) -> (f32, bool) {
        if self.passthrough {
            return match next_input() {
                Some(s) => (s, false),
                None => (0.0, true),
            };
        }
        let mut underrun = false;
        while self.phase >= 1.0 {
            match next_input() {
                Some(s) => self.push_hist(s),
                None => {
                    self.push_hist(0.0);
                    underrun = true;
                }
            }
            self.phase -= 1.0;
        }
        let out = self.eval(self.phase);
        self.phase += self.step;
        (out, underrun)
    }

    /// Upper bound on source samples needed to produce `dst_frames` output samples.
    pub fn required_input_frames(&self, dst_frames: usize) -> usize {
        if self.passthrough {
            dst_frames
        } else {
            (dst_frames as f64 * self.step).ceil() as usize + 2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI as F32_PI;

    #[test]
    fn dc_unity_gain_up_and_down() {
        for (src, dst) in [(44_100, 48_000), (48_000, 44_100), (96_000, 48_000)] {
            let mut r = SincResampler::new(src, dst);
            let input = vec![0.75f32; 2048];
            let mut out = Vec::new();
            r.push_slice(&input, |s| out.push(s));
            assert!(out.len() > 500);
            for &s in &out[64..out.len() - 16] {
                assert!(
                    (s - 0.75).abs() < 1e-4,
                    "DC gain drift for {src}->{dst}: got {s}"
                );
            }
        }
    }

    #[test]
    fn preserves_1khz_sine_44100_to_48000() {
        let src = 44_100u32;
        let dst = 48_000u32;
        let mut r = SincResampler::new(src, dst);
        let input: Vec<f32> = (0..4410)
            .map(|i| 0.5 * (2.0 * F32_PI * 1000.0 * i as f32 / src as f32).sin())
            .collect();
        let mut out = Vec::new();
        r.push_slice(&input, |s| out.push(s));

        assert!((out.len() as isize - 4800).abs() <= 4);
        let steady = &out[200..out.len() - 200];
        let rms = (steady.iter().map(|&x| (x * x) as f64).sum::<f64>() / steady.len() as f64).sqrt();
        let expected_rms = 0.5 / 2.0f64.sqrt();
        assert!(
            (rms - expected_rms).abs() < 0.01,
            "1 kHz RMS mismatch: got {rms:.4}, expected {expected_rms:.4}"
        );
    }

    #[test]
    fn pull_mode_matches_dc_and_frequency() {
        let mut r = SincResampler::new(48_000, 44_100);
        let input = vec![-0.4f32; 2048];
        let mut idx = 0usize;
        let mut out = Vec::with_capacity(1500);
        for _ in 0..1500 {
            let (s, underrun) = r.pull_one(|| {
                let v = input.get(idx).copied();
                idx += 1;
                v
            });
            assert!(!underrun);
            out.push(s);
        }
        for &s in &out[64..] {
            assert!((s - (-0.4)).abs() < 1e-4, "pull DC drift: got {s}");
        }
    }

    #[test]
    fn rejects_high_frequency_when_downsampling_96k_to_48k() {
        let src = 96_000u32;
        let dst = 48_000u32;
        let mut r = SincResampler::new(src, dst);
        // 38 kHz tone is strictly above destination Nyquist (24 kHz)
        let input: Vec<f32> = (0..9600)
            .map(|i| 0.8 * (2.0 * F32_PI * 38_000.0 * i as f32 / src as f32).sin())
            .collect();
        let mut out = Vec::new();
        r.push_slice(&input, |s| out.push(s));

        let steady = &out[128..out.len() - 128];
        let in_rms = 0.8 / 2.0f64.sqrt();
        let out_rms =
            (steady.iter().map(|&x| (x * x) as f64).sum::<f64>() / steady.len() as f64).sqrt();
        let rej_db = 20.0 * (in_rms / out_rms.max(1e-9)).log10();
        assert!(
            rej_db > 35.0,
            "Expected >35 dB stopband rejection at 38 kHz (96k->48k), got {rej_db:.1} dB"
        );
    }
}
