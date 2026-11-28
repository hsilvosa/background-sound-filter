"""Tests for DeepFilterEngine, VoiceCleanPipeline, and WAV processing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from voiceclean.audio_io import process_wav_file, read_wav_float32, write_wav_pcm16
from voiceclean.df_engine import DeepFilterEngine
from voiceclean.dpdfnet_engine import DPDFNetEngine
from voiceclean.eq import TONE_PROFILES, VocalEQ
from voiceclean.leveler import VocalLeveler
from voiceclean.neural_studio import LavaSRStudioEngine, StreamingNeuralStudio
from voiceclean.pipeline import FRAME_SIZE, PRESETS, SAMPLE_RATE, VoiceCleanPipeline
from voiceclean.studio import STUDIO_MODES


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-18))


def _make_synthetic_test_signal(rng: np.random.Generator) -> tuple[np.ndarray, slice, slice]:
    """Generate 3 s of 48 kHz mono: 1.0s noise-only + 1.5s speech-like + 0.5s noise-only."""
    t = np.arange(SAMPLE_RATE * 3, dtype=np.float32) / float(SAMPLE_RATE)

    # Background noise: broadband hiss + 50 Hz hum + occasional keyboard-like clicks
    noise = (
        0.045 * rng.standard_normal(len(t), dtype=np.float32)
        + 0.03 * np.sin(2.0 * np.pi * 50.0 * t).astype(np.float32)
    )
    for click_sec in (0.3, 0.7, 2.75):
        idx = int(click_sec * SAMPLE_RATE)
        decay = np.exp(-np.arange(480, dtype=np.float32) / 60.0)
        noise[idx : idx + 480] += 0.25 * decay * rng.standard_normal(480, dtype=np.float32)

    # Synthetic speech-like harmonic burst between 1.0s and 2.5s
    speech_slice = slice(SAMPLE_RATE * 1, int(SAMPLE_RATE * 2.5))
    t_sp = t[speech_slice] - 1.0
    f0 = 135.0 + 15.0 * np.sin(2.0 * np.pi * 2.0 * t_sp)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(SAMPLE_RATE)
    env = 0.22 * (0.65 + 0.35 * np.sin(2.0 * np.pi * 3.5 * t_sp))
    speech = env * (
        0.65 * np.sin(phase)
        + 0.25 * np.sin(2.0 * phase)
        + 0.12 * np.sin(3.0 * phase)
    )

    mixed = noise.copy()
    mixed[speech_slice] += speech.astype(np.float32)
    # Use tail of first noise segment after DeepFilter warm-up
    noise_eval_slice = slice(int(SAMPLE_RATE * 0.4), int(SAMPLE_RATE * 0.95))
    return mixed.astype(np.float32), noise_eval_slice, speech_slice


def test_deepfilter_engine_lifecycle_and_params() -> None:
    with DeepFilterEngine(atten_lim_db=50.0, post_filter_beta=0.02) as engine:
        assert engine.frame_length == FRAME_SIZE
        assert engine.sample_rate == SAMPLE_RATE

        frame = np.zeros(FRAME_SIZE, dtype=np.float32)
        out, lsnr = engine.process_frame(frame)
        assert out.shape == (FRAME_SIZE,)
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out))
        assert isinstance(lsnr, float)

        engine.set_atten_lim(35.0)
        engine.set_post_filter_beta(0.0)
        out2, _ = engine.process_frame(frame)
        assert out2.shape == (FRAME_SIZE,)

        with pytest.raises(ValueError):
            engine.process_frame(np.zeros(FRAME_SIZE - 1, dtype=np.float32))

    # Idempotent close + closed guard
    engine.close()
    with pytest.raises(RuntimeError):
        engine.process_frame(np.zeros(FRAME_SIZE, dtype=np.float32))


@pytest.mark.parametrize("preset_name", list(PRESETS.keys()))
def test_pipeline_attenuates_noise_preserves_speech_and_is_realtime(preset_name: str) -> None:
    rng = np.random.default_rng(42)
    mixed, noise_slice, speech_slice = _make_synthetic_test_signal(rng)

    with VoiceCleanPipeline(preset=preset_name) as pipe:
        cleaned, stats = pipe.process_buffer(mixed)

    assert cleaned.shape == mixed.shape
    assert np.all(np.isfinite(cleaned))
    assert float(np.max(np.abs(cleaned))) <= 0.999

    noise_in_rms = _rms(mixed[noise_slice])
    noise_out_rms = _rms(cleaned[noise_slice])
    attenuation_db = 20.0 * np.log10(noise_in_rms / max(noise_out_rms, 1e-9))

    speech_out_rms = _rms(cleaned[speech_slice])

    print(
        f"\n[{preset_name}] noise_atten={attenuation_db:.1f} dB | "
        f"speech_out_rms={speech_out_rms:.4f} | "
        f"avg_ms={stats['avg_ms']:.2f} | rtf={stats['rtf']:.3f}"
    )

    assert attenuation_db > 10.0, f"Expected >10 dB noise reduction, got {attenuation_db:.2f} dB"
    assert speech_out_rms > 0.05, "Speech signal was overly attenuated"
    assert float(stats["avg_ms"]) < 5.0
    assert float(stats["rtf"]) < 0.5


def test_pipeline_bypass_and_queued_controls() -> None:
    rng = np.random.default_rng(7)
    frame = (0.1 * rng.standard_normal(FRAME_SIZE)).astype(np.float32)

    with VoiceCleanPipeline(preset="balanced", bypass=True) as pipe:
        out_bypass, _ = pipe.process_frame(frame)
        np.testing.assert_allclose(out_bypass, frame, atol=1e-6)

        pipe.queue_bypass(False)
        pipe.queue_preset("strong")
        pipe.queue_atten_lim(45.0)
        pipe.queue_soft_gate(False)
        out_clean, metrics = pipe.process_frame(frame)

        snap = pipe.get_state_snapshot()
        assert snap["bypass"] is False
        assert snap["preset"] == "strong"
        assert snap["atten_lim_db"] == 45.0
        assert snap["soft_gate"] is False
        assert out_clean.shape == (FRAME_SIZE,)
        assert metrics.gate_gain == 1.0


def test_wav_roundtrip_and_process_wav_file(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    src_audio, noise_slice, _ = _make_synthetic_test_signal(rng)
    in_wav = tmp_path / "input.wav"
    out_wav = tmp_path / "output.wav"

    write_wav_pcm16(in_wav, src_audio, SAMPLE_RATE)
    loaded, sr = read_wav_float32(in_wav)
    assert sr == SAMPLE_RATE
    assert loaded.shape == src_audio.shape
    np.testing.assert_allclose(loaded, src_audio, atol=1e-4)

    dst, stats = process_wav_file(in_wav, out_wav, preset="balanced")
    assert dst == out_wav
    assert out_wav.exists()
    cleaned_loaded, out_sr = read_wav_float32(out_wav)
    assert out_sr == SAMPLE_RATE
    assert cleaned_loaded.shape == src_audio.shape
    assert _rms(cleaned_loaded[noise_slice]) < _rms(loaded[noise_slice]) * 0.3
    assert float(stats["rtf"]) < 0.5


@pytest.mark.parametrize("preset_name", list(PRESETS.keys()))
def test_pipeline_preserves_frame_boundary_continuity(preset_name: str) -> None:
    """Ensure 480-sample processing introduces no periodic clicks/tears at boundaries."""
    t = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / float(SAMPLE_RATE)
    f0 = 150.0 + 20.0 * np.sin(2.0 * np.pi * 2.0 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(SAMPLE_RATE)
    speech = (
        0.25 * (0.7 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.1 * np.sin(3.0 * phase))
    ).astype(np.float32)

    with VoiceCleanPipeline(preset=preset_name) as pipe:
        cleaned, _ = pipe.process_buffer(speech)

    steady = cleaned[FRAME_SIZE * 10 :].astype(np.float64)
    boundary_diff = float(np.mean(np.abs(steady[FRAME_SIZE::FRAME_SIZE] - steady[FRAME_SIZE - 1 : -1 : FRAME_SIZE])))
    inner_diff = float(np.mean(np.abs(steady[FRAME_SIZE // 2 :: FRAME_SIZE] - steady[FRAME_SIZE // 2 - 1 : -1 : FRAME_SIZE])))
    ratio = boundary_diff / (inner_diff + 1e-12)
    assert ratio < 1.5, f"Frame boundary discontinuity too high for {preset_name}: {ratio:.2f}x"


def _sine_wave(freq_hz: float, duration_s: float = 0.5, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(SAMPLE_RATE * duration_s), dtype=np.float32) / float(SAMPLE_RATE)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _run_eq_frames(eq: VocalEQ, x: np.ndarray, use_hpf: bool = False) -> np.ndarray:
    out = np.empty_like(x)
    for start in range(0, len(x), FRAME_SIZE):
        blk = x[start : start + FRAME_SIZE]
        out[start : start + FRAME_SIZE] = eq.process_hpf(blk) if use_hpf else eq.process_eq(blk)
    return out


def test_vocal_eq_frequency_responses() -> None:
    # 1. Flat profile EQ stage is transparent on 1 kHz sine
    eq_flat = VocalEQ(profile="flat")
    s1k = _sine_wave(1000.0)
    out_flat = _run_eq_frames(eq_flat, s1k, use_hpf=False)
    assert abs(_rms(out_flat[4800:]) / _rms(s1k[4800:]) - 1.0) < 0.01

    # 2. HPF at 95 Hz attenuates 40 Hz > 8 dB while preserving 1000 Hz (< 0.5 dB loss)
    eq_hpf = VocalEQ(profile="clear")
    s40 = _sine_wave(40.0)
    out_40 = _run_eq_frames(eq_hpf, s40, use_hpf=True)
    atten_40_db = 20.0 * np.log10(_rms(s40[4800:]) / max(_rms(out_40[4800:]), 1e-9))
    assert atten_40_db > 8.0, f"Expected >8 dB 40 Hz HPF attenuation, got {atten_40_db:.2f} dB"

    eq_hpf.reset()
    out_1k_hpf = _run_eq_frames(eq_hpf, s1k, use_hpf=True)
    loss_1k_db = 20.0 * np.log10(_rms(s1k[4800:]) / max(_rms(out_1k_hpf[4800:]), 1e-9))
    assert abs(loss_1k_db) < 0.5

    # 3. Warmth +4 dB low-shelf (fc=160 Hz): ~half-gain (+2.0 dB) at 150 Hz, >3 dB at 100 Hz
    eq_warm = VocalEQ(profile="flat")
    eq_warm.set_warmth_db(4.0)
    s150 = _sine_wave(150.0)
    out_150 = _run_eq_frames(eq_warm, s150)
    boost_150_db = 20.0 * np.log10(_rms(out_150[4800:]) / _rms(s150[4800:]))
    assert boost_150_db > 1.8, f"Expected >1.8 dB at 150 Hz shelf corner, got {boost_150_db:.2f} dB"

    eq_warm.reset()
    s100 = _sine_wave(100.0)
    out_100 = _run_eq_frames(eq_warm, s100)
    boost_100_db = 20.0 * np.log10(_rms(out_100[4800:]) / _rms(s100[4800:]))
    assert boost_100_db > 3.0, f"Expected >3.0 dB at 100 Hz shelf passband, got {boost_100_db:.2f} dB"

    # 4. Mud cut -4 dB attenuates 350 Hz > 2.5 dB
    eq_mud = VocalEQ(profile="flat")
    eq_mud.set_mud_cut_db(-4.0)
    s350 = _sine_wave(350.0)
    out_350 = _run_eq_frames(eq_mud, s350)
    cut_350_db = 20.0 * np.log10(_rms(s350[4800:]) / _rms(out_350[4800:]))
    assert cut_350_db > 2.5, f"Expected >2.5 dB mud cut, got {cut_350_db:.2f} dB"

    # 5. Clarity +4 dB boosts 4000 Hz > 2.5 dB
    eq_clar = VocalEQ(profile="flat")
    eq_clar.set_clarity_db(4.0)
    s4k = _sine_wave(4000.0)
    out_4k = _run_eq_frames(eq_clar, s4k)
    boost_4k_db = 20.0 * np.log10(_rms(out_4k[4800:]) / _rms(s4k[4800:]))
    assert boost_4k_db > 2.5, f"Expected >2.5 dB clarity boost, got {boost_4k_db:.2f} dB"

    # 6. Disabled EQ returns exact input
    eq_clar.set_enabled(False)
    np.testing.assert_array_equal(eq_clar.process_eq(s4k[:FRAME_SIZE]), s4k[:FRAME_SIZE])


@pytest.mark.parametrize("tone_name", [t for t in TONE_PROFILES if t != "flat"])
def test_pipeline_with_tone_profiles_and_queued_eq(tone_name: str) -> None:
    t = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / float(SAMPLE_RATE)
    f0 = 145.0 + 18.0 * np.sin(2.0 * np.pi * 2.0 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(SAMPLE_RATE)
    speech = (
        0.22 * (0.7 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.1 * np.sin(3.0 * phase))
    ).astype(np.float32)

    with VoiceCleanPipeline(preset="balanced", tone=tone_name) as pipe:
        cleaned, stats = pipe.process_buffer(speech)
        steady = cleaned[FRAME_SIZE * 10 :].astype(np.float64)
        b_diff = float(np.mean(np.abs(steady[FRAME_SIZE::FRAME_SIZE] - steady[FRAME_SIZE - 1 : -1 : FRAME_SIZE])))
        i_diff = float(np.mean(np.abs(steady[FRAME_SIZE // 2 :: FRAME_SIZE] - steady[FRAME_SIZE // 2 - 1 : -1 : FRAME_SIZE])))
        assert b_diff / (i_diff + 1e-12) < 1.5
        assert float(stats["avg_ms"]) < 5.0

        pipe.queue_tone("podcast")
        pipe.queue_warmth_db(3.0)
        pipe.queue_clarity_db(2.5)
        pipe.queue_eq_enabled(False)
        pipe.process_frame(speech[:FRAME_SIZE])
        snap = pipe.get_state_snapshot()
        assert snap["tone"] == "custom"
        assert snap["warmth_db"] == 3.0
        assert snap["clarity_db"] == 2.5
        assert snap["eq_enabled"] is False


def test_neural_studio_engine_and_streaming() -> None:
    engine = LavaSRStudioEngine(prefer_gpu=True)
    assert engine.active_provider in ("DmlExecutionProvider", "CPUExecutionProvider")
    print(f"\n[LavaSR] provider={engine.active_provider}")

    t = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / float(SAMPLE_RATE)
    f0 = 140.0 + 16.0 * np.sin(2.0 * np.pi * 2.0 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(SAMPLE_RATE)
    speech = (
        0.08 * (0.65 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.1 * np.sin(3.0 * phase))
    ).astype(np.float32)

    # 1. 'off' is exact passthrough
    out_off, _ = engine.process_buffer(speech, mode="off")
    np.testing.assert_array_equal(out_off, speech)

    # 2. 'neural' and 'neural-full' preserve length, stay finite & bounded, and run < 0.25 RTF
    for mode in ("neural", "neural-full"):
        assert mode in STUDIO_MODES
        enhanced, stats = engine.process_buffer(speech, mode=mode)
        assert enhanced.shape == speech.shape
        assert np.all(np.isfinite(enhanced))
        assert float(np.max(np.abs(enhanced))) <= 0.999
        assert float(stats["rtf"]) < 0.25, f"RTF too high for {mode}: {stats['rtf']}"
        print(
            f"[LavaSR {mode}] avg_chunk={stats['avg_chunk_ms']:.2f} ms/120ms | "
            f"rtf={stats['rtf']:.3f}"
        )

    # 3. StreamingNeuralStudio emits smooth 480-sample chunks
    streamer = StreamingNeuralStudio(engine, mode="neural")
    collected: list[np.ndarray] = []
    for start in range(0, len(speech), FRAME_SIZE):
        collected.extend(streamer.push_frame(speech[start : start + FRAME_SIZE]))
    assert len(collected) > 0
    assert all(f.shape == (FRAME_SIZE,) and np.all(np.isfinite(f)) for f in collected)


def test_vocal_leveler_boosts_quiet_speech_without_noise_pumping() -> None:
    rng = np.random.default_rng(11)
    t = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / float(SAMPLE_RATE)
    f0 = 140.0 + 14.0 * np.sin(2.0 * np.pi * 2.0 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(SAMPLE_RATE)
    quiet_speech = (0.056 * np.sin(phase)).astype(np.float32)  # ~ -28 dBFS

    lvl = VocalLeveler(target_rms_db=-18.0, max_gain_db=12.0, enabled=True)
    out = lvl.process_buffer(quiet_speech)
    in_db = 20.0 * np.log10(_rms(quiet_speech[SAMPLE_RATE:]))
    out_db = 20.0 * np.log10(_rms(out[SAMPLE_RATE:]))
    assert out_db - in_db >= 6.0, f"Expected >= +6 dB leveler boost, got {out_db - in_db:.2f} dB"
    assert float(np.max(np.abs(out))) <= 0.999

    s64 = out[FRAME_SIZE * 10 :].astype(np.float64)
    b_diff = float(np.mean(np.abs(s64[FRAME_SIZE::FRAME_SIZE] - s64[FRAME_SIZE - 1 : -1 : FRAME_SIZE])))
    i_diff = float(np.mean(np.abs(s64[FRAME_SIZE // 2 :: FRAME_SIZE] - s64[FRAME_SIZE // 2 - 1 : -1 : FRAME_SIZE])))
    assert b_diff / (i_diff + 1e-12) < 1.5

    # Extended silence (-65 dBFS) must not be boosted
    lvl.reset()
    quiet_noise = (0.00056 * rng.standard_normal(SAMPLE_RATE)).astype(np.float32)
    out_noise = lvl.process_buffer(quiet_noise)
    assert abs(20.0 * np.log10(_rms(out_noise) / _rms(quiet_noise))) < 0.5


def test_dpdfnet8_hr_denoises_preserves_speech_and_is_realtime() -> None:
    rng = np.random.default_rng(77)
    mixed, noise_slice, speech_slice = _make_synthetic_test_signal(rng)

    with DPDFNetEngine(model_name="dpdfnet8_48khz_hr", prefer_gpu=False, intra_op_threads=4) as eng:
        cleaned, stats = eng.process_buffer(mixed)

    assert cleaned.shape == mixed.shape
    assert np.all(np.isfinite(cleaned))

    atten_db = 20.0 * np.log10(_rms(mixed[noise_slice]) / max(_rms(cleaned[noise_slice]), 1e-9))
    speech_out_rms = _rms(cleaned[speech_slice])

    s64 = cleaned[speech_slice].astype(np.float64)
    b_diff = float(np.mean(np.abs(s64[FRAME_SIZE::FRAME_SIZE] - s64[FRAME_SIZE - 1 : -1 : FRAME_SIZE])))
    i_diff = float(np.mean(np.abs(s64[FRAME_SIZE // 2 :: FRAME_SIZE] - s64[FRAME_SIZE // 2 - 1 : -1 : FRAME_SIZE])))
    ratio = b_diff / (i_diff + 1e-12)

    print(
        f"\n[DPDFNet8 HR] atten={atten_db:.1f} dB | speech_rms={speech_out_rms:.4f} | "
        f"b480/in={ratio:.2f}x | avg_ms={stats['avg_ms']:.2f} | rtf={stats['rtf']:.3f}"
    )

    assert atten_db > 10.0
    assert speech_out_rms > 0.05
    assert ratio < 1.5
    assert float(stats["avg_ms"]) < 10.0
