#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod ab_test;
mod audio;
mod config;
mod df_ffi;
mod dsp;
mod i18n;
mod logger;
mod resampler;
mod tray;
mod ui;
mod wasapi_ll;

use std::f32::consts::PI;
use std::time::Instant;

use eframe::egui;

use crate::audio::{is_vbcable_primary_input, list_wasapi_devices, AudioController};
use crate::config::AppConfig;
use crate::dsp::{rms_db, VoiceCleanDsp, FRAME_SIZE, SAMPLE_RATE};
use crate::tray::SingleInstanceGuard;
use crate::ui::VoiceCleanApp;

const ICON_64_RGBA: &[u8] = include_bytes!("../assets/icon_64.rgba");

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
extern "system" {
    fn AttachConsole(dw_process_id: u32) -> i32;
}

#[cfg(target_os = "windows")]
const ATTACH_PARENT_PROCESS: u32 = 0xFFFF_FFFF;

fn run_self_check() -> i32 {
    #[cfg(target_os = "windows")]
    unsafe {
        AttachConsole(ATTACH_PARENT_PROCESS);
    }

    logger::init();
    logger::install_panic_hook();

    println!(
        "=== VoiceClean v{} Native Self-Check ===",
        env!("CARGO_PKG_VERSION")
    );
    if let Some(log_path) = logger::log_file_path() {
        println!("Log file: {}", log_path.display());
    }

    let cfg = AppConfig::default();
    let mut dsp = match VoiceCleanDsp::new(&cfg) {
        Ok(d) => d,
        Err(e) => {
            logger::error(&format!("Self-check DeepFilterNet3 load failed: {e}"));
            eprintln!("ERROR loading DeepFilterNet3: {e}");
            return 1;
        }
    };

    let devs = list_wasapi_devices();
    println!(
        "WASAPI devices -> inputs: {}, outputs: {}, VB-Cable: {}",
        devs.inputs.len(),
        devs.outputs.len(),
        if devs.has_vbcable { "YES" } else { "NO" }
    );
    for d in &devs.inputs {
        println!(
            "  [IN ] {}{}",
            d.name,
            if d.is_default { " [DEFAULT]" } else { "" }
        );
    }
    if let Some(lat) = devs.vbcable_latency_samples {
        println!(
            "VB-Cable registry latency: {} samples (~{:.1} ms @ 48 kHz)",
            lat,
            lat as f32 / 48.0
        );
    }

    // Probe IAudioClient3 shared-mode minimum engine periods
    match wasapi_ll::probe_device_period(true, None) {
        Ok((sr, min_p, def_p)) => {
            println!(
                "IAudioClient3 [default IN ]: {} Hz | min={} frames ({:.2} ms) | default={} frames ({:.2} ms)",
                sr,
                min_p,
                min_p as f32 * 1000.0 / sr as f32,
                def_p,
                def_p as f32 * 1000.0 / sr as f32
            );
        }
        Err(e) => println!("IAudioClient3 [default IN ]: unavailable ({e})"),
    }
    let vb_out_name = devs
        .outputs
        .iter()
        .find(|d| is_vbcable_primary_input(&d.name))
        .or_else(|| devs.outputs.iter().find(|d| d.is_vbcable))
        .map(|d| d.name.as_str());
    let out_label = if vb_out_name.is_some() {
        "VB-Cable OUT"
    } else {
        "default OUT "
    };
    match wasapi_ll::probe_device_period(false, vb_out_name) {
        Ok((sr, min_p, def_p)) => {
            println!(
                "IAudioClient3 [{out_label}]: {} Hz | min={} frames ({:.2} ms) | default={} frames ({:.2} ms)",
                sr,
                min_p,
                min_p as f32 * 1000.0 / sr as f32,
                def_p,
                def_p as f32 * 1000.0 / sr as f32
            );
        }
        Err(e) => println!("IAudioClient3 [{out_label}]: unavailable ({e})"),
    }

    // Run 100 synthetic 10 ms frames (1 second) and verify attenuation + speed
    let n_frames = 100;
    let total = n_frames * FRAME_SIZE;
    let mut input = vec![0.0f32; total];
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    for (i, sample) in input.iter_mut().enumerate() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((state >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;
        let t = i as f32 / SAMPLE_RATE as f32;
        *sample = 0.05 * u + 0.03 * (2.0 * PI * 50.0 * t).sin();
    }

    let mut output = vec![0.0f32; total];
    let t0 = Instant::now();
    for f in 0..n_frames {
        let sl = f * FRAME_SIZE..(f + 1) * FRAME_SIZE;
        dsp.process_frame(&input[sl.clone()], &mut output[sl]);
    }
    let avg_ms = (t0.elapsed().as_secs_f64() * 1000.0) / n_frames as f64;
    let atten_db = rms_db(&input[20 * FRAME_SIZE..]) - rms_db(&output[20 * FRAME_SIZE..]);

    let bench_line = format!(
        "DSP Benchmark (100 frames): atten={:.1} dB | avg={:.3} ms/10ms | RTF={:.3}",
        atten_db,
        avg_ms,
        avg_ms / 10.0
    );
    println!("{bench_line}");
    logger::info(&format!("Self-check: {bench_line}"));

    if atten_db < 10.0 || avg_ms >= 2.0 {
        logger::error("Self-check FAILED");
        eprintln!("SELF-CHECK FAILED");
        return 1;
    }

    logger::info("Self-check OK");
    println!("SELF-CHECK OK");
    0
}

fn main() -> eframe::Result<()> {
    if std::env::args().any(|a| a == "--self-check") {
        let code = run_self_check();
        std::process::exit(code);
    }

    logger::init();
    logger::install_panic_hook();

    let Some(_instance_guard) = SingleInstanceGuard::acquire() else {
        return Ok(());
    };

    let cfg = AppConfig::load();
    let audio = match AudioController::start(cfg.clone()) {
        Ok(a) => a,
        Err(e) => {
            logger::error(&format!("Failed to start AudioController: {e}"));
            panic!("Failed to start audio engine: {e}");
        }
    };

    let app_icon = egui::IconData {
        rgba: ICON_64_RGBA.to_vec(),
        width: 64,
        height: 64,
    };

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("VoiceClean")
            .with_icon(std::sync::Arc::new(app_icon))
            .with_inner_size([490.0, 690.0])
            .with_min_inner_size([440.0, 480.0])
            .with_max_inner_size([680.0, 960.0])
            .with_resizable(true),
        ..Default::default()
    };

    eframe::run_native(
        "VoiceClean",
        native_options,
        Box::new(move |cc| Ok(Box::new(VoiceCleanApp::new(cc, cfg, audio)))),
    )
}
