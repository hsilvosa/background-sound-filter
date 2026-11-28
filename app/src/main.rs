#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio;
mod config;
mod df_ffi;
mod dsp;
mod tray;
mod ui;

use std::f32::consts::PI;
use std::time::Instant;

use eframe::egui;

use crate::audio::{list_wasapi_devices, AudioController};
use crate::config::AppConfig;
use crate::dsp::{rms_db, VoiceCleanDsp, FRAME_SIZE, SAMPLE_RATE};
use crate::ui::VoiceCleanApp;

const ICON_64_RGBA: &[u8] = include_bytes!("../assets/icon_64.rgba");

#[link(name = "kernel32")]
extern "system" {
    fn AttachConsole(dw_process_id: u32) -> i32;
}

const ATTACH_PARENT_PROCESS: u32 = 0xFFFF_FFFF;

fn run_self_check() -> i32 {
    unsafe {
        AttachConsole(ATTACH_PARENT_PROCESS);
    }

    println!("=== VoiceClean Native Self-Check ===");
    let cfg = AppConfig::default();
    let mut dsp = match VoiceCleanDsp::new(&cfg) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("ERROR cargando DeepFilterNet3: {e}");
            return 1;
        }
    };

    let devs = list_wasapi_devices();
    println!(
        "WASAPI dispositivos -> entradas: {}, salidas: {}, VB-Cable: {}",
        devs.inputs.len(),
        devs.outputs.len(),
        if devs.has_vbcable { "SI" } else { "NO" }
    );
    for d in &devs.inputs {
        println!(
            "  [IN ] {}{}",
            d.name,
            if d.is_default { " [DEFAULT]" } else { "" }
        );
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

    println!(
        "DSP Benchmark (100 frames): atenuacion={:.1} dB | avg={:.3} ms/10ms | RTF={:.3}",
        atten_db,
        avg_ms,
        avg_ms / 10.0
    );

    if atten_db < 10.0 || avg_ms >= 2.0 {
        eprintln!("SELF-CHECK FAILED");
        return 1;
    }

    println!("SELF-CHECK OK");
    0
}

fn main() -> eframe::Result<()> {
    if std::env::args().any(|a| a == "--self-check") {
        let code = run_self_check();
        std::process::exit(code);
    }

    let cfg = AppConfig::load();
    let audio = AudioController::start(cfg.clone()).expect("No se pudo iniciar motor de audio");

    let app_icon = egui::IconData {
        rgba: ICON_64_RGBA.to_vec(),
        width: 64,
        height: 64,
    };

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("VoiceClean")
            .with_icon(std::sync::Arc::new(app_icon))
            .with_inner_size([460.0, 640.0])
            .with_min_inner_size([440.0, 590.0])
            .with_resizable(false),
        ..Default::default()
    };

    eframe::run_native(
        "VoiceClean",
        native_options,
        Box::new(move |cc| Ok(Box::new(VoiceCleanApp::new(cc, cfg, audio)))),
    )
}
