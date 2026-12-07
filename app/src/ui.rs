//! Native bilingual (EN/ES) resizable egui dark-mode control panel for VoiceClean.

use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, Vec2, ViewportCommand,
};

use crate::ab_test::{AbState, AB_MAX_SECONDS};
use crate::audio::{is_vbcable_output_name, list_wasapi_devices, AudioController, DeviceList};
use crate::config::{set_autostart_enabled, AppConfig, HotkeySpec, SuppressionPreset};
use crate::i18n::{strings, UiLanguage};
use crate::logger;
use crate::tray::{find_app_hwnd, HotkeyStatus, TrayCommand, TrayController};

const VBCABLE_URL: &str = "https://vb-audio.com/Cable/";
const DF3_ALGO_LATENCY_MS: f32 = 30.0;

const BG_CANVAS: Color32 = Color32::from_rgb(13, 17, 23);
const BG_CARD: Color32 = Color32::from_rgb(21, 28, 40);
const BG_FOOTER: Color32 = Color32::from_rgb(16, 22, 32);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(35, 48, 68);
const TEXT_MUTED: Color32 = Color32::from_rgb(140, 155, 178);
const ACCENT_CYAN: Color32 = Color32::from_rgb(34, 211, 238);
const ACCENT_BLUE: Color32 = Color32::from_rgb(14, 165, 233);
const ACCENT_EMERALD: Color32 = Color32::from_rgb(16, 185, 129);
const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
const ACCENT_RED: Color32 = Color32::from_rgb(239, 68, 68);

pub struct VoiceCleanApp {
    cfg: AppConfig,
    shared_cfg: Arc<Mutex<AppConfig>>,
    audio: AudioController,
    tray: Option<TrayController>,
    devices: DeviceList,
    visible: Arc<AtomicBool>,
    allow_exit: Arc<AtomicBool>,
    hwnd: Arc<AtomicIsize>,
    notice: Option<String>,
    in_peak_db: f32,
    out_peak_db: f32,
    last_ui_tick: Instant,
}

impl VoiceCleanApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        cfg: AppConfig,
        audio: AudioController,
    ) -> Self {
        apply_dark_theme(&cc.egui_ctx);
        let devices = list_wasapi_devices();
        let shared_cfg = Arc::new(Mutex::new(cfg.clone()));
        let visible_flag = !cfg.start_minimized;
        let visible = Arc::new(AtomicBool::new(visible_flag));
        let allow_exit = Arc::new(AtomicBool::new(false));
        let hwnd = Arc::new(AtomicIsize::new(find_app_hwnd()));

        let tray = match TrayController::new(
            cc.egui_ctx.clone(),
            Arc::clone(&shared_cfg),
            audio.control_handle(),
            Arc::clone(&visible),
            Arc::clone(&allow_exit),
            Arc::clone(&hwnd),
            cfg.clone(),
        ) {
            Ok(t) => Some(t),
            Err(e) => {
                logger::warn(&format!("System tray disabled: {e}"));
                None
            }
        };

        if !visible_flag {
            cc.egui_ctx
                .send_viewport_cmd(ViewportCommand::Visible(false));
        }

        Self {
            cfg,
            shared_cfg,
            audio,
            tray,
            devices,
            visible,
            allow_exit,
            hwnd,
            notice: None,
            in_peak_db: -90.0,
            out_peak_db: -90.0,
            last_ui_tick: Instant::now(),
        }
    }

    fn set_visible(&mut self, ctx: &egui::Context, show: bool) {
        self.visible.store(show, Ordering::SeqCst);
        ctx.send_viewport_cmd(ViewportCommand::Visible(show));
        if show {
            ctx.send_viewport_cmd(ViewportCommand::Focus);
            ctx.request_repaint();
        }
    }

    fn sync_shared_cfg(&self) {
        if let Ok(mut guard) = self.shared_cfg.lock() {
            *guard = self.cfg.clone();
        }
    }

    fn sync_tray(&self) {
        if let Some(ref tray) = self.tray {
            tray.sync(&self.cfg);
        }
    }

    fn apply_dsp_change(&mut self) {
        self.cfg.clamp_all();
        self.sync_shared_cfg();
        self.audio.update_dsp_config(self.cfg.clone());
        self.sync_tray();
        self.cfg.save();
    }

    fn apply_tray_and_save(&mut self) {
        self.cfg.clamp_all();
        self.sync_shared_cfg();
        self.sync_tray();
        self.cfg.save();
    }

    fn handle_tray_events(&mut self, ctx: &egui::Context) -> bool {
        let cmds: Vec<TrayCommand> = self
            .tray
            .as_ref()
            .map(|t| t.rx.try_iter().collect())
            .unwrap_or_default();

        for cmd in cmds {
            match cmd {
                TrayCommand::SyncVisible(show) => {
                    self.set_visible(ctx, show);
                }
                TrayCommand::ConfigChanged => {
                    if let Ok(guard) = self.shared_cfg.lock() {
                        self.cfg = guard.clone();
                    }
                    self.sync_tray();
                }
                TrayCommand::Quit => {
                    self.allow_exit.store(true, Ordering::SeqCst);
                    self.tray = None;
                    self.audio.request_shutdown();
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                    return true;
                }
            }
        }
        false
    }
}

impl eframe::App for VoiceCleanApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.hwnd.load(Ordering::Relaxed) == 0 {
            let h = find_app_hwnd();
            if h != 0 {
                self.hwnd.store(h, Ordering::SeqCst);
            }
        }

        if self.handle_tray_events(ctx) || self.allow_exit.load(Ordering::SeqCst) {
            self.tray = None;
            self.audio.request_shutdown();
            ctx.send_viewport_cmd(ViewportCommand::Close);
            return;
        }

        if ctx.input(|i| i.viewport().close_requested()) {
            if !self.allow_exit.load(Ordering::SeqCst) {
                ctx.send_viewport_cmd(ViewportCommand::CancelClose);
                self.set_visible(ctx, false);
                return;
            }
            self.tray = None;
            self.audio.request_shutdown();
            return;
        }

        if !self.visible.load(Ordering::Relaxed) {
            // Stop UI rendering while hidden in the system tray.
            return;
        }

        ctx.request_repaint_after(Duration::from_millis(45));
        let snap = self.audio.telemetry.snapshot();
        let ab_snap = self.audio.ab.snapshot();
        let lang = self.cfg.effective_language();
        let s = strings(lang);
        let hk_status = self
            .tray
            .as_ref()
            .map(|t| t.hotkey_status())
            .unwrap_or(HotkeyStatus {
                bypass_ok: true,
                mute_ok: true,
            });

        let now = Instant::now();
        let dt = now.duration_since(self.last_ui_tick).as_secs_f32().min(0.2);
        self.last_ui_tick = now;

        let decay = 18.0 * dt;
        self.in_peak_db = (self.in_peak_db - decay).max(snap.in_rms_db).max(-90.0);
        self.out_peak_db = (self.out_peak_db - decay).max(snap.out_rms_db).max(-90.0);

        // --- Pinned Bottom Footer ---
        egui::TopBottomPanel::bottom("voiceclean_footer")
            .frame(
                egui::Frame::default()
                    .fill(BG_FOOTER)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(14, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let mut auto = self.cfg.autostart_windows;
                    if ui.checkbox(&mut auto, s.chk_autostart).changed() {
                        match set_autostart_enabled(auto) {
                            Ok(()) => {
                                self.cfg.autostart_windows = auto;
                                self.sync_shared_cfg();
                                self.cfg.save();
                                self.notice = None;
                            }
                            Err(e) => {
                                self.notice = Some(e);
                            }
                        }
                    }

                    if ui
                        .checkbox(&mut self.cfg.start_minimized, s.chk_start_tray)
                        .changed()
                    {
                        self.sync_shared_cfg();
                        self.cfg.save();
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(RichText::new(s.btn_quit).color(Color32::WHITE))
                                    .fill(Color32::from_rgb(127, 29, 29))
                                    .corner_radius(CornerRadius::same(6)),
                            )
                            .clicked()
                        {
                            self.allow_exit.store(true, Ordering::SeqCst);
                            self.tray = None;
                            self.audio.request_shutdown();
                            ctx.send_viewport_cmd(ViewportCommand::Close);
                        }
                        if ui.button(s.btn_hide).clicked() {
                            self.set_visible(ctx, false);
                        }
                        if ui.button(s.btn_log).clicked() {
                            if let Some(log_path) = logger::log_file_path() {
                                if let Err(e) = open::that(&log_path) {
                                    self.notice = Some(format!("Log: {e}"));
                                }
                            }
                        }
                    });
                });

                if let Some(ref err) = self.notice {
                    ui.add_space(2.0);
                    ui.label(RichText::new(err).size(10.5).color(ACCENT_RED));
                }
            });

        // --- Main Central Panel ---
        egui::CentralPanel::default()
            .frame(egui::Frame::default().fill(BG_CANVAS).inner_margin(14.0))
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 9.0);

                // --- Pinned Header ---
                ui.horizontal(|ui| {
                    paint_logo_emblem(ui, self.cfg.bypass, self.cfg.muted);
                    ui.add_space(2.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("VoiceClean")
                                    .size(18.5)
                                    .strong()
                                    .color(Color32::WHITE),
                            );
                            ui.label(
                                RichText::new(concat!("v", env!("CARGO_PKG_VERSION")))
                                    .size(10.0)
                                    .color(Color32::from_rgb(95, 112, 138)),
                            );
                        });
                        ui.label(RichText::new(s.subtitle).size(10.5).color(TEXT_MUTED));
                    });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // Bypass button
                        let (bypass_lbl, bypass_fill, bypass_stroke) = if self.cfg.bypass {
                            (
                                s.btn_bypass_on,
                                Color32::from_rgb(180, 83, 9),
                                Stroke::new(1.0_f32, ACCENT_AMBER),
                            )
                        } else {
                            (
                                s.btn_bypass,
                                Color32::from_rgb(30, 41, 59),
                                Stroke::new(1.0_f32, BORDER_SUBTLE),
                            )
                        };
                        let bypass_resp = ui.add(
                            egui::Button::new(
                                RichText::new(bypass_lbl)
                                    .size(11.5)
                                    .strong()
                                    .color(Color32::WHITE),
                            )
                            .fill(bypass_fill)
                            .stroke(bypass_stroke)
                            .min_size(Vec2::new(66.0, 27.0))
                            .corner_radius(CornerRadius::same(7)),
                        );
                        if bypass_resp.clicked() {
                            self.cfg.bypass = !self.cfg.bypass;
                            self.apply_dsp_change();
                        }
                        if self.cfg.hotkeys_enabled {
                            bypass_resp.on_hover_text(self.cfg.hotkey_bypass.display());
                        }

                        // Mute button
                        let (mute_lbl, mute_fill, mute_stroke) = if self.cfg.muted {
                            (
                                s.btn_muted,
                                Color32::from_rgb(153, 27, 27),
                                Stroke::new(1.0_f32, ACCENT_RED),
                            )
                        } else {
                            (
                                s.btn_mute,
                                Color32::from_rgb(30, 41, 59),
                                Stroke::new(1.0_f32, BORDER_SUBTLE),
                            )
                        };
                        let mute_resp = ui.add(
                            egui::Button::new(
                                RichText::new(mute_lbl)
                                    .size(11.5)
                                    .strong()
                                    .color(Color32::WHITE),
                            )
                            .fill(mute_fill)
                            .stroke(mute_stroke)
                            .min_size(Vec2::new(58.0, 27.0))
                            .corner_radius(CornerRadius::same(7)),
                        );
                        if mute_resp.clicked() {
                            self.cfg.muted = !self.cfg.muted;
                            self.apply_dsp_change();
                        }
                        if self.cfg.hotkeys_enabled {
                            mute_resp.on_hover_text(self.cfg.hotkey_mute.display());
                        }

                        // Language pill toggle (ES | EN)
                        let lang_label = match lang {
                            UiLanguage::Es => "ES",
                            UiLanguage::En => "EN",
                        };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(lang_label)
                                        .size(10.5)
                                        .monospace()
                                        .color(Color32::from_rgb(203, 213, 225)),
                                )
                                .fill(Color32::from_rgb(22, 31, 46))
                                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                .min_size(Vec2::new(30.0, 24.0))
                                .corner_radius(CornerRadius::same(6)),
                            )
                            .on_hover_text("ES / EN")
                            .clicked()
                        {
                            let next = match lang {
                                UiLanguage::Es => UiLanguage::En,
                                UiLanguage::En => UiLanguage::Es,
                            };
                            self.cfg.language = Some(next);
                            self.apply_tray_and_save();
                        }

                        // Status pill
                        let (badge_txt, badge_col) = if self.cfg.muted {
                            (s.status_muted, ACCENT_RED)
                        } else if self.cfg.bypass {
                            (s.status_bypass, ACCENT_AMBER)
                        } else if snap.status_code == 1 {
                            (s.status_active, ACCENT_EMERALD)
                        } else if snap.status_code == 2 {
                            (s.status_no_audio, ACCENT_RED)
                        } else {
                            (s.status_reconnecting, ACCENT_CYAN)
                        };

                        egui::Frame::default()
                            .fill(Color32::from_rgba_unmultiplied(
                                badge_col.r(),
                                badge_col.g(),
                                badge_col.b(),
                                28,
                            ))
                            .stroke(Stroke::new(
                                1.0_f32,
                                Color32::from_rgba_unmultiplied(
                                    badge_col.r(),
                                    badge_col.g(),
                                    badge_col.b(),
                                    95,
                                ),
                            ))
                            .corner_radius(CornerRadius::same(11))
                            .inner_margin(egui::Margin::symmetric(7, 3))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(format!("● {badge_txt}"))
                                        .size(10.0)
                                        .strong()
                                        .color(badge_col),
                                );
                            });
                    });
                });

                ui.add_space(2.0);

                // --- Scrollable Body ---
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(8.0, 9.0);

                        // Live warning if Windows default playback is stuck on CABLE Input
                        if snap.default_output_is_vbcable {
                            warning_banner(ui, s.warn_win_default_vbcable, s.btn_win_sound, || {
                                let _ = open::that("ms-settings:sound");
                            });
                        }

                        // Warning if VB-Cable driver latency buffer is still at high default (> 2048)
                        if self.devices.has_vbcable {
                            if let Some(samples) = self.devices.vbcable_latency_samples {
                                if samples > 2048 {
                                    let approx_ms = ((samples as f32 / 48.0).round()) as u32;
                                    let msg = format!(
                                        "{} ({samples} {} ≈ {approx_ms} ms). {}",
                                        s.warn_vbcable_latency_prefix,
                                        s.warn_vbcable_latency_samples,
                                        s.warn_vbcable_latency_hint
                                    );
                                    warning_banner(ui, &msg, s.btn_vbcable_panel, || {
                                        launch_vbcable_control_panel();
                                    });
                                }
                            }
                        }

                        // --- Live Audio Card ---
                        card_frame().show(ui, |ui| {
                            custom_db_meter(
                                ui,
                                s.meter_mic,
                                snap.in_rms_db,
                                self.in_peak_db,
                                Color32::from_rgb(100, 116, 139),
                                Color32::from_rgb(148, 163, 184),
                            );
                            let (out_lo, out_hi) = if self.cfg.muted {
                                (Color32::from_rgb(127, 29, 29), ACCENT_RED)
                            } else if self.cfg.bypass {
                                (Color32::from_rgb(217, 119, 6), ACCENT_AMBER)
                            } else {
                                (ACCENT_BLUE, ACCENT_CYAN)
                            };
                            custom_db_meter(
                                ui,
                                s.meter_clean,
                                snap.out_rms_db,
                                self.out_peak_db,
                                out_lo,
                                out_hi,
                            );
                            paint_db_scale(ui);

                            // Clean digital gain slider (-12..+18 dB)
                            ui.add_space(2.0);
                            ui.horizontal(|ui| {
                                ui.add_sized(
                                    [58.0, 18.0],
                                    egui::Label::new(
                                        RichText::new(s.clean_gain)
                                            .size(11.5)
                                            .color(Color32::from_rgb(203, 213, 225)),
                                    ),
                                );
                                let slider_w = (ui.available_width() - 122.0).max(110.0);
                                ui.spacing_mut().slider_width = slider_w;
                                let changed = ui
                                    .add(
                                        egui::Slider::new(&mut self.cfg.gain_db, -12.0..=18.0)
                                            .step_by(0.5)
                                            .fixed_decimals(1)
                                            .suffix(" dB"),
                                    )
                                    .changed();
                                if changed {
                                    self.apply_dsp_change();
                                }
                                let is_unity = self.cfg.gain_db.abs() < 0.05;
                                if ui
                                    .add_enabled(!is_unity, egui::Button::new(s.gain_reset).small())
                                    .clicked()
                                {
                                    self.cfg.gain_db = 0.0;
                                    self.apply_dsp_change();
                                }
                            });

                            ui.add_space(2.0);
                            let vb_lat_ms = if is_vbcable_output_name(&snap.active_output_name) {
                                self.devices
                                    .vbcable_latency_samples
                                    .map(|v| v as f32 / 48.0)
                            } else {
                                None
                            };
                            let total_lat_ms = snap.in_period_ms
                                + snap.out_buf_ms
                                + snap.ring_ms
                                + DF3_ALGO_LATENCY_MS
                                + vb_lat_ms.unwrap_or(0.0);

                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(5.0, 4.0);
                                stat_pill(
                                    ui,
                                    &format!("DSP {:.2} ms", snap.avg_proc_ms),
                                    ACCENT_CYAN,
                                );
                                stat_pill(
                                    ui,
                                    &format!("NR {:.1} dB", snap.atten_db),
                                    if self.cfg.bypass || self.cfg.muted {
                                        TEXT_MUTED
                                    } else {
                                        ACCENT_EMERALD
                                    },
                                )
                                .on_hover_text(format!("LSNR {:+.1} dB", snap.lsnr_db));
                                let lat_resp = stat_pill(
                                    ui,
                                    &format!("Lat ~{:.0} ms", total_lat_ms),
                                    if total_lat_ms > 120.0 {
                                        ACCENT_AMBER
                                    } else {
                                        Color32::from_rgb(186, 230, 253)
                                    },
                                );
                                lat_resp.on_hover_ui(|ui| {
                                    ui.label(
                                        RichText::new(s.latency_tooltip_title)
                                            .size(11.5)
                                            .strong(),
                                    );
                                    ui.label(
                                        RichText::new(format!(
                                            "• {}: {:.1} ms (buf {:.1} ms)\n• {}: {:.1} ms\n• {}: {:.1} ms\n• {}: {:.1} ms",
                                            s.latency_tooltip_wasapi_in,
                                            snap.in_period_ms,
                                            snap.in_buf_ms,
                                            s.latency_tooltip_wasapi_out,
                                            snap.out_buf_ms,
                                            s.latency_tooltip_ring,
                                            snap.ring_ms,
                                            s.latency_tooltip_df3,
                                            DF3_ALGO_LATENCY_MS,
                                        ))
                                        .size(10.5)
                                        .monospace(),
                                    );
                                    if let (Some(vb_ms), Some(samples)) =
                                        (vb_lat_ms, self.devices.vbcable_latency_samples)
                                    {
                                        ui.label(
                                            RichText::new(format!(
                                                "• {}: {:.1} ms ({samples} {})",
                                                s.latency_tooltip_vbcable,
                                                vb_ms,
                                                s.warn_vbcable_latency_samples,
                                            ))
                                            .size(10.5)
                                            .monospace()
                                            .color(if samples > 2048 {
                                                ACCENT_AMBER
                                            } else {
                                                TEXT_MUTED
                                            }),
                                        );
                                    }
                                    ui.label(
                                        RichText::new(if snap.using_iac3 {
                                            s.latency_tooltip_mode_iac3
                                        } else {
                                            s.latency_tooltip_mode_cpal
                                        })
                                        .size(10.0)
                                        .color(TEXT_MUTED),
                                    );
                                });
                                stat_pill(
                                    ui,
                                    &format!(
                                        "WASAPI {:.1}/{:.1}ms",
                                        snap.in_period_ms, snap.out_period_ms
                                    ),
                                    if snap.using_iac3 {
                                        ACCENT_EMERALD
                                    } else {
                                        TEXT_MUTED
                                    },
                                );
                                stat_pill(
                                    ui,
                                    &format!("XRUN {}", snap.xruns),
                                    if snap.xruns > 0 {
                                        ACCENT_AMBER
                                    } else {
                                        TEXT_MUTED
                                    },
                                );
                            });

                            let status_line = match snap.status_code {
                                1 => snap.status_detail.clone(),
                                2 => format!("{} ({})", s.status_msg_waiting, snap.status_detail),
                                _ => {
                                    if snap.status_detail == "reconnecting" {
                                        s.status_msg_reconnecting.to_string()
                                    } else {
                                        s.status_msg_starting.to_string()
                                    }
                                }
                            };
                            ui.label(
                                RichText::new(status_line)
                                    .size(10.5)
                                    .color(Color32::from_rgb(110, 125, 148)),
                            );
                        });

                        // --- Presets & Advanced Tuning Card ---
                        card_frame().show(ui, |ui| {
                            ui.label(
                                RichText::new(s.section_presets)
                                    .size(12.5)
                                    .strong()
                                    .color(Color32::WHITE),
                            );

                            ui.columns(3, |cols| {
                                let specs = [
                                    (SuppressionPreset::Natural, s.preset_natural_sub),
                                    (SuppressionPreset::Balanced, s.preset_balanced_sub),
                                    (SuppressionPreset::Strong, s.preset_strong_sub),
                                ];
                                for (idx, (preset, sub)) in specs.into_iter().enumerate() {
                                    let selected = self.cfg.preset == preset && !self.cfg.bypass;
                                    if preset_card_button(
                                        &mut cols[idx],
                                        preset.label(),
                                        sub,
                                        selected,
                                    ) {
                                        self.cfg.apply_preset(preset);
                                        self.cfg.bypass = false;
                                        self.apply_dsp_change();
                                    }
                                }
                            });

                            ui.add_space(2.0);
                            egui::CollapsingHeader::new(
                                RichText::new(s.section_advanced)
                                    .size(12.0)
                                    .color(Color32::from_rgb(203, 213, 225)),
                            )
                            .id_salt("adv_settings_hdr")
                            .default_open(false)
                            .show(ui, |ui| {
                                let mut dsp_changed = false;
                                let mut stream_restart = false;
                                let mut hk_changed = false;

                                dsp_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut self.cfg.atten_lim_db, 10.0..=100.0)
                                            .text(s.slider_atten_lim)
                                            .step_by(1.0),
                                    )
                                    .changed();
                                dsp_changed |= ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.cfg.post_filter_beta,
                                            0.0..=0.06,
                                        )
                                        .text(s.slider_post_filter)
                                        .step_by(0.005),
                                    )
                                    .changed();

                                ui.horizontal(|ui| {
                                    dsp_changed |= ui
                                        .checkbox(&mut self.cfg.hpf_enabled, s.chk_hpf)
                                        .changed();
                                    dsp_changed |= ui
                                        .checkbox(&mut self.cfg.soft_gate_enabled, s.chk_soft_gate)
                                        .changed();
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.small_button(s.btn_reset).clicked() {
                                                let prev_ll = self.cfg.low_latency_wasapi;
                                                self.cfg.reset_advanced_defaults();
                                                dsp_changed = true;
                                                hk_changed = true;
                                                if prev_ll != self.cfg.low_latency_wasapi {
                                                    stream_restart = true;
                                                }
                                            }
                                        },
                                    );
                                });

                                if self.cfg.soft_gate_enabled {
                                    ui.indent("soft_gate_sliders", |ui| {
                                        dsp_changed |= ui
                                            .add(
                                                egui::Slider::new(
                                                    &mut self.cfg.soft_gate_floor_db,
                                                    -40.0..=-6.0,
                                                )
                                                .text(s.slider_gate_floor)
                                                .step_by(1.0),
                                            )
                                            .changed();
                                        dsp_changed |= ui
                                            .add(
                                                egui::Slider::new(
                                                    &mut self.cfg.soft_gate_hold_ms,
                                                    50..=1000,
                                                )
                                                .text(s.slider_gate_hold)
                                                .step_by(10.0),
                                            )
                                            .changed();
                                        dsp_changed |= ui
                                            .add(
                                                egui::Slider::new(
                                                    &mut self.cfg.soft_gate_thresh_db,
                                                    -65.0..=-25.0,
                                                )
                                                .text(s.slider_gate_thresh)
                                                .step_by(1.0),
                                            )
                                            .changed();
                                    });
                                }

                                ui.separator();
                                if ui
                                    .checkbox(
                                        &mut self.cfg.low_latency_wasapi,
                                        s.chk_low_latency_wasapi,
                                    )
                                    .changed()
                                {
                                    stream_restart = true;
                                }
                                ui.label(
                                    RichText::new(s.low_latency_hint)
                                        .size(10.0)
                                        .color(TEXT_MUTED),
                                );

                                ui.separator();
                                hk_changed |= ui
                                    .checkbox(&mut self.cfg.hotkeys_enabled, s.chk_hotkeys)
                                    .changed();

                                if self.cfg.hotkeys_enabled {
                                    egui::Grid::new("hotkeys_grid")
                                        .num_columns(2)
                                        .spacing([8.0, 4.0])
                                        .show(ui, |ui| {
                                            ui.label(
                                                RichText::new(s.hotkey_bypass_lbl)
                                                    .size(11.5)
                                                    .color(TEXT_MUTED),
                                            );
                                            hk_changed |= hotkey_editor_row(
                                                ui,
                                                "hk_bypass",
                                                &mut self.cfg.hotkey_bypass,
                                            );
                                            ui.end_row();

                                            ui.label(
                                                RichText::new(s.hotkey_mute_lbl)
                                                    .size(11.5)
                                                    .color(TEXT_MUTED),
                                            );
                                            hk_changed |= hotkey_editor_row(
                                                ui,
                                                "hk_mute",
                                                &mut self.cfg.hotkey_mute,
                                            );
                                            ui.end_row();
                                        });

                                    let conflict_msg = match (hk_status.bypass_ok, hk_status.mute_ok)
                                    {
                                        (false, false) => Some(s.hotkey_conflict_both),
                                        (false, true) => Some(s.hotkey_conflict_bypass),
                                        (true, false) => Some(s.hotkey_conflict_mute),
                                        (true, true) => None,
                                    };
                                    if let Some(msg) = conflict_msg {
                                        ui.label(
                                            RichText::new(format!("⚠ {msg}"))
                                                .size(10.5)
                                                .color(ACCENT_AMBER),
                                        );
                                    }
                                }

                                if dsp_changed {
                                    self.apply_dsp_change();
                                } else if hk_changed {
                                    self.apply_tray_and_save();
                                }
                                if stream_restart {
                                    self.sync_shared_cfg();
                                    self.cfg.save();
                                    self.audio.update_devices(self.cfg.clone());
                                }
                            });
                        });

                        // --- Collapsible A/B Test (5 s) Card ---
                        card_frame().show(ui, |ui| {
                            egui::CollapsingHeader::new(
                                RichText::new(s.section_ab_test)
                                    .size(12.5)
                                    .strong()
                                    .color(Color32::WHITE),
                            )
                            .id_salt("ab_test_hdr")
                            .default_open(false)
                            .show(ui, |ui| {
                                ui.label(RichText::new(s.ab_note).size(10.5).color(TEXT_MUTED));
                                ui.add_space(3.0);

                                ui.horizontal_wrapped(|ui| {
                                    let is_rec = ab_snap.state == AbState::Recording;
                                    let is_play = ab_snap.state == AbState::Playing;
                                    let has_audio = ab_snap.recorded_samples > 0 && !is_rec;

                                    let rec_btn = if is_rec {
                                        egui::Button::new(
                                            RichText::new(format!("■ {}", s.ab_stop_rec))
                                                .color(Color32::WHITE),
                                        )
                                        .fill(Color32::from_rgb(153, 27, 27))
                                    } else {
                                        egui::Button::new(
                                            RichText::new(format!("● {}", s.ab_record))
                                                .color(Color32::WHITE),
                                        )
                                        .fill(Color32::from_rgb(30, 58, 95))
                                    };
                                    if ui.add(rec_btn).clicked() {
                                        if is_rec {
                                            self.audio.ab.stop_recording();
                                        } else {
                                            self.audio.ab.start_recording();
                                        }
                                    }

                                    if has_audio {
                                        let play_lbl = if is_play {
                                            format!("■ {}", s.ab_stop)
                                        } else {
                                            format!("▶ {}", s.ab_play)
                                        };
                                        if ui.button(play_lbl).clicked() {
                                            if is_play {
                                                self.audio.ab.stop_playback();
                                            } else {
                                                self.audio
                                                    .ab
                                                    .start_playback(self.cfg.monitor_device.as_deref());
                                            }
                                        }

                                        // Instant Original | Clean segmented switch
                                        let orig_sel = !ab_snap.listen_clean;
                                        let clean_sel = ab_snap.listen_clean;
                                        if segmented_toggle_btn(ui, s.ab_original, orig_sel, ACCENT_AMBER) {
                                            self.audio.ab.set_listen_clean(false);
                                        }
                                        if segmented_toggle_btn(ui, s.ab_clean, clean_sel, ACCENT_CYAN) {
                                            self.audio.ab.set_listen_clean(true);
                                        }

                                        if ui.small_button(s.ab_clear).clicked() {
                                            self.audio.ab.clear();
                                        }
                                    }
                                });

                                ui.add_space(2.0);
                                let secs = ab_snap.recorded_secs();
                                let bar_text = match ab_snap.state {
                                    AbState::Idle => s.ab_idle_hint.to_string(),
                                    AbState::Recording => {
                                        format!("{} {secs:.1} / {AB_MAX_SECONDS}.0 s", s.ab_recording)
                                    }
                                    AbState::Ready => format!("{} ({secs:.1} s)", s.ab_ready),
                                    AbState::Playing => {
                                        let mode = if ab_snap.listen_clean {
                                            s.ab_clean
                                        } else {
                                            s.ab_original
                                        };
                                        let cur = ab_snap.playback_pos as f32 / 48_000.0;
                                        format!("{mode} · {cur:.1} / {secs:.1} s")
                                    }
                                };
                                let bar_color = match ab_snap.state {
                                    AbState::Recording => ACCENT_RED,
                                    AbState::Playing => {
                                        if ab_snap.listen_clean {
                                            ACCENT_CYAN
                                        } else {
                                            ACCENT_AMBER
                                        }
                                    }
                                    AbState::Ready => ACCENT_EMERALD,
                                    AbState::Idle => Color32::from_rgb(51, 65, 85),
                                };
                                ui.add(
                                    egui::ProgressBar::new(ab_snap.progress())
                                        .fill(bar_color)
                                        .text(RichText::new(bar_text).size(10.5)),
                                );

                                if let Some(ref err) = ab_snap.last_error {
                                    ui.label(RichText::new(err).size(10.5).color(ACCENT_AMBER));
                                }
                            });
                        });

                        // --- Devices Card ---
                        card_frame().show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(s.section_devices)
                                        .size(12.5)
                                        .strong()
                                        .color(Color32::WHITE),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.small_button(s.btn_refresh).clicked() {
                                            self.devices = list_wasapi_devices();
                                            self.audio.restart_streams();
                                        }
                                    },
                                );
                            });

                            let combo_w = (ui.available_width() - 108.0).max(200.0);
                            let mut dev_changed = false;

                            egui::Grid::new("devices_grid")
                                .num_columns(2)
                                .spacing([10.0, 6.0])
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new(s.lbl_microphone)
                                            .size(12.0)
                                            .color(TEXT_MUTED),
                                    );
                                    let in_label = self
                                        .cfg
                                        .input_device
                                        .as_deref()
                                        .unwrap_or(s.dev_default_wasapi);
                                    egui::ComboBox::from_id_salt("cb_input")
                                        .width(combo_w)
                                        .selected_text(in_label)
                                        .show_ui(ui, |ui| {
                                            if ui
                                                .selectable_label(
                                                    self.cfg.input_device.is_none(),
                                                    s.dev_default_wasapi,
                                                )
                                                .clicked()
                                            {
                                                self.cfg.input_device = None;
                                                dev_changed = true;
                                            }
                                            for d in &self.devices.inputs {
                                                let sel = self.cfg.input_device.as_deref()
                                                    == Some(d.name.as_str());
                                                let txt = if d.is_default {
                                                    format!("{} [DEFAULT]", d.name)
                                                } else {
                                                    d.name.clone()
                                                };
                                                if ui.selectable_label(sel, txt).clicked() {
                                                    self.cfg.input_device = Some(d.name.clone());
                                                    dev_changed = true;
                                                }
                                            }
                                        });
                                    ui.end_row();

                                    ui.label(
                                        RichText::new(s.lbl_virtual_output)
                                            .size(12.0)
                                            .color(TEXT_MUTED),
                                    );
                                    let auto_out_lbl = if self.devices.has_vbcable {
                                        s.dev_auto_vbcable
                                    } else {
                                        s.dev_default_wasapi
                                    };
                                    let out_label =
                                        self.cfg.output_device.as_deref().unwrap_or(auto_out_lbl);
                                    egui::ComboBox::from_id_salt("cb_output")
                                        .width(combo_w)
                                        .selected_text(out_label)
                                        .show_ui(ui, |ui| {
                                            if ui
                                                .selectable_label(
                                                    self.cfg.output_device.is_none(),
                                                    auto_out_lbl,
                                                )
                                                .clicked()
                                            {
                                                self.cfg.output_device = None;
                                                dev_changed = true;
                                            }
                                            for d in &self.devices.outputs {
                                                let sel = self.cfg.output_device.as_deref()
                                                    == Some(d.name.as_str());
                                                let txt = if d.is_vbcable {
                                                    format!("{} [VB-CABLE]", d.name)
                                                } else {
                                                    d.name.clone()
                                                };
                                                if ui.selectable_label(sel, txt).clicked() {
                                                    self.cfg.output_device = Some(d.name.clone());
                                                    dev_changed = true;
                                                }
                                            }
                                        });
                                    ui.end_row();
                                });

                            if self.cfg.input_device.is_none() {
                                ui.label(
                                    RichText::new(s.dev_auto_switch_note)
                                        .size(10.0)
                                        .color(TEXT_MUTED),
                                );
                            }

                            if self.devices.has_vbcable {
                                ui.label(
                                    RichText::new(format!("✓ {}", s.vbcable_active_note))
                                        .size(11.0)
                                        .color(ACCENT_EMERALD),
                                );
                            } else {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(s.vbcable_missing_note)
                                            .size(11.0)
                                            .color(ACCENT_AMBER),
                                    );
                                    if ui.small_button(s.btn_download_vbcable).clicked() {
                                        let _ = open::that(VBCABLE_URL);
                                    }
                                });
                            }

                            dev_changed |= ui
                                .checkbox(&mut self.cfg.monitor_enabled, s.chk_monitor)
                                .changed();

                            if self.cfg.monitor_enabled {
                                let mon_label = self
                                    .cfg
                                    .monitor_device
                                    .as_deref()
                                    .unwrap_or(s.dev_default_headphones);
                                egui::ComboBox::from_label(s.lbl_monitor)
                                    .width((combo_w - 20.0).max(180.0))
                                    .selected_text(mon_label)
                                    .show_ui(ui, |ui| {
                                        if ui
                                            .selectable_label(
                                                self.cfg.monitor_device.is_none(),
                                                s.dev_default_headphones,
                                            )
                                            .clicked()
                                        {
                                            self.cfg.monitor_device = None;
                                            dev_changed = true;
                                        }
                                        for d in &self.devices.outputs {
                                            if d.is_vbcable {
                                                continue;
                                            }
                                            let sel = self.cfg.monitor_device.as_deref()
                                                == Some(d.name.as_str());
                                            if ui.selectable_label(sel, &d.name).clicked() {
                                                self.cfg.monitor_device = Some(d.name.clone());
                                                dev_changed = true;
                                            }
                                        }
                                    });
                            }

                            if dev_changed {
                                self.sync_shared_cfg();
                                self.cfg.save();
                                self.audio.update_devices(self.cfg.clone());
                            }
                        });
                    });
            });
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.tray = None;
        self.audio.stop();
    }
}

fn warning_banner(ui: &mut egui::Ui, text: &str, btn_label: &str, on_click: impl FnOnce()) {
    egui::Frame::default()
        .fill(Color32::from_rgb(55, 36, 12))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(180, 110, 20)))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(egui::Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.add(
                    egui::Label::new(
                        RichText::new(format!("⚠ {text}"))
                            .size(10.5)
                            .color(Color32::from_rgb(253, 224, 71)),
                    )
                    .wrap(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button(btn_label).clicked() {
                        on_click();
                    }
                });
            });
        });
}

fn hotkey_editor_row(ui: &mut egui::Ui, id_prefix: &str, spec: &mut HotkeySpec) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        changed |= ui.toggle_value(&mut spec.ctrl, "Ctrl").changed();
        changed |= ui.toggle_value(&mut spec.alt, "Alt").changed();
        changed |= ui.toggle_value(&mut spec.shift, "Shift").changed();
        egui::ComboBox::from_id_salt(id_prefix)
            .width(56.0)
            .selected_text(&spec.key)
            .show_ui(ui, |ui| {
                for &k in HotkeySpec::available_keys() {
                    if ui.selectable_label(spec.key == k, k).clicked() {
                        spec.key = k.to_string();
                        changed = true;
                    }
                }
            });
    });
    changed
}

fn segmented_toggle_btn(ui: &mut egui::Ui, label: &str, active: bool, accent: Color32) -> bool {
    let fill = if active {
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 55)
    } else {
        Color32::from_rgb(24, 33, 47)
    };
    let stroke = if active {
        Stroke::new(1.2_f32, accent)
    } else {
        Stroke::new(1.0_f32, BORDER_SUBTLE)
    };
    let text_col = if active { Color32::WHITE } else { TEXT_MUTED };
    ui.add(
        egui::Button::new(RichText::new(label).size(11.0).color(text_col))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(6)),
    )
    .clicked()
}

fn card_frame() -> egui::Frame {
    egui::Frame::default()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(11.0)
}

fn stat_pill(ui: &mut egui::Ui, text: &str, color: Color32) -> egui::Response {
    egui::Frame::default()
        .fill(Color32::from_rgb(16, 22, 32))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(30, 41, 59)))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(10.2).monospace().color(color));
        })
        .response
}

fn preset_card_button(ui: &mut egui::Ui, title: &str, subtitle: &str, selected: bool) -> bool {
    let desired = Vec2::new(ui.available_width(), 44.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    if ui.is_rect_visible(rect) {
        let hovered = resp.hovered();
        let fill = if selected {
            Color32::from_rgb(14, 72, 95)
        } else if hovered {
            Color32::from_rgb(28, 39, 56)
        } else {
            Color32::from_rgb(18, 25, 37)
        };
        let stroke = if selected {
            Stroke::new(1.5_f32, ACCENT_CYAN)
        } else if hovered {
            Stroke::new(1.0_f32, Color32::from_rgb(60, 82, 112))
        } else {
            Stroke::new(1.0_f32, BORDER_SUBTLE)
        };

        let painter = ui.painter();
        painter.rect(
            rect,
            CornerRadius::same(8),
            fill,
            stroke,
            egui::StrokeKind::Inside,
        );

        painter.text(
            Pos2::new(rect.center().x, rect.top() + 14.0),
            egui::Align2::CENTER_CENTER,
            title,
            egui::FontId::proportional(13.0),
            Color32::WHITE,
        );
        painter.text(
            Pos2::new(rect.center().x, rect.top() + 31.0),
            egui::Align2::CENTER_CENTER,
            subtitle,
            egui::FontId::proportional(10.0),
            if selected {
                Color32::from_rgb(165, 243, 252)
            } else {
                TEXT_MUTED
            },
        );
    }
    resp.clicked()
}

fn paint_logo_emblem(ui: &mut egui::Ui, bypass: bool, muted: bool) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(30.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let painter = ui.painter();
    let accent = if muted {
        ACCENT_RED
    } else if bypass {
        ACCENT_AMBER
    } else {
        ACCENT_CYAN
    };
    let bar_col = if muted {
        Color32::from_rgb(120, 134, 154)
    } else {
        accent
    };
    painter.rect(
        rect,
        CornerRadius::same(8),
        Color32::from_rgb(18, 30, 50),
        Stroke::new(1.0_f32, accent),
        egui::StrokeKind::Inside,
    );

    let cx = rect.center().x;
    let cy = rect.center().y;
    for (dx, hh) in [(-6.0_f32, 4.5_f32), (0.0_f32, 8.0_f32), (6.0_f32, 4.5_f32)] {
        let r = Rect::from_center_size(Pos2::new(cx + dx, cy), Vec2::new(3.0, hh * 2.0));
        painter.rect_filled(r, CornerRadius::same(2), bar_col);
    }
    if muted {
        painter.line_segment(
            [
                Pos2::new(rect.left() + 6.0, rect.bottom() - 6.0),
                Pos2::new(rect.right() - 6.0, rect.top() + 6.0),
            ],
            Stroke::new(2.2_f32, ACCENT_RED),
        );
    }
}

fn custom_db_meter(
    ui: &mut egui::Ui,
    label: &str,
    db: f32,
    peak_db: f32,
    col_low: Color32,
    col_high: Color32,
) {
    ui.horizontal(|ui| {
        ui.add_sized(
            [44.0, 14.0],
            egui::Label::new(
                RichText::new(label)
                    .size(11.5)
                    .color(Color32::from_rgb(203, 213, 225)),
            ),
        );

        let bar_w = (ui.available_width() - 62.0).max(120.0);
        let (rect, _) = ui.allocate_exact_size(Vec2::new(bar_w, 11.0), Sense::hover());
        if ui.is_rect_visible(rect) {
            let p = ui.painter();
            p.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(13, 18, 28));

            let norm = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
            if norm > 0.005 {
                let fill_w = rect.width() * norm;
                let fill_rect = Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height()));
                let bar_col = if db > -2.0 {
                    ACCENT_RED
                } else if db > -10.0 {
                    ACCENT_AMBER
                } else {
                    Color32::from_rgb(
                        ((col_low.r() as f32) + (col_high.r() as f32 - col_low.r() as f32) * norm)
                            as u8,
                        ((col_low.g() as f32) + (col_high.g() as f32 - col_low.g() as f32) * norm)
                            as u8,
                        ((col_low.b() as f32) + (col_high.b() as f32 - col_low.b() as f32) * norm)
                            as u8,
                    )
                };
                p.rect_filled(fill_rect, CornerRadius::same(4), bar_col);
            }

            let peak_norm = ((peak_db + 60.0) / 60.0).clamp(0.0, 1.0);
            if peak_norm > 0.02 {
                let px = rect.left() + rect.width() * peak_norm;
                p.line_segment(
                    [
                        Pos2::new(px, rect.top() + 1.0),
                        Pos2::new(px, rect.bottom() - 1.0),
                    ],
                    Stroke::new(1.5_f32, Color32::from_rgb(241, 245, 249)),
                );
            }
        }

        ui.label(
            RichText::new(format!("{db:5.1} dB"))
                .size(11.0)
                .monospace()
                .color(TEXT_MUTED),
        );
    });
}

fn paint_db_scale(ui: &mut egui::Ui) {
    ui.horizontal(|ui| {
        ui.add_space(52.0);
        let scale_w = (ui.available_width() - 62.0).max(120.0);
        let (rect, _) = ui.allocate_exact_size(Vec2::new(scale_w, 12.0), Sense::hover());
        if ui.is_rect_visible(rect) {
            let p = ui.painter();
            for (db_val, lbl) in [
                (-60.0_f32, "-60"),
                (-40.0_f32, "-40"),
                (-20.0_f32, "-20"),
                (-12.0_f32, "-12"),
                (0.0_f32, "0"),
            ] {
                let t = (db_val + 60.0) / 60.0;
                let x = rect.left() + rect.width() * t;
                p.text(
                    Pos2::new(x, rect.center().y),
                    egui::Align2::CENTER_CENTER,
                    lbl,
                    egui::FontId::monospace(9.0),
                    Color32::from_rgb(88, 102, 124),
                );
            }
        }
    });
}

fn apply_dark_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BG_CANVAS;
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(6);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(6);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(6);
    visuals.widgets.active.corner_radius = CornerRadius::same(6);
    ctx.set_visuals(visuals);
}

#[cfg(target_os = "windows")]
fn launch_vbcable_control_panel() {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "shell32")]
    extern "system" {
        fn ShellExecuteW(
            hwnd: isize,
            lp_operation: *const u16,
            lp_file: *const u16,
            lp_parameters: *const u16,
            lp_directory: *const u16,
            n_show_cmd: i32,
        ) -> isize;
    }

    let exe_path = std::path::Path::new(r"C:\Program Files\VB\CABLE\VBCABLE_ControlPanel.exe");
    if !exe_path.is_file() {
        let _ = open::that(VBCABLE_URL);
        return;
    }

    let op: Vec<u16> = OsStr::new("runas").encode_wide().chain(Some(0)).collect();
    let file: Vec<u16> = exe_path
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect();
    unsafe {
        let _ = ShellExecuteW(
            0,
            op.as_ptr(),
            file.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            1,
        );
    }
}

#[cfg(not(target_os = "windows"))]
fn launch_vbcable_control_panel() {
    let _ = open::that(VBCABLE_URL);
}
