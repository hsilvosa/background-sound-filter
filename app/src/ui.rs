//! Polished native egui dark-mode control panel for VoiceClean.

use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, Vec2, ViewportCommand,
};

use crate::audio::{list_wasapi_devices, AudioController, DeviceList};
use crate::config::{set_autostart_enabled, AppConfig, SuppressionPreset};
use crate::tray::{find_app_hwnd, TrayCommand, TrayController};

const VBCABLE_URL: &str = "https://vb-audio.com/Cable/";

const BG_CANVAS: Color32 = Color32::from_rgb(13, 17, 23);
const BG_CARD: Color32 = Color32::from_rgb(21, 28, 40);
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

        let tray = TrayController::new(
            cc.egui_ctx.clone(),
            Arc::clone(&shared_cfg),
            audio.control_handle(),
            Arc::clone(&visible),
            Arc::clone(&allow_exit),
            Arc::clone(&hwnd),
            cfg.bypass,
        )
        .ok();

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

    fn apply_dsp_change(&mut self) {
        self.sync_shared_cfg();
        self.audio.update_dsp_config(self.cfg.clone());
        if let Some(ref tray) = self.tray {
            tray.sync_bypass(self.cfg.bypass);
        }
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
                    if let Some(ref tray) = self.tray {
                        tray.sync_bypass(self.cfg.bypass);
                    }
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
            // Zero repaints while hidden in system tray -> 0% GPU usage.
            return;
        }

        ctx.request_repaint_after(Duration::from_millis(45));
        let snap = self.audio.telemetry.snapshot();

        let now = Instant::now();
        let dt = now.duration_since(self.last_ui_tick).as_secs_f32().min(0.2);
        self.last_ui_tick = now;

        let decay = 18.0 * dt;
        self.in_peak_db = (self.in_peak_db - decay).max(snap.in_rms_db).max(-90.0);
        self.out_peak_db = (self.out_peak_db - decay).max(snap.out_rms_db).max(-90.0);

        egui::CentralPanel::default()
            .frame(
                egui::Frame::default()
                    .fill(BG_CANVAS)
                    .inner_margin(14.0),
            )
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 9.0);

                // --- Header ---
                ui.horizontal(|ui| {
                    paint_logo_emblem(ui, self.cfg.bypass);
                    ui.add_space(2.0);
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new("VoiceClean")
                                .size(19.5)
                                .strong()
                                .color(Color32::WHITE),
                        );
                        ui.label(
                            RichText::new("DeepFilterNet 3 · CPU · 0% GPU")
                                .size(11.0)
                                .color(TEXT_MUTED),
                        );
                    });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (bypass_lbl, bypass_fill, bypass_stroke) = if self.cfg.bypass {
                            (
                                "BYPASS ON",
                                Color32::from_rgb(180, 83, 9),
                                Stroke::new(1.0_f32, ACCENT_AMBER),
                            )
                        } else {
                            (
                                "Bypass",
                                Color32::from_rgb(30, 41, 59),
                                Stroke::new(1.0_f32, BORDER_SUBTLE),
                            )
                        };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(bypass_lbl)
                                        .size(12.0)
                                        .strong()
                                        .color(Color32::WHITE),
                                )
                                .fill(bypass_fill)
                                .stroke(bypass_stroke)
                                .min_size(Vec2::new(78.0, 28.0))
                                .corner_radius(CornerRadius::same(8)),
                            )
                            .clicked()
                        {
                            self.cfg.bypass = !self.cfg.bypass;
                            self.apply_dsp_change();
                        }

                        let (badge_txt, badge_col) = if self.cfg.bypass {
                            ("BYPASS", ACCENT_AMBER)
                        } else if snap.status_code == 1 {
                            ("ACTIVO", ACCENT_EMERALD)
                        } else if snap.status_code == 2 {
                            ("SIN AUDIO", ACCENT_RED)
                        } else {
                            ("RECONECTANDO", ACCENT_CYAN)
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
                            .corner_radius(CornerRadius::same(12))
                            .inner_margin(egui::Margin::symmetric(8, 3))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(format!("● {badge_txt}"))
                                        .size(11.0)
                                        .strong()
                                        .color(badge_col),
                                );
                            });
                    });
                });

                // --- Warning Banner if Windows default playback is stuck on CABLE Input ---
                if self.devices.windows_default_output_is_vbcable {
                    egui::Frame::default()
                        .fill(Color32::from_rgb(55, 36, 12))
                        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(180, 110, 20)))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(egui::Margin::symmetric(10, 7))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(
                                        "⚠ Windows tiene CABLE Input como salida (silencia otras apps).",
                                    )
                                    .size(11.0)
                                    .color(Color32::from_rgb(253, 224, 71)),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.small_button("Sonido Win").clicked() {
                                            let _ = open::that("ms-settings:sound");
                                        }
                                    },
                                );
                            });
                        });
                }

                // --- Warning Banner if VB-Cable driver latency buffer is at high default (e.g. 7168) ---
                if self.devices.has_vbcable {
                    if let Some(samples) = self.devices.vbcable_latency_samples {
                        if samples > 2048 {
                            let approx_ms = ((samples as f32 / 48.0).round()) as u32;
                            egui::Frame::default()
                                .fill(Color32::from_rgb(55, 36, 12))
                                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(180, 110, 20)))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(egui::Margin::symmetric(10, 7))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!(
                                                "⚠ VB-Cable tiene latencia alta ({samples} muestras ≈ {approx_ms} ms). Options -> Max Latency -> 1024."
                                            ))
                                            .size(10.5)
                                            .color(Color32::from_rgb(253, 224, 71)),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if ui.small_button("Panel VB-Cable").clicked() {
                                                    launch_vbcable_control_panel();
                                                }
                                            },
                                        );
                                    });
                                });
                        }
                    }
                }

                // --- Live Audio Card ---
                card_frame().show(ui, |ui| {
                    custom_db_meter(
                        ui,
                        "Micro",
                        snap.in_rms_db,
                        self.in_peak_db,
                        Color32::from_rgb(100, 116, 139),
                        Color32::from_rgb(148, 163, 184),
                    );
                    custom_db_meter(
                        ui,
                        "Limpio",
                        snap.out_rms_db,
                        self.out_peak_db,
                        if self.cfg.bypass {
                            Color32::from_rgb(217, 119, 6)
                        } else {
                            ACCENT_BLUE
                        },
                        if self.cfg.bypass {
                            ACCENT_AMBER
                        } else {
                            ACCENT_CYAN
                        },
                    );
                    paint_db_scale(ui);

                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        stat_pill(ui, &format!("DSP {:.2} ms/10ms", snap.avg_proc_ms), ACCENT_CYAN);
                        stat_pill(ui, "GPU 0%", ACCENT_EMERALD);
                        stat_pill(ui, &format!("LSNR {:+.1} dB", snap.lsnr_db), TEXT_MUTED);
                        stat_pill(
                            ui,
                            &format!("XRUN {}", snap.xruns),
                            if snap.xruns > 0 { ACCENT_AMBER } else { TEXT_MUTED },
                        );
                    });

                    ui.label(
                        RichText::new(&snap.status_msg)
                            .size(10.5)
                            .color(Color32::from_rgb(110, 125, 148)),
                    );
                });

                // --- Presets & Advanced Tuning Card ---
                card_frame().show(ui, |ui| {
                    ui.label(
                        RichText::new("Modo de supresion")
                            .size(12.5)
                            .strong()
                            .color(Color32::WHITE),
                    );

                    ui.columns(3, |cols| {
                        let specs = [
                            (SuppressionPreset::Natural, "35 dB · Natural"),
                            (SuppressionPreset::Balanced, "60 dB · Estandar"),
                            (SuppressionPreset::Strong, "100 dB · +Gate"),
                        ];
                        for (idx, (preset, sub)) in specs.into_iter().enumerate() {
                            let selected = self.cfg.preset == preset && !self.cfg.bypass;
                            if preset_card_button(&mut cols[idx], preset.label(), sub, selected) {
                                self.cfg.apply_preset(preset);
                                self.cfg.bypass = false;
                                self.apply_dsp_change();
                            }
                        }
                    });

                    ui.add_space(2.0);
                    egui::CollapsingHeader::new(
                        RichText::new("Ajustes avanzados")
                            .size(12.0)
                            .color(Color32::from_rgb(203, 213, 225)),
                    )
                    .default_open(false)
                    .show(ui, |ui| {
                        let mut changed = false;
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut self.cfg.atten_lim_db, 10.0..=100.0)
                                    .text("Atenuacion max (dB)")
                                    .step_by(1.0),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut self.cfg.post_filter_beta, 0.0..=0.06)
                                    .text("Post-filtro")
                                    .step_by(0.005),
                            )
                            .changed();

                        ui.horizontal(|ui| {
                            changed |= ui
                                .checkbox(&mut self.cfg.hpf_enabled, "Paso alto 75 Hz")
                                .changed();
                            changed |= ui
                                .checkbox(&mut self.cfg.soft_gate_enabled, "Soft Gate (-18 dB)")
                                .changed();
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("Restaurar").clicked() {
                                        let p = self.cfg.preset;
                                        self.cfg.apply_preset(p);
                                        self.cfg.hpf_enabled = true;
                                        changed = true;
                                    }
                                },
                            );
                        });

                        if changed {
                            self.apply_dsp_change();
                        }
                    });
                });

                // --- Devices Card ---
                card_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Dispositivos WASAPI")
                                .size(12.5)
                                .strong()
                                .color(Color32::WHITE),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Actualizar").clicked() {
                                self.devices = list_wasapi_devices();
                                self.audio.restart_streams();
                            }
                        });
                    });

                    let mut dev_changed = false;

                    egui::Grid::new("devices_grid")
                        .num_columns(2)
                        .spacing([10.0, 6.0])
                        .show(ui, |ui| {
                            ui.label(RichText::new("Microfono").size(12.0).color(TEXT_MUTED));
                            let in_label = self
                                .cfg
                                .input_device
                                .as_deref()
                                .unwrap_or("Por defecto (WASAPI)");
                            egui::ComboBox::from_id_salt("cb_input")
                                .width(310.0)
                                .selected_text(in_label)
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_label(
                                            self.cfg.input_device.is_none(),
                                            "Por defecto (WASAPI)",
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

                            ui.label(RichText::new("Salida virtual").size(12.0).color(TEXT_MUTED));
                            let out_label = self.cfg.output_device.as_deref().unwrap_or_else(|| {
                                if self.devices.has_vbcable {
                                    "Auto (CABLE Input)"
                                } else {
                                    "Por defecto (WASAPI)"
                                }
                            });
                            egui::ComboBox::from_id_salt("cb_output")
                                .width(310.0)
                                .selected_text(out_label)
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_label(
                                            self.cfg.output_device.is_none(),
                                            if self.devices.has_vbcable {
                                                "Auto (CABLE Input)"
                                            } else {
                                                "Por defecto (WASAPI)"
                                            },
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

                    if self.devices.has_vbcable {
                        ui.label(
                            RichText::new("✓ VB-Cable activo: elige 'CABLE Output' en Discord/OBS.")
                                .size(11.0)
                                .color(ACCENT_EMERALD),
                        );
                    } else {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("VB-Cable no detectado")
                                    .size(11.0)
                                    .color(ACCENT_AMBER),
                            );
                            if ui.small_button("Descargar VB-Cable").clicked() {
                                let _ = open::that(VBCABLE_URL);
                            }
                        });
                    }

                    ui.horizontal(|ui| {
                        dev_changed |= ui
                            .checkbox(&mut self.cfg.monitor_enabled, "Escucharme (auriculares)")
                            .changed();
                    });

                    if self.cfg.monitor_enabled {
                        let mon_label = self
                            .cfg
                            .monitor_device
                            .as_deref()
                            .unwrap_or("Auriculares por defecto");
                        egui::ComboBox::from_label("Monitor")
                            .width(290.0)
                            .selected_text(mon_label)
                            .show_ui(ui, |ui| {
                                if ui
                                    .selectable_label(
                                        self.cfg.monitor_device.is_none(),
                                        "Auriculares por defecto",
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

                // --- Footer / System Controls ---
                ui.horizontal(|ui| {
                    let mut auto = self.cfg.autostart_windows;
                    if ui.checkbox(&mut auto, "Auto-inicio").changed() {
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
                        .checkbox(&mut self.cfg.start_minimized, "En bandeja")
                        .changed()
                    {
                        self.sync_shared_cfg();
                        self.cfg.save();
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Salir").color(Color32::WHITE))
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
                        if ui.button("Ocultar").clicked() {
                            self.set_visible(ctx, false);
                        }
                    });
                });

                if let Some(ref err) = self.notice {
                    ui.label(RichText::new(err).size(11.0).color(ACCENT_RED));
                }
            });
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.tray = None;
        self.audio.stop();
    }
}

fn card_frame() -> egui::Frame {
    egui::Frame::default()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(11.0)
}

fn stat_pill(ui: &mut egui::Ui, text: &str, color: Color32) {
    egui::Frame::default()
        .fill(Color32::from_rgb(16, 22, 32))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(30, 41, 59)))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(10.5).monospace().color(color));
        });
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
        painter.rect(rect, CornerRadius::same(8), fill, stroke, egui::StrokeKind::Inside);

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

fn paint_logo_emblem(ui: &mut egui::Ui, bypass: bool) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(30.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let painter = ui.painter();
    let accent = if bypass { ACCENT_AMBER } else { ACCENT_CYAN };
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
        painter.rect_filled(r, CornerRadius::same(2), accent);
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
                    [Pos2::new(px, rect.top() + 1.0), Pos2::new(px, rect.bottom() - 1.0)],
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
    let file: Vec<u16> = exe_path.as_os_str().encode_wide().chain(Some(0)).collect();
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
