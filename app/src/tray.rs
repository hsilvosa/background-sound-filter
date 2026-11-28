//! Windows System Tray integration with supersampled active/bypass icons.

use std::thread;

use crossbeam_channel::{unbounded, Receiver, Sender};
use eframe::egui;
use tray_icon::menu::{CheckMenuItem, Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};

use crate::config::SuppressionPreset;

#[derive(Debug, Clone, Copy)]
pub enum TrayCommand {
    ShowHide,
    ToggleBypass,
    SetPreset(SuppressionPreset),
    Quit,
}

pub struct TrayController {
    tray: TrayIcon,
    active_icon: Icon,
    bypass_icon: Icon,
    bypass_item: CheckMenuItem,
    pub rx: Receiver<TrayCommand>,
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn sd_rounded_box(px: f32, py: f32, bx: f32, by: f32, r: f32) -> f32 {
    let qx = px.abs() - (bx - r);
    let qy = py.abs() - (by - r);
    let out = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
    let inside = qx.max(qy).min(0.0);
    out + inside - r
}

fn sd_vertical_pill(px: f32, py: f32, cx: f32, half_w: f32, half_h: f32) -> f32 {
    let dy = (py.abs() - (half_h - half_w)).max(0.0);
    let dx = (px - cx).abs();
    (dx * dx + dy * dy).sqrt() - half_w
}

fn generate_tray_icon(bypass: bool) -> Icon {
    let size = 32usize;
    let ss = 4usize;
    let mut rgba = vec![0u8; size * size * 4];

    let (ring_rgb, bar_top, bar_bot, dot_rgb) = if bypass {
        (
            [245.0f32, 158.0, 11.0],
            [252.0f32, 211.0, 77.0],
            [217.0f32, 119.0, 6.0],
            [245.0f32, 158.0, 11.0],
        )
    } else {
        (
            [34.0f32, 211.0, 238.0],
            [103.0f32, 232.0, 249.0],
            [14.0f32, 165.0, 233.0],
            [16.0f32, 185.0, 129.0],
        )
    };

    let aa = 2.0 / (size * ss) as f32 * 1.4;

    for y in 0..size {
        for x in 0..size {
            let mut acc_r = 0.0f32;
            let mut acc_g = 0.0f32;
            let mut acc_b = 0.0f32;
            let mut acc_a = 0.0f32;

            for sy in 0..ss {
                for sx in 0..ss {
                    let gx = ((x * ss + sx) as f32 + 0.5) / (size * ss) as f32 * 2.0 - 1.0;
                    let gy = ((y * ss + sy) as f32 + 0.5) / (size * ss) as f32 * 2.0 - 1.0;

                    let d_box = sd_rounded_box(gx, gy, 0.90, 0.90, 0.30);
                    let a_bg = 1.0 - smoothstep(-aa, aa, d_box);

                    let t_v = ((gy + 0.90) / 1.80).clamp(0.0, 1.0);
                    let mut r = 13.0 + 13.0 * t_v;
                    let mut g = 23.0 + 15.0 * t_v;
                    let mut b = 42.0 + 24.0 * t_v;

                    let border = smoothstep(-0.08, -0.05, d_box) * (1.0 - smoothstep(-0.01, 0.015, d_box));
                    r = r * (1.0 - border * 0.75) + ring_rgb[0] * (border * 0.75);
                    g = g * (1.0 - border * 0.75) + ring_rgb[1] * (border * 0.75);
                    b = b * (1.0 - border * 0.75) + ring_rgb[2] * (border * 0.75);

                    let d_bars = sd_vertical_pill(gx, gy, -0.36, 0.085, 0.36)
                        .min(sd_vertical_pill(gx, gy, 0.0, 0.090, 0.54))
                        .min(sd_vertical_pill(gx, gy, 0.36, 0.085, 0.36));

                    let bar_a = (1.0 - smoothstep(-aa, aa, d_bars)) * a_bg;
                    let t_bar = ((gy + 0.54) / 1.08).clamp(0.0, 1.0);
                    let br = bar_top[0] + (bar_bot[0] - bar_top[0]) * t_bar;
                    let bg = bar_top[1] + (bar_bot[1] - bar_top[1]) * t_bar;
                    let bb = bar_top[2] + (bar_bot[2] - bar_top[2]) * t_bar;

                    r = r * (1.0 - bar_a) + br * bar_a;
                    g = g * (1.0 - bar_a) + bg * bar_a;
                    b = b * (1.0 - bar_a) + bb * bar_a;

                    // Crisp status dot in bottom-right corner
                    let dx = gx - 0.60;
                    let dy = gy - 0.60;
                    let d_dot = (dx * dx + dy * dy).sqrt() - 0.20;
                    let dot_a = 1.0 - smoothstep(-aa, aa, d_dot);
                    r = r * (1.0 - dot_a) + dot_rgb[0] * dot_a;
                    g = g * (1.0 - dot_a) + dot_rgb[1] * dot_a;
                    b = b * (1.0 - dot_a) + dot_rgb[2] * dot_a;

                    let a_final = a_bg.max(dot_a);
                    acc_r += r * a_final;
                    acc_g += g * a_final;
                    acc_b += b * a_final;
                    acc_a += a_final;
                }
            }

            let samples = (ss * ss) as f32;
            let a_mean = (acc_a / samples).clamp(0.0, 1.0);
            let idx = (y * size + x) * 4;
            if a_mean > 1e-3 {
                rgba[idx] = (acc_r / acc_a).clamp(0.0, 255.0).round() as u8;
                rgba[idx + 1] = (acc_g / acc_a).clamp(0.0, 255.0).round() as u8;
                rgba[idx + 2] = (acc_b / acc_a).clamp(0.0, 255.0).round() as u8;
                rgba[idx + 3] = (a_mean * 255.0).round() as u8;
            }
        }
    }

    Icon::from_rgba(rgba, size as u32, size as u32).expect("valid 32x32 RGBA tray icon")
}

impl TrayController {
    pub fn new(ctx: egui::Context, initial_bypass: bool) -> Result<Self, String> {
        let menu = Menu::new();
        let show_item = MenuItem::new("Mostrar / Ocultar", true, None);
        let bypass_item = CheckMenuItem::new("Bypass (Sin filtro)", true, initial_bypass, None);
        let nat_item = MenuItem::new("Preset: Natural", true, None);
        let bal_item = MenuItem::new("Preset: Balanced", true, None);
        let str_item = MenuItem::new("Preset: Strong", true, None);
        let quit_item = MenuItem::new("Salir", true, None);

        let _ = menu.append_items(&[
            &show_item,
            &PredefinedMenuItem::separator(),
            &bypass_item,
            &PredefinedMenuItem::separator(),
            &nat_item,
            &bal_item,
            &str_item,
            &PredefinedMenuItem::separator(),
            &quit_item,
        ]);

        let active_icon = generate_tray_icon(false);
        let bypass_icon = generate_tray_icon(true);
        let start_icon = if initial_bypass {
            bypass_icon.clone()
        } else {
            active_icon.clone()
        };

        let tray = TrayIconBuilder::new()
            .with_menu(Box::new(menu))
            .with_tooltip("VoiceClean — DeepFilterNet 3 (0% GPU)")
            .with_icon(start_icon)
            .build()
            .map_err(|e| format!("Error creando icono en bandeja: {e}"))?;

        let (tx, rx): (Sender<TrayCommand>, Receiver<TrayCommand>) = unbounded();

        let show_id = show_item.id().clone();
        let bypass_id = bypass_item.id().clone();
        let nat_id = nat_item.id().clone();
        let bal_id = bal_item.id().clone();
        let str_id = str_item.id().clone();
        let quit_id = quit_item.id().clone();

        {
            let tx_m = tx.clone();
            let ctx_m = ctx.clone();
            thread::Builder::new()
                .name("tray-menu-listener".to_string())
                .spawn(move || {
                    while let Ok(ev) = MenuEvent::receiver().recv() {
                        let cmd = if ev.id == show_id {
                            Some(TrayCommand::ShowHide)
                        } else if ev.id == bypass_id {
                            Some(TrayCommand::ToggleBypass)
                        } else if ev.id == nat_id {
                            Some(TrayCommand::SetPreset(SuppressionPreset::Natural))
                        } else if ev.id == bal_id {
                            Some(TrayCommand::SetPreset(SuppressionPreset::Balanced))
                        } else if ev.id == str_id {
                            Some(TrayCommand::SetPreset(SuppressionPreset::Strong))
                        } else if ev.id == quit_id {
                            Some(TrayCommand::Quit)
                        } else {
                            None
                        };

                        if let Some(c) = cmd {
                            let _ = tx_m.send(c);
                            ctx_m.request_repaint();
                        }
                    }
                })
                .map_err(|e| format!("Error lanzando hilo de menu: {e}"))?;
        }

        {
            let tx_t = tx;
            let ctx_t = ctx;
            thread::Builder::new()
                .name("tray-click-listener".to_string())
                .spawn(move || {
                    while let Ok(ev) = TrayIconEvent::receiver().recv() {
                        if let TrayIconEvent::Click {
                            button: MouseButton::Left,
                            button_state: MouseButtonState::Up,
                            ..
                        }
                        | TrayIconEvent::DoubleClick {
                            button: MouseButton::Left,
                            ..
                        } = ev
                        {
                            let _ = tx_t.send(TrayCommand::ShowHide);
                            ctx_t.request_repaint();
                        }
                    }
                })
                .map_err(|e| format!("Error lanzando hilo de icono: {e}"))?;
        }

        Ok(Self {
            tray,
            active_icon,
            bypass_icon,
            bypass_item,
            rx,
        })
    }

    pub fn sync_bypass(&self, bypass: bool) {
        self.bypass_item.set_checked(bypass);
        let icon = if bypass {
            self.bypass_icon.clone()
        } else {
            self.active_icon.clone()
        };
        let _ = self.tray.set_icon(Some(icon));
        let tip = if bypass {
            "VoiceClean — BYPASS (Sin filtro)"
        } else {
            "VoiceClean — Activo · DeepFilterNet 3 (0% GPU)"
        };
        let _ = self.tray.set_tooltip(Some(tip));
    }
}
