//! Dedicated Win32 message-loop thread owning the System Tray icon, live EN/ES menu items,
//! global `RegisterHotKey` shortcuts, and single-instance IPC wakeup window.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use eframe::egui;
use tray_icon::menu::{CheckMenuItem, Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};

use crate::audio::AudioControlHandle;
use crate::config::{AppConfig, HotkeySpec, SuppressionPreset};
use crate::i18n::{strings, UiLanguage};
use crate::logger;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HotkeyStatus {
    pub bypass_ok: bool,
    pub mute_ok: bool,
}

#[derive(Debug, Clone, Copy)]
pub enum TrayCommand {
    SyncVisible(bool),
    ConfigChanged,
    Quit,
}

enum TrayCtrl {
    Sync(AppConfig),
    Shutdown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IconState {
    Active,
    Bypass,
    Muted,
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

fn sd_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let pax = px - ax;
    let pay = py - ay;
    let bax = bx - ax;
    let bay = by - ay;
    let h = ((pax * bax + pay * bay) / (bax * bax + bay * bay)).clamp(0.0, 1.0);
    ((pax - bax * h).powi(2) + (pay - bay * h).powi(2)).sqrt()
}

fn generate_tray_icon(state: IconState) -> Icon {
    let size = 32usize;
    let ss = 4usize;
    let mut rgba = vec![0u8; size * size * 4];

    let (ring_rgb, bar_top, bar_bot, dot_rgb, draw_slash) = match state {
        IconState::Active => (
            [34.0f32, 211.0, 238.0],
            [103.0f32, 232.0, 249.0],
            [14.0f32, 165.0, 233.0],
            [16.0f32, 185.0, 129.0],
            false,
        ),
        IconState::Bypass => (
            [245.0f32, 158.0, 11.0],
            [252.0f32, 211.0, 77.0],
            [217.0f32, 119.0, 6.0],
            [245.0f32, 158.0, 11.0],
            false,
        ),
        IconState::Muted => (
            [239.0f32, 68.0, 68.0],
            [148.0f32, 163.0, 184.0],
            [100.0f32, 116.0, 139.0],
            [239.0f32, 68.0, 68.0],
            true,
        ),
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

                    let border = smoothstep(-0.08, -0.05, d_box)
                        * (1.0 - smoothstep(-0.01, 0.015, d_box));
                    r = r * (1.0 - border * 0.78) + ring_rgb[0] * (border * 0.78);
                    g = g * (1.0 - border * 0.78) + ring_rgb[1] * (border * 0.78);
                    b = b * (1.0 - border * 0.78) + ring_rgb[2] * (border * 0.78);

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

                    if draw_slash {
                        let d_slash_outline = sd_segment(gx, gy, -0.58, 0.58, 0.58, -0.58) - 0.14;
                        let out_a = (1.0 - smoothstep(-aa, aa, d_slash_outline)) * a_bg;
                        r = r * (1.0 - out_a) + 15.0 * out_a;
                        g = g * (1.0 - out_a) + 23.0 * out_a;
                        b = b * (1.0 - out_a) + 42.0 * out_a;

                        let d_slash = sd_segment(gx, gy, -0.58, 0.58, 0.58, -0.58) - 0.085;
                        let slash_a = (1.0 - smoothstep(-aa, aa, d_slash)) * a_bg;
                        r = r * (1.0 - slash_a) + 248.0 * slash_a;
                        g = g * (1.0 - slash_a) + 113.0 * slash_a;
                        b = b * (1.0 - slash_a) + 113.0 * slash_a;
                    }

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

#[cfg(target_os = "windows")]
mod win32 {
    use super::*;

    pub const IPC_WINDOW_TITLE: &str = "VoiceClean_SingleInstance_IPC";
    const IPC_CLASS_NAME: &str = "VoiceCleanIpcWindowClass";
    const MUTEX_NAME: &str = "Local\\VoiceClean_SingleInstance_Mutex";
    const ERROR_ALREADY_EXISTS: u32 = 183;

    pub const WM_HOTKEY: u32 = 0x0312;
    pub const WM_APP_WAKE: u32 = 0x8001;
    pub const WM_APP_SHOW: u32 = 0x8002;
    pub const HOTKEY_ID_BYPASS: i32 = 1;
    pub const HOTKEY_ID_MUTE: i32 = 2;

    const SW_HIDE: i32 = 0;
    const SW_SHOW: i32 = 5;
    const SW_RESTORE: i32 = 9;
    const WM_CLOSE: u32 = 0x0010;
    const WS_OVERLAPPED: u32 = 0x0000_0000;

    #[repr(C)]
    pub struct WndClassW {
        pub style: u32,
        pub lpfn_wnd_proc: unsafe extern "system" fn(isize, u32, usize, isize) -> isize,
        pub cb_cls_extra: i32,
        pub cb_wnd_extra: i32,
        pub h_instance: isize,
        pub h_icon: isize,
        pub h_cursor: isize,
        pub hbr_background: isize,
        pub lpsz_menu_name: *const u16,
        pub lpsz_class_name: *const u16,
    }

    #[repr(C)]
    pub struct Point {
        pub x: i32,
        pub y: i32,
    }

    #[repr(C)]
    pub struct Msg {
        pub hwnd: isize,
        pub message: u32,
        pub w_param: usize,
        pub l_param: isize,
        pub time: u32,
        pub pt: Point,
        pub l_private: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThreadId() -> u32;
        fn GetModuleHandleW(lp_module_name: *const u16) -> isize;
        fn CreateMutexW(
            lp_mutex_attributes: *const std::ffi::c_void,
            b_initial_owner: i32,
            lp_name: *const u16,
        ) -> isize;
        fn GetLastError() -> u32;
        fn CloseHandle(h_object: isize) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn EnumThreadWindows(
            dw_thread_id: u32,
            lp_fn: unsafe extern "system" fn(isize, isize) -> i32,
            l_param: isize,
        ) -> i32;
        fn GetWindowTextW(h_wnd: isize, lp_string: *mut u16, n_max_count: i32) -> i32;
        fn ShowWindow(h_wnd: isize, n_cmd_show: i32) -> i32;
        fn SetForegroundWindow(h_wnd: isize) -> i32;
        pub fn PostMessageW(h_wnd: isize, msg: u32, w_param: usize, l_param: isize) -> i32;
        fn FindWindowW(lp_class_name: *const u16, lp_window_name: *const u16) -> isize;
        fn RegisterClassW(lp_wnd_class: *const WndClassW) -> u16;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            h_wnd_parent: isize,
            h_menu: isize,
            h_instance: isize,
            lp_param: *const std::ffi::c_void,
        ) -> isize;
        pub fn DestroyWindow(h_wnd: isize) -> i32;
        pub fn DefWindowProcW(h_wnd: isize, msg: u32, w_param: usize, l_param: isize) -> isize;
        pub fn GetMessageW(
            lp_msg: *mut Msg,
            h_wnd: isize,
            w_msg_filter_min: u32,
            w_msg_filter_max: u32,
        ) -> i32;
        pub fn TranslateMessage(lp_msg: *const Msg) -> i32;
        pub fn DispatchMessageW(lp_msg: *const Msg) -> isize;
        pub fn PostQuitMessage(n_exit_code: i32);
        pub fn RegisterHotKey(h_wnd: isize, id: i32, fs_modifiers: u32, vk: u32) -> i32;
        pub fn UnregisterHotKey(h_wnd: isize, id: i32) -> i32;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(Some(0)).collect()
    }

    pub struct SingleInstanceGuard(isize);

    impl SingleInstanceGuard {
        /// Acquires the single-instance mutex. Returns `None` if another instance is already running
        /// (after signaling it to show and focus its main window).
        pub fn acquire() -> Option<Self> {
            let name = wide(MUTEX_NAME);
            unsafe {
                let h = CreateMutexW(std::ptr::null(), 1, name.as_ptr());
                if h == 0 {
                    // Fail open if OS denies mutex creation unexpectedly.
                    return Some(Self(0));
                }
                if GetLastError() == ERROR_ALREADY_EXISTS {
                    let title = wide(IPC_WINDOW_TITLE);
                    let existing = FindWindowW(std::ptr::null(), title.as_ptr());
                    if existing != 0 {
                        let _ = PostMessageW(existing, WM_APP_SHOW, 0, 0);
                    }
                    let _ = CloseHandle(h);
                    logger::info("Second VoiceClean instance detected; signaled existing window");
                    return None;
                }
                Some(Self(h))
            }
        }
    }

    impl Drop for SingleInstanceGuard {
        fn drop(&mut self) {
            if self.0 != 0 {
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    unsafe extern "system" fn enum_cb(hwnd: isize, lparam: isize) -> i32 {
        let mut buf = [0u16; 128];
        let len = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
        if len > 0 {
            let title = String::from_utf16_lossy(&buf[..len as usize]);
            if title == "VoiceClean" {
                let out = &mut *(lparam as *mut isize);
                *out = hwnd;
                return 0;
            }
        }
        1
    }

    pub fn find_app_hwnd() -> isize {
        let mut found: isize = 0;
        unsafe {
            let tid = GetCurrentThreadId();
            let _ = EnumThreadWindows(tid, enum_cb, (&mut found as *mut isize) as isize);
        }
        found
    }

    pub fn show_window(hwnd: isize) {
        if hwnd != 0 {
            unsafe {
                ShowWindow(hwnd, SW_SHOW);
                ShowWindow(hwnd, SW_RESTORE);
                SetForegroundWindow(hwnd);
            }
        }
    }

    pub fn hide_window(hwnd: isize) {
        if hwnd != 0 {
            unsafe {
                ShowWindow(hwnd, SW_HIDE);
            }
        }
    }

    pub fn post_close(hwnd: isize) {
        if hwnd != 0 {
            unsafe {
                PostMessageW(hwnd, WM_CLOSE, 0, 0);
            }
        }
    }

    pub fn create_ipc_window(
        wnd_proc: unsafe extern "system" fn(isize, u32, usize, isize) -> isize,
    ) -> Result<isize, String> {
        let cls = wide(IPC_CLASS_NAME);
        let title = wide(IPC_WINDOW_TITLE);
        unsafe {
            let hinst = GetModuleHandleW(std::ptr::null());
            let wc = WndClassW {
                style: 0,
                lpfn_wnd_proc: wnd_proc,
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance: hinst,
                h_icon: 0,
                h_cursor: 0,
                hbr_background: 0,
                lpsz_menu_name: std::ptr::null(),
                lpsz_class_name: cls.as_ptr(),
            };
            let _ = RegisterClassW(&wc);
            let hwnd = CreateWindowExW(
                0,
                cls.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPED,
                0,
                0,
                0,
                0,
                0,
                0,
                hinst,
                std::ptr::null(),
            );
            if hwnd == 0 {
                Err("CreateWindowExW for IPC window failed".to_string())
            } else {
                Ok(hwnd)
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod win32 {
    pub struct SingleInstanceGuard;
    impl SingleInstanceGuard {
        pub fn acquire() -> Option<Self> {
            Some(Self)
        }
    }
    pub fn find_app_hwnd() -> isize {
        0
    }
    pub fn show_window(_hwnd: isize) {}
    pub fn hide_window(_hwnd: isize) {}
    pub fn post_close(_hwnd: isize) {}
}

pub use win32::{find_app_hwnd, SingleInstanceGuard};

#[cfg(target_os = "windows")]
struct TrayThreadState {
    ipc_hwnd: isize,
    tray: Option<TrayIcon>,
    active_icon: Icon,
    bypass_icon: Icon,
    muted_icon: Icon,
    last_icon_state: Option<IconState>,
    last_lang: Option<UiLanguage>,
    show_item: MenuItem,
    mute_item: CheckMenuItem,
    bypass_item: CheckMenuItem,
    nat_item: CheckMenuItem,
    bal_item: CheckMenuItem,
    str_item: CheckMenuItem,
    quit_item: MenuItem,
    show_id: MenuId,
    mute_id: MenuId,
    bypass_id: MenuId,
    nat_id: MenuId,
    bal_id: MenuId,
    str_id: MenuId,
    quit_id: MenuId,
    ctrl_rx: Receiver<TrayCtrl>,
    menu_rx: Receiver<MenuEvent>,
    tray_rx: Receiver<TrayIconEvent>,
    cmd_tx: Sender<TrayCommand>,
    ctx: egui::Context,
    shared_cfg: Arc<Mutex<AppConfig>>,
    audio_handle: AudioControlHandle,
    visible: Arc<AtomicBool>,
    allow_exit: Arc<AtomicBool>,
    app_hwnd: Arc<AtomicIsize>,
    hotkey_status: Arc<Mutex<HotkeyStatus>>,
    registered_hk: Option<(bool, HotkeySpec, HotkeySpec)>,
    bypass_hk_registered: bool,
    mute_hk_registered: bool,
    shutting_down: bool,
}

#[cfg(target_os = "windows")]
impl TrayThreadState {
    fn apply_visuals(&mut self, cfg: &AppConfig) {
        let lang = cfg.effective_language();
        let s = strings(lang);

        if self.last_lang != Some(lang) {
            self.show_item.set_text(s.tray_show_hide);
            self.nat_item.set_text(s.tray_preset_natural);
            self.bal_item.set_text(s.tray_preset_balanced);
            self.str_item.set_text(s.tray_preset_strong);
            self.quit_item.set_text(s.tray_quit);
            self.last_lang = Some(lang);
            // Force tooltip refresh on language change
            self.last_icon_state = None;
        }

        // Update hotkey hint text on Mute/Bypass menu items
        let mute_label = if cfg.hotkeys_enabled {
            format!("{} ({})", s.tray_mute, cfg.hotkey_mute.display())
        } else {
            s.tray_mute.to_string()
        };
        let bypass_label = if cfg.hotkeys_enabled {
            format!("{} ({})", s.tray_bypass, cfg.hotkey_bypass.display())
        } else {
            s.tray_bypass.to_string()
        };
        self.mute_item.set_text(mute_label);
        self.bypass_item.set_text(bypass_label);

        self.mute_item.set_checked(cfg.muted);
        self.bypass_item.set_checked(cfg.bypass);
        self.nat_item
            .set_checked(!cfg.bypass && cfg.preset == SuppressionPreset::Natural);
        self.bal_item
            .set_checked(!cfg.bypass && cfg.preset == SuppressionPreset::Balanced);
        self.str_item
            .set_checked(!cfg.bypass && cfg.preset == SuppressionPreset::Strong);

        let icon_state = if cfg.muted {
            IconState::Muted
        } else if cfg.bypass {
            IconState::Bypass
        } else {
            IconState::Active
        };

        if self.last_icon_state != Some(icon_state) {
            if let Some(ref tray) = self.tray {
                let (icon, tip) = match icon_state {
                    IconState::Active => (self.active_icon.clone(), s.tray_tip_active),
                    IconState::Bypass => (self.bypass_icon.clone(), s.tray_tip_bypass),
                    IconState::Muted => (self.muted_icon.clone(), s.tray_tip_muted),
                };
                let _ = tray.set_icon(Some(icon));
                let _ = tray.set_tooltip(Some(tip));
            }
            self.last_icon_state = Some(icon_state);
        }
    }

    fn sync_hotkeys(&mut self, cfg: &AppConfig) {
        let desired = (
            cfg.hotkeys_enabled,
            cfg.hotkey_bypass.clone(),
            cfg.hotkey_mute.clone(),
        );
        if self.registered_hk.as_ref() == Some(&desired) {
            return;
        }
        self.unregister_hotkeys();

        let mut status = HotkeyStatus {
            bypass_ok: true,
            mute_ok: true,
        };

        if cfg.hotkeys_enabled {
            if let Some((mods, vk)) = cfg.hotkey_bypass.to_win32() {
                let ok = unsafe {
                    win32::RegisterHotKey(self.ipc_hwnd, win32::HOTKEY_ID_BYPASS, mods, vk) != 0
                };
                self.bypass_hk_registered = ok;
                status.bypass_ok = ok;
                if ok {
                    logger::info(&format!(
                        "Registered global Bypass hotkey: {}",
                        cfg.hotkey_bypass.display()
                    ));
                } else {
                    logger::warn(&format!(
                        "Conflict registering global Bypass hotkey: {}",
                        cfg.hotkey_bypass.display()
                    ));
                }
            } else {
                status.bypass_ok = false;
            }

            if cfg.hotkey_mute == cfg.hotkey_bypass {
                status.mute_ok = false;
                logger::warn("Mute hotkey matches Bypass hotkey; skipping duplicate registration");
            } else if let Some((mods, vk)) = cfg.hotkey_mute.to_win32() {
                let ok = unsafe {
                    win32::RegisterHotKey(self.ipc_hwnd, win32::HOTKEY_ID_MUTE, mods, vk) != 0
                };
                self.mute_hk_registered = ok;
                status.mute_ok = ok;
                if ok {
                    logger::info(&format!(
                        "Registered global Mute hotkey: {}",
                        cfg.hotkey_mute.display()
                    ));
                } else {
                    logger::warn(&format!(
                        "Conflict registering global Mute hotkey: {}",
                        cfg.hotkey_mute.display()
                    ));
                }
            } else {
                status.mute_ok = false;
            }
        } else {
            logger::info("Global hotkeys disabled");
        }

        if let Ok(mut g) = self.hotkey_status.lock() {
            *g = status;
        }
        self.registered_hk = Some(desired);
    }

    fn unregister_hotkeys(&mut self) {
        if self.bypass_hk_registered {
            unsafe {
                let _ = win32::UnregisterHotKey(self.ipc_hwnd, win32::HOTKEY_ID_BYPASS);
            }
            self.bypass_hk_registered = false;
        }
        if self.mute_hk_registered {
            unsafe {
                let _ = win32::UnregisterHotKey(self.ipc_hwnd, win32::HOTKEY_ID_MUTE);
            }
            self.mute_hk_registered = false;
        }
    }

    fn toggle_window_visible(&self) {
        let next = !self.visible.fetch_xor(true, Ordering::SeqCst);
        let h = self.app_hwnd.load(Ordering::SeqCst);
        if next {
            win32::show_window(h);
        } else {
            win32::hide_window(h);
        }
        let _ = self.cmd_tx.send(TrayCommand::SyncVisible(next));
        self.ctx.request_repaint();
    }

    fn force_show_window(&self) {
        self.visible.store(true, Ordering::SeqCst);
        let h = self.app_hwnd.load(Ordering::SeqCst);
        win32::show_window(h);
        let _ = self.cmd_tx.send(TrayCommand::SyncVisible(true));
        self.ctx.request_repaint();
    }

    fn toggle_bypass(&mut self, source: &str) {
        let updated = if let Ok(mut guard) = self.shared_cfg.lock() {
            guard.bypass = !guard.bypass;
            self.audio_handle.update_dsp_config(guard.clone());
            guard.save();
            logger::info(&format!("Bypass toggled -> {} ({source})", guard.bypass));
            Some(guard.clone())
        } else {
            None
        };
        if let Some(cfg) = updated {
            self.apply_visuals(&cfg);
        }
        let _ = self.cmd_tx.send(TrayCommand::ConfigChanged);
        self.ctx.request_repaint();
    }

    fn toggle_mute(&mut self, source: &str) {
        let updated = if let Ok(mut guard) = self.shared_cfg.lock() {
            guard.muted = !guard.muted;
            self.audio_handle.update_dsp_config(guard.clone());
            guard.save();
            logger::info(&format!("Mute toggled -> {} ({source})", guard.muted));
            Some(guard.clone())
        } else {
            None
        };
        if let Some(cfg) = updated {
            self.apply_visuals(&cfg);
        }
        let _ = self.cmd_tx.send(TrayCommand::ConfigChanged);
        self.ctx.request_repaint();
    }

    fn apply_preset(&mut self, preset: SuppressionPreset) {
        let updated = if let Ok(mut guard) = self.shared_cfg.lock() {
            guard.apply_preset(preset);
            guard.bypass = false;
            self.audio_handle.update_dsp_config(guard.clone());
            guard.save();
            logger::info(&format!("Preset changed via tray -> {:?}", preset));
            Some(guard.clone())
        } else {
            None
        };
        if let Some(cfg) = updated {
            self.apply_visuals(&cfg);
        }
        let _ = self.cmd_tx.send(TrayCommand::ConfigChanged);
        self.ctx.request_repaint();
    }

    fn begin_shutdown(&mut self, from_tray_menu: bool) {
        if self.shutting_down {
            return;
        }
        self.shutting_down = true;
        self.unregister_hotkeys();
        // Drop TrayIcon right away so Windows removes the taskbar icon immediately (no ghost icon).
        self.tray = None;
        if from_tray_menu {
            logger::info("Quit requested from system tray menu");
            self.allow_exit.store(true, Ordering::SeqCst);
            self.audio_handle.request_shutdown();
            let _ = self.cmd_tx.send(TrayCommand::Quit);
            win32::post_close(self.app_hwnd.load(Ordering::SeqCst));
            self.ctx.request_repaint();
            thread::spawn(|| {
                thread::sleep(Duration::from_millis(600));
                std::process::exit(0);
            });
        }
        unsafe {
            let _ = win32::DestroyWindow(self.ipc_hwnd);
            win32::PostQuitMessage(0);
        }
    }

    fn drain_queues(&mut self) {
        while let Ok(ctrl) = self.ctrl_rx.try_recv() {
            match ctrl {
                TrayCtrl::Sync(cfg) => {
                    self.sync_hotkeys(&cfg);
                    self.apply_visuals(&cfg);
                }
                TrayCtrl::Shutdown => {
                    self.begin_shutdown(false);
                    return;
                }
            }
        }

        while let Ok(ev) = self.menu_rx.try_recv() {
            if ev.id == self.show_id {
                self.toggle_window_visible();
            } else if ev.id == self.mute_id {
                self.toggle_mute("tray");
            } else if ev.id == self.bypass_id {
                self.toggle_bypass("tray");
            } else if ev.id == self.nat_id {
                self.apply_preset(SuppressionPreset::Natural);
            } else if ev.id == self.bal_id {
                self.apply_preset(SuppressionPreset::Balanced);
            } else if ev.id == self.str_id {
                self.apply_preset(SuppressionPreset::Strong);
            } else if ev.id == self.quit_id {
                self.begin_shutdown(true);
                return;
            }
        }

        while let Ok(ev) = self.tray_rx.try_recv() {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = ev
            {
                self.toggle_window_visible();
            }
        }
    }
}

#[cfg(target_os = "windows")]
thread_local! {
    static TRAY_STATE: RefCell<Option<TrayThreadState>> = const { RefCell::new(None) };
}

#[cfg(target_os = "windows")]
unsafe extern "system" fn ipc_wnd_proc(
    hwnd: isize,
    msg: u32,
    w_param: usize,
    l_param: isize,
) -> isize {
    match msg {
        win32::WM_APP_WAKE => {
            TRAY_STATE.with(|cell| {
                if let Ok(mut opt) = cell.try_borrow_mut() {
                    if let Some(state) = opt.as_mut() {
                        state.drain_queues();
                    }
                }
            });
            0
        }
        win32::WM_APP_SHOW => {
            TRAY_STATE.with(|cell| {
                if let Ok(opt) = cell.try_borrow() {
                    if let Some(state) = opt.as_ref() {
                        state.force_show_window();
                    }
                }
            });
            0
        }
        win32::WM_HOTKEY => {
            let id = w_param as i32;
            TRAY_STATE.with(|cell| {
                if let Ok(mut opt) = cell.try_borrow_mut() {
                    if let Some(state) = opt.as_mut() {
                        if id == win32::HOTKEY_ID_BYPASS {
                            state.toggle_bypass("hotkey");
                        } else if id == win32::HOTKEY_ID_MUTE {
                            state.toggle_mute("hotkey");
                        }
                    }
                }
            });
            0
        }
        _ => win32::DefWindowProcW(hwnd, msg, w_param, l_param),
    }
}

pub struct TrayController {
    ctrl_tx: Sender<TrayCtrl>,
    ipc_hwnd: isize,
    hotkey_status: Arc<Mutex<HotkeyStatus>>,
    join: Option<JoinHandle<()>>,
    pub rx: Receiver<TrayCommand>,
}

impl TrayController {
    #[cfg(target_os = "windows")]
    pub fn new(
        ctx: egui::Context,
        shared_cfg: Arc<Mutex<AppConfig>>,
        audio_handle: AudioControlHandle,
        visible: Arc<AtomicBool>,
        allow_exit: Arc<AtomicBool>,
        app_hwnd: Arc<AtomicIsize>,
        initial_cfg: AppConfig,
    ) -> Result<Self, String> {
        let (cmd_tx, cmd_rx) = unbounded::<TrayCommand>();
        let (ctrl_tx, ctrl_rx) = unbounded::<TrayCtrl>();
        let (init_tx, init_rx) = bounded::<Result<isize, String>>(1);
        let hotkey_status = Arc::new(Mutex::new(HotkeyStatus {
            bypass_ok: true,
            mute_ok: true,
        }));
        let hk_clone = Arc::clone(&hotkey_status);

        let join = thread::Builder::new()
            .name("win32-tray-thread".to_string())
            .spawn(move || {
                let ipc_hwnd = match win32::create_ipc_window(ipc_wnd_proc) {
                    Ok(h) => h,
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };

                let lang = initial_cfg.effective_language();
                let s = strings(lang);
                let menu = Menu::new();
                let show_item = MenuItem::new(s.tray_show_hide, true, None);
                let mute_item = CheckMenuItem::new(s.tray_mute, true, initial_cfg.muted, None);
                let bypass_item =
                    CheckMenuItem::new(s.tray_bypass, true, initial_cfg.bypass, None);
                let nat_item = CheckMenuItem::new(
                    s.tray_preset_natural,
                    true,
                    !initial_cfg.bypass && initial_cfg.preset == SuppressionPreset::Natural,
                    None,
                );
                let bal_item = CheckMenuItem::new(
                    s.tray_preset_balanced,
                    true,
                    !initial_cfg.bypass && initial_cfg.preset == SuppressionPreset::Balanced,
                    None,
                );
                let str_item = CheckMenuItem::new(
                    s.tray_preset_strong,
                    true,
                    !initial_cfg.bypass && initial_cfg.preset == SuppressionPreset::Strong,
                    None,
                );
                let quit_item = MenuItem::new(s.tray_quit, true, None);

                let _ = menu.append_items(&[
                    &show_item,
                    &PredefinedMenuItem::separator(),
                    &mute_item,
                    &bypass_item,
                    &PredefinedMenuItem::separator(),
                    &nat_item,
                    &bal_item,
                    &str_item,
                    &PredefinedMenuItem::separator(),
                    &quit_item,
                ]);

                let active_icon = generate_tray_icon(IconState::Active);
                let bypass_icon = generate_tray_icon(IconState::Bypass);
                let muted_icon = generate_tray_icon(IconState::Muted);
                let start_icon = if initial_cfg.muted {
                    muted_icon.clone()
                } else if initial_cfg.bypass {
                    bypass_icon.clone()
                } else {
                    active_icon.clone()
                };

                let tray = match TrayIconBuilder::new()
                    .with_menu(Box::new(menu))
                    .with_tooltip(s.tray_tip_active)
                    .with_icon(start_icon)
                    .build()
                {
                    Ok(t) => t,
                    Err(e) => {
                        unsafe {
                            let _ = win32::DestroyWindow(ipc_hwnd);
                        }
                        let _ = init_tx.send(Err(format!("TrayIconBuilder failed: {e}")));
                        return;
                    }
                };

                let (menu_tx, menu_rx) = unbounded::<MenuEvent>();
                let (tray_tx, tray_rx) = unbounded::<TrayIconEvent>();

                MenuEvent::set_event_handler(Some(move |ev: MenuEvent| {
                    let _ = menu_tx.send(ev);
                    unsafe {
                        let _ = win32::PostMessageW(ipc_hwnd, win32::WM_APP_WAKE, 0, 0);
                    }
                }));
                TrayIconEvent::set_event_handler(Some(move |ev: TrayIconEvent| {
                    let _ = tray_tx.send(ev);
                    unsafe {
                        let _ = win32::PostMessageW(ipc_hwnd, win32::WM_APP_WAKE, 0, 0);
                    }
                }));

                let show_id = show_item.id().clone();
                let mute_id = mute_item.id().clone();
                let bypass_id = bypass_item.id().clone();
                let nat_id = nat_item.id().clone();
                let bal_id = bal_item.id().clone();
                let str_id = str_item.id().clone();
                let quit_id = quit_item.id().clone();

                let mut state = TrayThreadState {
                    ipc_hwnd,
                    tray: Some(tray),
                    active_icon,
                    bypass_icon,
                    muted_icon,
                    last_icon_state: None,
                    last_lang: None,
                    show_item,
                    mute_item,
                    bypass_item,
                    nat_item,
                    bal_item,
                    str_item,
                    quit_item,
                    show_id,
                    mute_id,
                    bypass_id,
                    nat_id,
                    bal_id,
                    str_id,
                    quit_id,
                    ctrl_rx,
                    menu_rx,
                    tray_rx,
                    cmd_tx,
                    ctx,
                    shared_cfg,
                    audio_handle,
                    visible,
                    allow_exit,
                    app_hwnd,
                    hotkey_status: hk_clone,
                    registered_hk: None,
                    bypass_hk_registered: false,
                    mute_hk_registered: false,
                    shutting_down: false,
                };

                state.sync_hotkeys(&initial_cfg);
                state.apply_visuals(&initial_cfg);

                TRAY_STATE.with(|cell| {
                    *cell.borrow_mut() = Some(state);
                });

                let _ = init_tx.send(Ok(ipc_hwnd));

                unsafe {
                    let mut msg = std::mem::zeroed::<win32::Msg>();
                    while win32::GetMessageW(&mut msg, 0, 0, 0) > 0 {
                        let _ = win32::TranslateMessage(&msg);
                        let _ = win32::DispatchMessageW(&msg);
                    }
                }

                MenuEvent::set_event_handler::<fn(MenuEvent)>(None);
                TrayIconEvent::set_event_handler::<fn(TrayIconEvent)>(None);
                TRAY_STATE.with(|cell| {
                    if let Some(mut st) = cell.borrow_mut().take() {
                        st.unregister_hotkeys();
                        st.tray = None;
                    }
                });
            })
            .map_err(|e| format!("Failed to spawn win32-tray-thread: {e}"))?;

        let ipc_hwnd = match init_rx.recv() {
            Ok(Ok(h)) => h,
            Ok(Err(e)) => {
                let _ = join.join();
                return Err(e);
            }
            Err(_) => {
                let _ = join.join();
                return Err("win32-tray-thread exited during init".to_string());
            }
        };

        Ok(Self {
            ctrl_tx,
            ipc_hwnd,
            hotkey_status,
            join: Some(join),
            rx: cmd_rx,
        })
    }

    #[cfg(not(target_os = "windows"))]
    pub fn new(
        _ctx: egui::Context,
        _shared_cfg: Arc<Mutex<AppConfig>>,
        _audio_handle: AudioControlHandle,
        _visible: Arc<AtomicBool>,
        _allow_exit: Arc<AtomicBool>,
        _app_hwnd: Arc<AtomicIsize>,
        _initial_cfg: AppConfig,
    ) -> Result<Self, String> {
        Err("System tray thread is only supported on Windows".to_string())
    }

    pub fn sync(&self, cfg: &AppConfig) {
        let _ = self.ctrl_tx.send(TrayCtrl::Sync(cfg.clone()));
        #[cfg(target_os = "windows")]
        if self.ipc_hwnd != 0 {
            unsafe {
                let _ = win32::PostMessageW(self.ipc_hwnd, win32::WM_APP_WAKE, 0, 0);
            }
        }
    }

    pub fn hotkey_status(&self) -> HotkeyStatus {
        self.hotkey_status
            .lock()
            .map(|g| *g)
            .unwrap_or(HotkeyStatus {
                bypass_ok: true,
                mute_ok: true,
            })
    }
}

impl Drop for TrayController {
    fn drop(&mut self) {
        let _ = self.ctrl_tx.send(TrayCtrl::Shutdown);
        #[cfg(target_os = "windows")]
        if self.ipc_hwnd != 0 {
            unsafe {
                let _ = win32::PostMessageW(self.ipc_hwnd, win32::WM_APP_WAKE, 0, 0);
            }
        }
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}
