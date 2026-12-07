//! Persistent configuration, global hotkey specs, and Windows autostart registry helper.

use std::fs;
use std::path::PathBuf;

use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use winreg::enums::{HKEY_CURRENT_USER, KEY_READ, KEY_WRITE};
use winreg::RegKey;

use crate::i18n::{detect_system_language, UiLanguage};

const RUN_KEY_PATH: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
const APP_VALUE_NAME: &str = "VoiceClean";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SuppressionPreset {
    Natural,
    Balanced,
    Strong,
}

impl SuppressionPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Natural => "Natural",
            Self::Balanced => "Balanced",
            Self::Strong => "Strong",
        }
    }

    pub fn atten_lim_db(self) -> f32 {
        match self {
            Self::Natural => 35.0,
            Self::Balanced => 60.0,
            Self::Strong => 100.0,
        }
    }

    pub fn post_filter_beta(self) -> f32 {
        match self {
            Self::Natural => 0.0,
            Self::Balanced => 0.02,
            Self::Strong => 0.03,
        }
    }

    pub fn default_soft_gate(self) -> bool {
        matches!(self, Self::Strong)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HotkeySpec {
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
    pub key: String,
}

impl Default for HotkeySpec {
    fn default() -> Self {
        Self::default_bypass()
    }
}

impl HotkeySpec {
    pub fn default_bypass() -> Self {
        Self {
            ctrl: true,
            alt: true,
            shift: false,
            key: "B".to_string(),
        }
    }

    pub fn default_mute() -> Self {
        Self {
            ctrl: true,
            alt: true,
            shift: false,
            key: "M".to_string(),
        }
    }

    pub fn display(&self) -> String {
        let mut parts: Vec<&str> = Vec::with_capacity(4);
        if self.ctrl {
            parts.push("Ctrl");
        }
        if self.alt {
            parts.push("Alt");
        }
        if self.shift {
            parts.push("Shift");
        }
        let k = self.key.trim();
        if !k.is_empty() {
            parts.push(k);
        }
        parts.join("+")
    }

    /// Returns `(modifiers, virtual_key)` for Win32 `RegisterHotKey` (includes `MOD_NOREPEAT`).
    pub fn to_win32(&self) -> Option<(u32, u32)> {
        const MOD_ALT: u32 = 0x0001;
        const MOD_CONTROL: u32 = 0x0002;
        const MOD_SHIFT: u32 = 0x0004;
        const MOD_NOREPEAT: u32 = 0x4000;

        let mut mods = MOD_NOREPEAT;
        if self.ctrl {
            mods |= MOD_CONTROL;
        }
        if self.alt {
            mods |= MOD_ALT;
        }
        if self.shift {
            mods |= MOD_SHIFT;
        }
        // Require at least one modifier for letter/digit keys so normal typing is never intercepted.
        let k = self.key.trim().to_ascii_uppercase();
        let vk = match k.as_str() {
            s if s.len() == 1 => {
                let b = s.as_bytes()[0];
                if b.is_ascii_uppercase() || b.is_ascii_digit() {
                    if !self.ctrl && !self.alt && !self.shift {
                        return None;
                    }
                    b as u32
                } else {
                    return None;
                }
            }
            "F1" => 0x70,
            "F2" => 0x71,
            "F3" => 0x72,
            "F4" => 0x73,
            "F5" => 0x74,
            "F6" => 0x75,
            "F7" => 0x76,
            "F8" => 0x77,
            "F9" => 0x78,
            "F10" => 0x79,
            "F11" => 0x7A,
            "F12" => 0x7B,
            _ => return None,
        };
        Some((mods, vk))
    }

    pub fn normalize(&mut self, fallback_key: &str) {
        let up = self.key.trim().to_ascii_uppercase();
        if Self::available_keys().contains(&up.as_str()) {
            self.key = up;
        } else {
            self.key = fallback_key.to_string();
        }
        // Ensure non-function keys always have at least one modifier
        if !self.key.starts_with('F') && !self.ctrl && !self.alt && !self.shift {
            self.ctrl = true;
            self.alt = true;
        }
    }

    pub fn available_keys() -> &'static [&'static str] {
        &[
            "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q",
            "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "0", "1", "2", "3", "4", "5", "6", "7",
            "8", "9", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12",
        ]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub input_device: Option<String>,
    pub output_device: Option<String>,
    pub monitor_device: Option<String>,
    pub monitor_enabled: bool,
    pub preset: SuppressionPreset,
    pub atten_lim_db: f32,
    pub post_filter_beta: f32,
    pub hpf_enabled: bool,
    pub soft_gate_enabled: bool,
    pub soft_gate_floor_db: f32,
    pub soft_gate_hold_ms: u32,
    pub soft_gate_thresh_db: f32,
    pub gain_db: f32,
    pub bypass: bool,
    pub muted: bool,
    pub low_latency_wasapi: bool,
    pub hotkeys_enabled: bool,
    pub hotkey_bypass: HotkeySpec,
    pub hotkey_mute: HotkeySpec,
    pub language: Option<UiLanguage>,
    pub start_minimized: bool,
    pub autostart_windows: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        let preset = SuppressionPreset::Balanced;
        Self {
            input_device: None,
            output_device: None,
            monitor_device: None,
            monitor_enabled: false,
            preset,
            atten_lim_db: preset.atten_lim_db(),
            post_filter_beta: preset.post_filter_beta(),
            hpf_enabled: true,
            soft_gate_enabled: preset.default_soft_gate(),
            soft_gate_floor_db: -18.0,
            soft_gate_hold_ms: 350,
            soft_gate_thresh_db: -45.0,
            gain_db: 0.0,
            bypass: false,
            muted: false,
            low_latency_wasapi: true,
            hotkeys_enabled: true,
            hotkey_bypass: HotkeySpec::default_bypass(),
            hotkey_mute: HotkeySpec::default_mute(),
            language: None,
            start_minimized: false,
            autostart_windows: false,
        }
    }
}

impl AppConfig {
    pub fn effective_language(&self) -> UiLanguage {
        self.language.unwrap_or_else(detect_system_language)
    }

    pub fn apply_preset(&mut self, preset: SuppressionPreset) {
        self.preset = preset;
        self.atten_lim_db = preset.atten_lim_db();
        self.post_filter_beta = preset.post_filter_beta();
        self.soft_gate_enabled = preset.default_soft_gate();
    }

    pub fn reset_advanced_defaults(&mut self) {
        let p = self.preset;
        self.apply_preset(p);
        self.hpf_enabled = true;
        self.soft_gate_floor_db = -18.0;
        self.soft_gate_hold_ms = 350;
        self.soft_gate_thresh_db = -45.0;
        self.gain_db = 0.0;
        self.low_latency_wasapi = true;
        self.hotkeys_enabled = true;
        self.hotkey_bypass = HotkeySpec::default_bypass();
        self.hotkey_mute = HotkeySpec::default_mute();
    }

    pub fn clamp_all(&mut self) {
        self.atten_lim_db = self.atten_lim_db.clamp(10.0, 100.0);
        self.post_filter_beta = self.post_filter_beta.clamp(0.0, 0.08);
        self.gain_db = self.gain_db.clamp(-12.0, 18.0);
        self.soft_gate_floor_db = self.soft_gate_floor_db.clamp(-40.0, -6.0);
        self.soft_gate_hold_ms = self.soft_gate_hold_ms.clamp(50, 1000);
        self.soft_gate_thresh_db = self.soft_gate_thresh_db.clamp(-65.0, -25.0);
        self.hotkey_bypass.normalize("B");
        self.hotkey_mute.normalize("M");
    }

    pub fn config_path() -> Option<PathBuf> {
        ProjectDirs::from("", "", "VoiceClean").map(|dirs| dirs.config_dir().join("config.json"))
    }

    pub fn load() -> Self {
        let Some(path) = Self::config_path() else {
            return Self::default();
        };
        let Ok(raw) = fs::read_to_string(&path) else {
            return Self::default();
        };
        let mut cfg: Self = serde_json::from_str(&raw).unwrap_or_default();
        cfg.clamp_all();
        cfg.autostart_windows = is_autostart_enabled();
        cfg
    }

    pub fn save(&self) {
        let Some(path) = Self::config_path() else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = fs::write(path, json);
        }
    }
}

pub fn is_autostart_enabled() -> bool {
    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    let Ok(key) = hkcu.open_subkey_with_flags(RUN_KEY_PATH, KEY_READ) else {
        return false;
    };
    key.get_value::<String, _>(APP_VALUE_NAME).is_ok()
}

pub fn set_autostart_enabled(enabled: bool) -> Result<(), String> {
    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    let (key, _) = hkcu
        .create_subkey_with_flags(RUN_KEY_PATH, KEY_WRITE)
        .map_err(|e| format!("Could not open autostart registry key: {e}"))?;

    if enabled {
        let exe = std::env::current_exe()
            .map_err(|e| format!("Could not determine executable path: {e}"))?;
        let val = format!("\"{}\"", exe.display());
        key.set_value(APP_VALUE_NAME, &val)
            .map_err(|e| format!("Could not write autostart registry value: {e}"))?;
    } else {
        let _ = key.delete_value(APP_VALUE_NAME);
    }
    Ok(())
}
