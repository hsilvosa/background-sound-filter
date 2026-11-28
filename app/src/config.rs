//! Persistent configuration and Windows autostart registry helper.

use std::fs;
use std::path::PathBuf;

use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use winreg::enums::{HKEY_CURRENT_USER, KEY_READ, KEY_WRITE};
use winreg::RegKey;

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
    pub bypass: bool,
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
            bypass: false,
            start_minimized: false,
            autostart_windows: false,
        }
    }
}

impl AppConfig {
    pub fn apply_preset(&mut self, preset: SuppressionPreset) {
        self.preset = preset;
        self.atten_lim_db = preset.atten_lim_db();
        self.post_filter_beta = preset.post_filter_beta();
        self.soft_gate_enabled = preset.default_soft_gate();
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
        cfg.atten_lim_db = cfg.atten_lim_db.clamp(10.0, 100.0);
        cfg.post_filter_beta = cfg.post_filter_beta.clamp(0.0, 0.08);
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
        .map_err(|e| format!("No se pudo abrir el registro de inicio: {e}"))?;

    if enabled {
        let exe = std::env::current_exe()
            .map_err(|e| format!("No se pudo obtener la ruta del ejecutable: {e}"))?;
        let val = format!("\"{}\"", exe.display());
        key.set_value(APP_VALUE_NAME, &val)
            .map_err(|e| format!("No se pudo registrar inicio automatico: {e}"))?;
    } else {
        let _ = key.delete_value(APP_VALUE_NAME);
    }
    Ok(())
}
