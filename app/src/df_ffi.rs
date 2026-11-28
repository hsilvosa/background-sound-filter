//! Dynamic FFI bindings to the official Rust libDF shared library (`deepfilter.dll`).

use std::ffi::{c_char, c_float, c_void, CString};
use std::path::{Path, PathBuf};

use libloading::{Library, Symbol};

type DfCreateFn = unsafe extern "C" fn(*const c_char, c_float, *const c_char) -> *mut c_void;
type DfGetFrameLengthFn = unsafe extern "C" fn(*mut c_void) -> usize;
type DfSetAttenLimFn = unsafe extern "C" fn(*mut c_void, c_float);
type DfSetPostFilterBetaFn = unsafe extern "C" fn(*mut c_void, c_float);
type DfProcessFrameFn = unsafe extern "C" fn(*mut c_void, *mut c_float, *mut c_float) -> c_float;
type DfFreeFn = unsafe extern "C" fn(*mut c_void);

pub struct RuntimeAssets {
    pub dll_path: PathBuf,
    pub model_path: PathBuf,
}

/// Locate `deepfilter.dll` and `DeepFilterNet3_onnx.tar.gz` beside the executable
/// or in the development `.venv` fallback paths.
pub fn locate_runtime_assets() -> Result<RuntimeAssets, String> {
    let mut candidate_dirs: Vec<PathBuf> = Vec::new();

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(dir) = exe_path.parent() {
            candidate_dirs.push(dir.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidate_dirs.push(cwd.clone());
        candidate_dirs.push(cwd.join("dist").join("VoiceClean"));
    }

    let mut dll_path: Option<PathBuf> = None;
    let mut model_path: Option<PathBuf> = None;

    for dir in &candidate_dirs {
        let dll = dir.join("deepfilter.dll");
        let mdl = dir.join("DeepFilterNet3_onnx.tar.gz");
        if dll_path.is_none() && dll.is_file() {
            dll_path = Some(dll);
        }
        if model_path.is_none() && mdl.is_file() {
            model_path = Some(mdl);
        }
    }

    // Development fallback: look into ../.venv or ./.venv deepfilternet_slim wheel install
    if dll_path.is_none() || model_path.is_none() {
        let mut dev_roots = Vec::new();
        if let Ok(cwd) = std::env::current_dir() {
            dev_roots.push(cwd.clone());
            if let Some(p) = cwd.parent() {
                dev_roots.push(p.to_path_buf());
            }
        }
        if let Ok(exe_path) = std::env::current_exe() {
            for anc in exe_path.ancestors().take(5) {
                dev_roots.push(anc.to_path_buf());
            }
        }

        for root in dev_roots {
            let slim = root
                .join(".venv")
                .join("Lib")
                .join("site-packages")
                .join("deepfilternet_slim");
            let dll = slim.join("_native").join("deepfilter.dll");
            let mdl = slim.join("_models").join("DeepFilterNet3_onnx.tar.gz");
            if dll_path.is_none() && dll.is_file() {
                dll_path = Some(dll);
            }
            if model_path.is_none() && mdl.is_file() {
                model_path = Some(mdl);
            }
        }
    }

    match (dll_path, model_path) {
        (Some(dll), Some(model)) => Ok(RuntimeAssets {
            dll_path: dll,
            model_path: model,
        }),
        (dll, model) => Err(format!(
            "Faltan binarios de DeepFilterNet3 (dll={:?}, model={:?}). Coloca deepfilter.dll y DeepFilterNet3_onnx.tar.gz junto a voiceclean.exe.",
            dll, model
        )),
    }
}

pub struct DeepFilterEngine {
    _lib: Library,
    state: *mut c_void,
    pub frame_length: usize,
    fn_set_atten_lim: DfSetAttenLimFn,
    fn_set_post_filter_beta: DfSetPostFilterBetaFn,
    fn_process_frame: DfProcessFrameFn,
    fn_free: DfFreeFn,
}

// `DFState` is strictly owned by a single DSP thread after creation.
unsafe impl Send for DeepFilterEngine {}

impl DeepFilterEngine {
    pub fn new(atten_lim_db: f32, post_filter_beta: f32) -> Result<Self, String> {
        let assets = locate_runtime_assets()?;
        Self::from_paths(&assets.dll_path, &assets.model_path, atten_lim_db, post_filter_beta)
    }

    pub fn from_paths(
        dll_path: &Path,
        model_path: &Path,
        atten_lim_db: f32,
        post_filter_beta: f32,
    ) -> Result<Self, String> {
        let lib = unsafe { Library::new(dll_path) }
            .map_err(|e| format!("No se pudo cargar {}: {e}", dll_path.display()))?;

        let fn_create: DfCreateFn = unsafe {
            let sym: Symbol<DfCreateFn> = lib
                .get(b"df_create\0")
                .map_err(|e| format!("Simbolo df_create no encontrado: {e}"))?;
            *sym
        };
        let fn_get_frame_length: DfGetFrameLengthFn = unsafe {
            let sym: Symbol<DfGetFrameLengthFn> = lib
                .get(b"df_get_frame_length\0")
                .map_err(|e| format!("Simbolo df_get_frame_length no encontrado: {e}"))?;
            *sym
        };
        let fn_set_atten_lim: DfSetAttenLimFn = unsafe {
            let sym: Symbol<DfSetAttenLimFn> = lib
                .get(b"df_set_atten_lim\0")
                .map_err(|e| format!("Simbolo df_set_atten_lim no encontrado: {e}"))?;
            *sym
        };
        let fn_set_post_filter_beta: DfSetPostFilterBetaFn = unsafe {
            let sym: Symbol<DfSetPostFilterBetaFn> = lib
                .get(b"df_set_post_filter_beta\0")
                .map_err(|e| format!("Simbolo df_set_post_filter_beta no encontrado: {e}"))?;
            *sym
        };
        let fn_process_frame: DfProcessFrameFn = unsafe {
            let sym: Symbol<DfProcessFrameFn> = lib
                .get(b"df_process_frame\0")
                .map_err(|e| format!("Simbolo df_process_frame no encontrado: {e}"))?;
            *sym
        };
        let fn_free: DfFreeFn = unsafe {
            let sym: Symbol<DfFreeFn> = lib
                .get(b"df_free\0")
                .map_err(|e| format!("Simbolo df_free no encontrado: {e}"))?;
            *sym
        };

        let model_str = model_path
            .to_str()
            .ok_or_else(|| "Ruta del modelo no es UTF-8 valido".to_string())?;
        let c_model = CString::new(model_str)
            .map_err(|e| format!("Ruta del modelo invalida: {e}"))?;

        let state = unsafe { fn_create(c_model.as_ptr(), atten_lim_db, std::ptr::null()) };
        if state.is_null() {
            return Err(format!("df_create devolvio NULL para {}", model_path.display()));
        }

        let frame_length = unsafe { fn_get_frame_length(state) };
        if post_filter_beta != 0.0 {
            unsafe { fn_set_post_filter_beta(state, post_filter_beta) };
        }

        Ok(Self {
            _lib: lib,
            state,
            frame_length,
            fn_set_atten_lim,
            fn_set_post_filter_beta,
            fn_process_frame,
            fn_free,
        })
    }

    pub fn set_atten_lim(&mut self, lim_db: f32) {
        unsafe { (self.fn_set_atten_lim)(self.state, lim_db) };
    }

    pub fn set_post_filter_beta(&mut self, beta: f32) {
        unsafe { (self.fn_set_post_filter_beta)(self.state, beta) };
    }

    pub fn process_frame(&mut self, input: &mut [f32], output: &mut [f32]) -> f32 {
        debug_assert_eq!(input.len(), self.frame_length);
        debug_assert_eq!(output.len(), self.frame_length);
        unsafe { (self.fn_process_frame)(self.state, input.as_mut_ptr(), output.as_mut_ptr()) }
    }
}

impl Drop for DeepFilterEngine {
    fn drop(&mut self) {
        if !self.state.is_null() {
            unsafe { (self.fn_free)(self.state) };
            self.state = std::ptr::null_mut();
        }
    }
}
