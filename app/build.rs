fn main() {
    println!("cargo:rerun-if-changed=assets/voiceclean.ico");

    if cfg!(target_os = "windows") {
        let mut res = winres::WindowsResource::new();
        res.set_icon("assets/voiceclean.ico");
        res.set("ProductName", "VoiceClean");
        res.set(
            "FileDescription",
            "Real-time CPU Voice Noise Suppressor (DeepFilterNet 3)",
        );
        res.set("LegalCopyright", "MIT License - Copyright (c) 2026 Hugo Silvosa");
        if let Err(e) = res.compile() {
            println!("cargo:warning=winres icon embedding skipped: {e}");
        }
    }
}
