//! Runtime-owned capability contract (schema 1). Unlisted switches are
//! unknown, not unsupported. This describes configuration readers, not
//! whether the machine's GPU/driver/DLLs can use a feature successfully.
fn declarations() -> std::collections::BTreeMap<&'static str, bool> {
    let windows = cfg!(windows);
    let diagnostics = cfg!(all(windows, feature = "diagnostics"));
    let mut switches = std::collections::BTreeMap::new();
    // Verified readers: GPU panel, pipeline, frame, pipeline book.
    for key in ["SCARLETT_PANEL", "SCARLETT_BVH_BUILDER", "SCARLETT_FPS_CAP", "SCARLETT_PIPELINE_BOOK"] {
        switches.insert(key, windows);
    }
    // Loader resolution and HLE input/prefetch readers.
    for key in ["SCARLETT_OUTPUT", "SCARLETT_RENDER_SCALE", "SCARLETT_UPSCALER", "SCARLETT_OWN_UPSCALER",
        "SCARLETT_MOUSE_LOOK", "SCARLETT_PC_NATIVE_INPUT", "SCARLETT_PREFETCH"] {
        switches.insert(key, windows);
    }
    // Same feature gates as capture, copystat and logging::profile_enabled.
    for key in ["SCARLETT_CAPTURE_LOG", "SCARLETT_CAPTURE_LOG_ONLY", "SCARLETT_COPY_MODE", "SCARLETT_CPU_PROFILE", "SCARLETT_GPU_PROFILE", "SCARLETT_CARD_SPANS"] {
        switches.insert(key, diagnostics);
    }
    switches
}
pub fn json() -> String {
    let entries = declarations().into_iter()
        .map(|(key, value)| format!("\"{key}\":{value}"))
        .collect::<Vec<_>>().join(",");
    format!("{{\"schema_version\":1,\"runtime_version\":\"{}\",\"switches\":{{{entries}}}}}", env!("CARGO_PKG_VERSION"))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn report_matches_build_configuration() {
        let map = declarations();
        assert_eq!(map.get("SCARLETT_PANEL"), Some(&cfg!(windows)));
        assert_eq!(map.get("SCARLETT_CAPTURE_LOG"), Some(&cfg!(all(windows, feature = "diagnostics"))));
        assert!(!map.contains_key("SCARLETT_UNREGISTERED_FUTURE_SWITCH"));
        assert!(json().contains("\"schema_version\":1"));
    }
}
