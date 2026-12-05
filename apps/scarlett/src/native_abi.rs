//! Independent runtime preflight; the launcher is not a trust boundary.
use anyhow::{Context, Result, ensure};
use std::path::Path;

pub fn verify_bridge(id: &str, path: &Path) -> Result<()> {
    let required: &[&str] = match id {
        "gpu-memory" => &["NativeCreateUpload", "NativeReleaseUpload"],
        "storage" => &[
            "NativeStorageOpen",
            "NativeStorageClose",
            "NativeStorageCreateReader",
            "NativeStorageReleaseReader",
            "NativeStorageRead",
        ],
        "script-hook" => &[
            "SunwardHookAbi",
            "SunwardHookVersion",
            "SunwardHookInitialize",
            "SunwardHookTick",
            "SunwardHookShutdown",
            "SunwardHookLoadedCount",
            "SunwardHookGetStats",
            "SunwardHookGetModuleInfo",
            "SunwardHookConfigureMonitor",
            "SunwardHookPublishInput",
            "SunwardHookConfigureGameExecutable",
            "SunwardHookConfigureGameIntegration",
            "SunwardHookGetGameIdentity",
            "SunwardHookGetGameIntegration",
        ],
        _ => anyhow::bail!("unsupported native ABI: {id}"),
    };
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let image = scarlett_pe::ImageInfo::parse(&bytes).context("invalid native PE")?;
    ensure!(
        image.characteristics & 0x2000 != 0,
        "native backend is not a DLL"
    );
    for name in required {
        ensure!(
            image.exports.iter().any(|entry| {
                entry.name.as_deref() == Some(*name)
                    && entry.forward.is_none()
                    && entry.rva.is_some_and(|rva| {
                        image.sections.iter().any(|s| {
                            s.characteristics & 0x20000000 != 0
                                && rva
                                    .checked_sub(s.rva)
                                    .is_some_and(|offset| offset < s.backed_size())
                        })
                    })
            }),
            "{id}: missing executable export {name}"
        );
    }
    eprintln!(
        "Runtime ABI preflight: {id}, {} exports verified",
        required.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_and_unknown_backends_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("NativeGpuMemory.dll");
        std::fs::write(&path, b"not PE").unwrap();
        assert!(verify_bridge("gpu-memory", &path).is_err());
        assert!(verify_bridge("unknown", &path).is_err());
    }
    #[test]
    fn installed_bridge_contracts() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../libraries");
        if !root.is_dir() {
            return;
        }
        verify_bridge("gpu-memory", &root.join("NativeGpuMemory.dll")).unwrap();
        verify_bridge("storage", &root.join("NativeStorage.dll")).unwrap();
        assert!(verify_bridge("storage", &root.join("NativeGpuMemory.dll")).is_err());
    }
}
