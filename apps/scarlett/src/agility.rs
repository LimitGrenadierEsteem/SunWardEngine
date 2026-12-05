//! Configure the documented executable Agility exports before the first D3D12 call.
use anyhow::{Context, Result, ensure};
use std::{
    ffi::CString,
    path::{Component, Path, PathBuf},
};

fn relative_sdk_path(exe_dir: &Path, sdk: &Path) -> Result<String> {
    let from: Vec<_> = exe_dir.components().collect();
    let to: Vec<_> = sdk.components().collect();
    let same = |a: &Component<'_>, b: &Component<'_>| {
        a.as_os_str()
            .to_string_lossy()
            .eq_ignore_ascii_case(&b.as_os_str().to_string_lossy())
    };
    let common = from.iter().zip(&to).take_while(|(a, b)| same(a, b)).count();
    ensure!(
        common >= 2,
        "Agility SDK must be on the same volume as the runtime"
    );
    let mut relative = PathBuf::new();
    for _ in common..from.len() {
        relative.push("..");
    }
    for c in &to[common..] {
        relative.push(c.as_os_str());
    }
    let mut value = relative
        .to_str()
        .context("SDK path must be Unicode")?
        .to_owned();
    // The Agility SDK export is an ANSI path. Reject ambiguous conversions.
    ensure!(value.is_ascii(), "Agility relative path must be ASCII");
    if value.is_empty() {
        value.push('.');
    }
    if !value.ends_with('\\') {
        value.push('\\');
    }
    Ok(value)
}

pub fn configure(selection: &str) -> Result<()> {
    let (version, dir) = selection
        .split_once('=')
        .context("d3d12-sdk expects VERSION=DIR")?;
    let version: u32 = version.parse().context("invalid Agility SDK version")?;
    ensure!(version > 0, "Agility SDK version must be positive");
    let dir = Path::new(dir);
    ensure!(dir.is_absolute(), "Agility SDK directory must be absolute");
    let dir = dir.canonicalize()?;
    ensure!(
        dir.join("D3D12Core.dll").is_file() && dir.join("d3d12SDKLayers.dll").is_file(),
        "Agility SDK core/layers are missing"
    );
    let exe = std::env::current_exe()?.canonicalize()?;
    let relative = relative_sdk_path(exe.parent().context("no executable directory")?, &dir)?;
    let path = CString::new(relative.as_bytes())?;
    #[cfg(windows)]
    scarlett_hle::agility::configure(version, &path)
        .context("could not apply the selected Agility SDK to global D3D12 state")?;
    #[cfg(not(windows))]
    anyhow::bail!("Agility SDK is supported only on Windows");
    eprintln!(
        "Agility SDK selected: version={version} directory={} relative={relative}",
        dir.display()
    );
    Ok(())
}
