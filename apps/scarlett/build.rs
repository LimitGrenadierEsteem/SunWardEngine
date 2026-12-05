//! The Agility SDK opt-in (`D3D12SDKVersion`, `D3D12SDKPath` in `main.rs`) only works when the
//! executable exports both. lld-link exports `#[no_mangle]` statics of a program by itself;
//! MSVC's link.exe does not, and without them Windows 10 uses its inbox D3D12, which refuses the
//! root signatures the translator makes (heap directly indexed). Named here for every linker.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let icon = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap())
        .join("../../../assets/icon.ico");
    println!("cargo:rerun-if-changed={}", icon.display());

    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("windows-msvc") {
        println!("cargo:rustc-link-arg-bin=scarlett=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bin=scarlett=/EXPORT:D3D12SDKPath,DATA");
    } else if target.contains("windows-gnu") {
        // GNU executables do not export no_mangle statics automatically.
        // Export only the two Agility SDK data symbols, not every Rust symbol.
        let def = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap())
            .join("agility-exports.def");
        std::fs::write(&def, "EXPORTS\n D3D12SDKPath DATA\n D3D12SDKVersion DATA\n")
            .expect("could not write Agility export definition");
        println!("cargo:rustc-link-arg-bin=scarlett={}", def.display());
    }

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let runtime_version = std::env::var("CARGO_PKG_VERSION").unwrap();
        for (binary, description, version, numeric) in [
            (
                "scarlett",
                "SunWardEngine",
                runtime_version.as_str(),
                runtime_version.split('.').take(3).enumerate().fold(0u64, |v, (i, part)| v | (part.parse::<u64>().unwrap_or(0).min(65535) << (48 - i * 16))),
            ),
            (
                "sunward-benchmark",
                "Sunward Replay Benchmark",
                "12.3.0",
                0x000C_0003_0000_0000u64,
            ),
        ] {
            let mut res = winresource::WindowsResource::new();
            res.set_icon(icon.to_str().expect("icon path must be valid Unicode"))
                .set("ProductName", if binary == "scarlett" { "SunWardEngine" } else { "Sunward PC" })
                .set("FileDescription", description)
                .set("CompanyName", "Kayla's Systems")
                .set("InternalName", binary)
                .set("OriginalFilename", &if binary == "scarlett" { "SunWardEngine.exe".to_owned() } else { format!("{binary}.exe") })
                .set_version_info(winresource::VersionInfo::FILEVERSION, numeric)
                .set_version_info(winresource::VersionInfo::PRODUCTVERSION, numeric)
                .set("ProductVersion", &version)
                .set("FileVersion", &version)
                .set(
                    "LegalCopyright",
                    "Kayla's Systems; SunWardEngine project (GPL-3.0-or-later)",
                );
            // winresource 0.1.34 escapes apostrophes as \', which RC preserves.
            // Normalize only our branding, then compile the corrected generated file.
            let rc_path = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap())
                .join(format!("{binary}.rc"));
            res.write_resource_file(&rc_path)
                .expect("Windows resource script could not be generated");
            let rc_source = std::fs::read_to_string(&rc_path)
                .expect("Windows resource script could not be read");
            std::fs::write(
                &rc_path,
                rc_source.replace(r"Kayla\'s Systems", "Kayla's Systems"),
            )
            .expect("Windows resource script could not be corrected");
            res.set_resource_file(
                rc_path
                    .to_str()
                    .expect("resource path must be valid Unicode"),
            );
            if let Err(e) = res.compile_for(binary) {
                panic!("Windows resources not embedded: {e}");
            }
        }
    }
}
