//! Which imports do titles need, and which do we cover?

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use scarlett_hle::{HleResolver, HostPolicy};
use scarlett_loader::Provenance;
use scarlett_pe::{ImageInfo, ImportSymbol};

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum FunctionKey {
    Name(String),
    Ordinal(u16),
}

impl From<&ImportSymbol> for FunctionKey {
    fn from(symbol: &ImportSymbol) -> Self {
        match symbol {
            ImportSymbol::Name { name, .. } => Self::Name(name.clone()),
            ImportSymbol::Ordinal(ordinal) => Self::Ordinal(*ordinal),
        }
    }
}

#[derive(Default)]
struct DllStats {
    functions: BTreeSet<FunctionKey>,
    hle: usize,
    host: usize,
    missing: usize,
    images: BTreeSet<PathBuf>,
}

pub fn run(paths: Vec<PathBuf>, strict: bool, list_missing: bool) -> Result<()> {
    let paths = crate::default_paths(paths)?;

    let mut images = 0usize;
    let mut seen = BTreeSet::new();
    let mut failed = Vec::new();
    let mut dlls: BTreeMap<String, DllStats> = BTreeMap::new();
    let mut missing: BTreeMap<(String, String), BTreeSet<PathBuf>> = BTreeMap::new();

    for root in &paths {
        for entry in walkdir::WalkDir::new(root).follow_links(true) {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) if error.depth() == 0 => {
                    return Err(error).context("cannot scan census input");
                }
                Err(error) => {
                    failed.push(error.to_string());
                    continue;
                }
            };
            let path = entry.path();
            if !entry.file_type().is_file() || !looks_like_pe(path) {
                continue;
            }
            // Use the resolved path for deduplication and keep the original for output.
            let identity = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
            if !seen.insert(identity) {
                continue;
            }
            let info = match std::fs::read(path)
                .map_err(anyhow::Error::from)
                .and_then(|d| {
                    let payload = scarlett_loader::prepare::title_payload(&d)?;
                    ImageInfo::parse(payload).map_err(anyhow::Error::from)
                })
            {
                Ok(info) => info,
                Err(e) => {
                    failed.push(format!("{}: {e}", path.display()));
                    continue;
                }
            };
            images += 1;
            let resolver = HleResolver::new(if strict {
                HostPolicy::none()
            } else {
                HostPolicy::for_title(path.parent().unwrap_or(Path::new(".")))
            });
            tally_image(path, &info, &resolver, &mut dlls, &mut missing);
        }
    }

    println!("{images} images scanned, {} unreadable", failed.len());
    for error in &failed {
        println!("  skipped {error}");
    }
    println!(
        "\n{:<56} {:>6} {:>6} {:>6} {:>8} {:>7}",
        "dll", "funcs", "hle", "host", "missing", "images"
    );
    let (mut f, mut h, mut o, mut m) = (0, 0, 0, 0);
    for (dll, s) in &dlls {
        println!(
            "{dll:<56} {:>6} {:>6} {:>6} {:>8} {:>7}",
            s.functions.len(),
            s.hle,
            s.host,
            s.missing,
            s.images.len()
        );
        f += s.functions.len();
        h += s.hle;
        o += s.host;
        m += s.missing;
    }
    println!("{:<56} {f:>6} {h:>6} {o:>6} {m:>8}", "TOTAL");

    if list_missing {
        let mut rows: Vec<_> = missing.into_iter().collect();
        rows.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
        println!("\nmissing (by number of images using it)");
        for ((dll, sym), users) in rows {
            println!("  {:>4}  {dll}!{sym}", users.len());
        }
    }
    Ok(())
}

/// Cheap pre-filter: an `MZ` header, regardless of extension (console
/// packages do not always use .exe/.dll).
fn looks_like_pe(path: &Path) -> bool {
    let mut magic = [0u8; 2];
    std::fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut magic))
        .is_ok()
        && &magic == b"MZ"
}

/// Inspect the packaged PE export table without running its initialization code.
fn packaged_exports(
    path: &Path,
    dll: &str,
    host: &HostPolicy,
) -> BTreeSet<FunctionKey> {
    #[cfg(windows)]
    if let Some(file) = path.parent().and_then(|dir| host.packaged_path(dir, dll))
        && let Ok(bytes) = std::fs::read(file)
        && let Ok(info) = ImageInfo::parse(&bytes)
    {
        let mut keys = BTreeSet::new();
        for export in info.exports {
            if export.rva.is_some_and(|rva| rva != 0) {
                keys.insert(FunctionKey::Ordinal(export.ordinal));
                if let Some(name) = export.name {
                    keys.insert(FunctionKey::Name(name));
                }
            }
        }
        return keys;
    }
    #[cfg(not(windows))]
    let _ = (path, dll, host);
    BTreeSet::new()
}

fn tally_image(
    path: &Path,
    info: &ImageInfo,
    resolver: &HleResolver,
    dlls: &mut BTreeMap<String, DllStats>,
    missing: &mut BTreeMap<(String, String), BTreeSet<PathBuf>>,
) {
    for module in info.imports.iter().chain(&info.delay_imports) {
        let key = module.dll.to_ascii_lowercase();
        let stats = dlls.entry(key.clone()).or_default();
        stats.images.insert(path.to_path_buf());
        let packaged = packaged_exports(path, &module.dll, &resolver.host);
        for e in &module.entries {
            let function = FunctionKey::from(&e.symbol);
            let class = if packaged.contains(&function) {
                Some(Provenance::Host)
            } else {
                resolver.classify(&module.dll, &e.symbol)
            };
            if class.is_none() {
                missing
                    .entry((key.clone(), e.symbol.to_string()))
                    .or_default()
                    .insert(path.to_path_buf());
            }
            // Count each dll!function once across all images.
            if stats.functions.insert(function) {
                match class {
                    Some(Provenance::Hle) => stats.hle += 1,
                    Some(Provenance::Host) => stats.host += 1,
                    Some(Provenance::Title) => unreachable!("census maps no title DLLs"),
                    None => stats.missing += 1,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scarlett_pe::{ImportEntry, ImportModule};

    fn entry(symbol: ImportSymbol) -> ImportEntry {
        ImportEntry {
            symbol,
            iat_slot_rva: 0,
        }
    }

    fn named(hint: u16, name: &str) -> ImportEntry {
        entry(ImportSymbol::Name {
            hint,
            name: name.into(),
        })
    }

    fn ordinal(ord: u16) -> ImportEntry {
        entry(ImportSymbol::Ordinal(ord))
    }

    fn synthetic_image(imports: Vec<ImportModule>, delay_imports: Vec<ImportModule>) -> ImageInfo {
        ImageInfo {
            machine: 0,
            characteristics: 0,
            timestamp: 0,
            subsystem: 0,
            dll_characteristics: 0,
            image_base: 0,
            size_of_image: 0,
            entry_rva: 0,
            stack_reserve: 0,
            stack_commit: 0,
            sections: Vec::new(),
            imports,
            delay_imports,
            exports: Vec::new(),
            tls: None,
            has_relocations: false,
            has_exception_table: false,
            has_load_config: false,
            codeview: None,
        }
    }

    #[test]
    fn deduplicates_imports_ignoring_hint_across_images_and_delay_imports() {
        let resolver = HleResolver::new(HostPolicy::none());
        let mut dlls: BTreeMap<String, DllStats> = BTreeMap::new();
        let mut missing: BTreeMap<(String, String), BTreeSet<PathBuf>> = BTreeMap::new();

        let image_a = synthetic_image(
            vec![ImportModule {
                dll: "XGameRuntime.dll".into(),
                entries: vec![
                    named(1, "XGameRuntimeInitialize"),
                    named(10, "SyntheticMissingApi"),
                    ordinal(42),
                ],
            }],
            vec![ImportModule {
                dll: "XGameRuntime.dll".into(),
                entries: vec![
                    named(2, "XGameRuntimeInitialize"),
                    named(20, "SyntheticMissingApi"),
                ],
            }],
        );
        let image_b = synthetic_image(
            vec![ImportModule {
                dll: "xgameruntime.dll".into(),
                entries: vec![
                    named(99, "XGameRuntimeInitialize"),
                    named(200, "SyntheticMissingApi"),
                    ordinal(42),
                ],
            }],
            vec![ImportModule {
                dll: "XGameRuntime.dll".into(),
                entries: vec![named(300, "SyntheticMissingApi"), ordinal(42)],
            }],
        );

        tally_image(
            Path::new("image_a.exe"),
            &image_a,
            &resolver,
            &mut dlls,
            &mut missing,
        );
        tally_image(
            Path::new("image_b.dll"),
            &image_b,
            &resolver,
            &mut dlls,
            &mut missing,
        );

        assert_eq!(dlls.len(), 1);
        let stats = &dlls["xgameruntime.dll"];
        assert_eq!(stats.functions.len(), 3);
        assert_eq!(stats.hle, 1);
        assert_eq!(stats.host, 0);
        assert_eq!(stats.missing, 2);
        assert_eq!(stats.images.len(), 2);
        assert_eq!(
            dlls.values().map(|s| s.missing).sum::<usize>(),
            missing.len()
        );
        assert_eq!(
            missing[&("xgameruntime.dll".into(), "SyntheticMissingApi".into())].len(),
            2
        );
        assert_eq!(missing[&("xgameruntime.dll".into(), "#42".into())].len(), 2);
    }

    #[test]
    fn counts_distinct_symbols_and_dlls_separately() {
        let resolver = HleResolver::new(HostPolicy::none());
        let mut dlls: BTreeMap<String, DllStats> = BTreeMap::new();
        let mut missing: BTreeMap<(String, String), BTreeSet<PathBuf>> = BTreeMap::new();

        let image = synthetic_image(
            vec![
                ImportModule {
                    dll: "XGameRuntime.dll".into(),
                    entries: vec![
                        named(0, "XGameRuntimeInitialize"),
                        named(0, "SyntheticMissingA"),
                        named(0, "SyntheticMissingB"),
                        ordinal(0xfff0),
                        ordinal(0xfff1),
                    ],
                },
                ImportModule {
                    dll: "SyntheticExtra.dll".into(),
                    entries: vec![named(0, "SyntheticMissingA"), ordinal(0xfff0)],
                },
            ],
            Vec::new(),
        );

        tally_image(
            Path::new("single.exe"),
            &image,
            &resolver,
            &mut dlls,
            &mut missing,
        );

        assert_eq!(dlls.len(), 2);
        let xgr = &dlls["xgameruntime.dll"];
        assert_eq!(xgr.functions.len(), 5);
        assert_eq!(xgr.hle, 1);
        assert_eq!(xgr.missing, 4);
        assert_eq!(xgr.images.len(), 1);

        let extra = &dlls["syntheticextra.dll"];
        assert_eq!(extra.functions.len(), 2);
        assert_eq!(extra.hle, 0);
        assert_eq!(extra.missing, 2);
        assert_eq!(extra.images.len(), 1);

        assert_eq!(
            dlls.values().map(|s| s.missing).sum::<usize>(),
            missing.len()
        );
    }
}
