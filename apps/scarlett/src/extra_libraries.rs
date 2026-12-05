//! Optional native DLLs selected from the game's top-level `extra` directory.
//! Selection is read-only. Generic DllMain callbacks run only from preload(),
//! after --execute is confirmed; Script Hook keeps its own frame-thread ABI.
use anyhow::{Context, Result, ensure};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const HOOK_FILENAME: &str = "ScriptHookVI.dll";

#[derive(Debug, Default)]
struct Selection {
    generic: Vec<PathBuf>,
    hook: Option<PathBuf>,
    skipped: Vec<String>,
}

static SELECTED: OnceLock<Selection> = OnceLock::new();

fn is_reparse(metadata: &std::fs::Metadata) -> bool {
    if metadata.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        return metadata.file_attributes() & 0x400 != 0;
    }
    #[cfg(not(windows))]
    false
}

fn extra_directory(exe: &Path) -> Result<PathBuf> {
    let exe = exe.canonicalize().context("resolve game executable")?;
    ensure!(exe.is_file(), "game executable is not a regular file");
    let game = exe.parent().context("game directory missing")?;
    let extra = game.join("extra");
    let metadata = std::fs::symlink_metadata(&extra).context("extra directory unavailable")?;
    ensure!(metadata.is_dir() && !is_reparse(&metadata), "extra must be an ordinary directory");
    let extra = extra.canonicalize().context("resolve extra directory")?;
    ensure!(extra.parent() == Some(game), "extra directory escapes the game root");
    Ok(extra)
}

fn confined_dll(extra: &Path, requested: &Path) -> Result<PathBuf> {
    ensure!(requested.is_absolute(), "absolute DLL path required");
    ensure!(requested.extension().and_then(|value| value.to_str())
        .is_some_and(|value| value.eq_ignore_ascii_case("dll")), "not a .dll file");
    let metadata = std::fs::symlink_metadata(requested).context("DLL unavailable")?;
    ensure!(metadata.is_file() && !is_reparse(&metadata), "DLL must be a regular non-reparse file");
    let path = requested.canonicalize().context("resolve DLL path")?;
    ensure!(path.parent() == Some(extra), "DLL must be directly inside the game's extra directory");
    Ok(path)
}

fn is_hook(path: &Path) -> bool {
    path.file_name().and_then(|value| value.to_str())
        .is_some_and(|value| value.eq_ignore_ascii_case(HOOK_FILENAME))
}

fn verify_optional(path: &Path, hook: bool) -> Result<()> {
    if hook {
        // Preserve the existing ten executable-export checks. This parses the
        // PE without running DllMain or calling the Hook's lifecycle functions.
        return crate::native_abi::verify_bridge("script-hook", path);
    }
    let bytes = std::fs::read(path).context("read optional DLL")?;
    let image = scarlett_pe::ImageInfo::parse(&bytes).context("invalid optional AMD64 PE")?;
    ensure!(image.is_dll(), "optional image is not a DLL");
    Ok(())
}

// The injected static verifier makes selection tests independent of DLL
// execution and of installed game binaries.
fn select_with(exe: &Path, requested: &[PathBuf],
    mut verify: impl FnMut(&Path, bool) -> Result<()>) -> Selection {
    let mut selected = Selection::default();
    if requested.is_empty() {
        return selected;
    }
    let extra = match extra_directory(exe) {
        Ok(path) => path,
        Err(error) => {
            selected.skipped.push(format!("{} requested DLL(s): {error:#}", requested.len()));
            return selected;
        }
    };
    let mut seen = BTreeSet::new();
    for raw in requested {
        let path = match confined_dll(&extra, raw) {
            Ok(path) => path,
            Err(error) => {
                selected.skipped.push(format!("{}: {error:#}", raw.display()));
                continue;
            }
        };
        let key = path.as_os_str().to_string_lossy().to_lowercase();
        if !seen.insert(key) {
            selected.skipped.push(format!("{}: duplicate optional DLL", raw.display()));
            continue;
        }
        let hook = is_hook(&path);
        if let Err(error) = verify(&path, hook) {
            selected.skipped.push(format!("{}: {error:#}", path.display()));
            continue;
        }
        if hook {
            selected.hook = Some(path);
        } else {
            selected.generic.push(path);
        }
    }
    selected.generic.sort_by_cached_key(|path| path.as_os_str().to_string_lossy().to_lowercase());
    selected
}

/// Called once during Run configuration, before any title workers start.
/// Legacy inherited Hook switches never enable a DLL outside this selection.
pub(crate) fn configure(exe: &Path, requested: &[PathBuf]) {
    #[cfg(windows)]
    unsafe {
        std::env::remove_var("SUNWARD_SCRIPT_HOOK");
        std::env::remove_var("SUNWARD_SCRIPT_HOOK_DLL");
    }
    let selection = select_with(exe, requested, verify_optional);
    for reason in &selection.skipped {
        eprintln!("Extra DLL skipped: {reason}");
    }
    if SELECTED.set(selection).is_err() {
        // One CLI Run owns this process. Do not silently restore a previous
        // Hook path if configure is accidentally invoked a second time.
        eprintln!("Extra DLL selection already configured; duplicate setup ignored");
        return;
    }
    #[cfg(windows)]
    if let Some(path) = SELECTED.get().and_then(|selection| selection.hook.as_ref()) {
        // Only a present, confined, statically verified extra/ScriptHookVI.dll
        // reaches the existing first-frame Init/Tick/Shutdown bridge.
        unsafe {
            std::env::set_var("SUNWARD_SCRIPT_HOOK_DLL", path);
            std::env::set_var("SUNWARD_SCRIPT_HOOK", "1");
        }
        eprintln!("Extra Script Hook selected: {} (initialization deferred)", path.display());
    }
}

/// Called only on the execute path, immediately before starting the title.
/// A generic DLL has no agreed Init/Shutdown exports: ordinary Windows loading
/// runs its DllMain, and its owned loader reference stays mapped until exit.
pub(crate) fn preload() {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        }
        // Store handles as opaque integers; no thread calls into them and no
        // FreeLibrary may race extension-owned worker threads or callbacks.
        static LOADED: OnceLock<Vec<usize>> = OnceLock::new();
        LOADED.get_or_init(|| {
            let mut handles = Vec::new();
            let Some(selection) = SELECTED.get() else { return handles; };
            for path in &selection.generic {
                let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
                // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32.
                let handle = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0x100 | 0x800) };
                if handle.is_null() {
                    eprintln!("Extra DLL unavailable: {}: {}", path.display(), std::io::Error::last_os_error());
                    continue;
                }
                handles.push(handle as usize);
                eprintln!("Extra DLL loaded: {}", path.display());
            }
            handles
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Game {
        root: tempfile::TempDir,
        exe: PathBuf,
    }
    impl Game {
        fn new() -> Self {
            let root = tempfile::tempdir().unwrap();
            let exe = root.path().join("game.exe");
            std::fs::write(&exe, b"selection-only test fixture").unwrap();
            Self { root, exe }
        }
        fn extra(&self) -> PathBuf {
            let path = self.root.path().join("extra");
            std::fs::create_dir_all(&path).unwrap();
            path
        }
        fn dll(&self, name: &str) -> PathBuf {
            let path = self.extra().join(name);
            std::fs::write(&path, b"static verifier test fixture").unwrap();
            path
        }
    }

    #[test]
    fn no_extra_directory_or_requests_is_optional() {
        let game = Game::new();
        let empty = select_with(&game.exe, &[], |_, _| panic!("empty list cannot verify a DLL"));
        assert!(empty.generic.is_empty() && empty.hook.is_none() && empty.skipped.is_empty());
        assert!(!game.root.path().join("extra").exists());
        let missing = game.root.path().join("extra").join("absent.dll");
        let selected = select_with(&game.exe, &[missing], |_, _| panic!("missing directory cannot verify a DLL"));
        assert!(selected.generic.is_empty() && selected.hook.is_none());
        assert_eq!(selected.skipped.len(), 1);
    }

    #[test]
    fn canonical_selection_is_sorted_and_deduplicated() {
        let game = Game::new();
        let later = game.dll("Zeta.DLL");
        let earlier = game.dll("alpha.dll");
        let alias = game.extra().join(".").join("alpha.dll");
        let mut calls = 0;
        let selected = select_with(&game.exe, &[later.clone(), earlier.clone(), alias], |_, hook| {
            calls += 1;
            assert!(!hook);
            Ok(())
        });
        assert_eq!(selected.generic, vec![earlier.canonicalize().unwrap(), later.canonicalize().unwrap()]);
        assert_eq!(selected.skipped.len(), 1);
        assert_eq!(calls, 2);
    }

    #[test]
    fn only_regular_top_level_extra_dlls_reach_verification() {
        let game = Game::new();
        let extra = game.extra();
        let outside = game.root.path().join("outside.dll");
        std::fs::write(&outside, b"outside").unwrap();
        let nested = extra.join("nested");
        std::fs::create_dir(&nested).unwrap();
        let deep = nested.join("deep.dll");
        std::fs::write(&deep, b"nested").unwrap();
        let folder = extra.join("folder.dll");
        std::fs::create_dir(&folder).unwrap();
        let text = game.dll("notes.txt");
        let requested = vec![outside, deep, folder, text, PathBuf::from("relative.dll"), extra.join("missing.dll")];
        let selected = select_with(&game.exe, &requested, |_, _| panic!("unconfined file reached verifier"));
        assert!(selected.generic.is_empty() && selected.hook.is_none());
        assert_eq!(selected.skipped.len(), requested.len());
    }

    #[test]
    fn hook_is_deferred_and_requires_its_specific_verifier() {
        let game = Game::new();
        let hook = game.dll("sCrIpThOoKvI.DlL");
        let addon = game.dll("addon.dll");
        let selected = select_with(&game.exe, &[hook.clone(), addon.clone()], |path, known_hook| {
            assert_eq!(known_hook, is_hook(path));
            Ok(())
        });
        assert_eq!(selected.hook, Some(hook.canonicalize().unwrap()));
        assert_eq!(selected.generic, vec![addon.canonicalize().unwrap()]);
        let rejected = select_with(&game.exe, &[hook, addon.clone()], |_, known_hook| {
            ensure!(!known_hook, "Hook export contract mismatch");
            Ok(())
        });
        assert!(rejected.hook.is_none());
        assert_eq!(rejected.generic, vec![addon.canonicalize().unwrap()]);
        assert_eq!(rejected.skipped.len(), 1);
    }

    #[test]
    fn libraries_hook_is_never_an_extra_fallback() {
        let game = Game::new();
        game.extra();
        let libraries = game.root.path().join("libraries");
        std::fs::create_dir(&libraries).unwrap();
        let old_hook = libraries.join(HOOK_FILENAME);
        std::fs::write(&old_hook, b"legacy Hook location").unwrap();
        let selected = select_with(&game.exe, &[old_hook], |_, _| panic!("legacy Hook must not be verified"));
        assert!(selected.hook.is_none() && selected.generic.is_empty());
        assert_eq!(selected.skipped.len(), 1);
    }

    #[test]
    fn malformed_pe_is_skipped_without_enabling_hook() {
        let game = Game::new();
        let hook = game.dll(HOOK_FILENAME);
        let addon = game.dll("broken.dll");
        let selected = select_with(&game.exe, &[hook, addon], verify_optional);
        assert!(selected.generic.is_empty() && selected.hook.is_none());
        assert_eq!(selected.skipped.len(), 2);
    }
}
