//! Pass-through to the host's own implementation of shared APIs.

use scarlett_pe::ImportSymbol;

/// Which DLLs may be satisfied by the host's own implementation.
///
/// Console titles link mostly against Windows API sets that behave the same
/// on PC. Passing those through lets bring-up focus on what really differs.
/// Anything whose semantics differ on console (memory, files, threads) is
/// overridden in `modules`, which always wins over the host.
#[derive(Debug, Clone)]
pub struct HostPolicy {
    /// Lower-case patterns; a trailing `*` matches a prefix.
    pub allow: Vec<String>,
}

impl Default for HostPolicy {
    fn default() -> Self {
        let allow = [
            "api-ms-win-core-*",
            "api-ms-win-eventing-*",
            "api-ms-win-security-*",
            "api-ms-win-crt-*",
            "kernel32.dll",
            "kernelbase.dll",
            "ntdll.dll",
            "ucrtbase.dll",
            "binkpcbridge.dll",
            "pctex.dll",
            "vcruntime140*",
            "msvcp140*",
            // Off-machine traffic is refused in `modules::net`.
            "ws2_32.dll",
            "bcrypt.dll",
            "crypt32.dll",
            "ncrypt.dll",
            "winhttp.dll",
            "sspicli.dll",
            "cabinet.dll",
            "avrt.dll",
            // Window, message and shell APIs: the host's desktop window
            // stands in for the console's single core window.
            "ext-ms-win-rtcore-ntuser-*",
            "api-ms-win-shcore-*",
            "msvcp_win.dll",
            "ole32.dll",
            "advapi32.dll",
            "iphlpapi.dll",
            // The title's crash handler writes minidumps with it (loaded by name).
            "dbghelp.dll",
            // Same APIs as the console's (XAudio2 ordinal 1 is XAudio2Create
            // on both); Media Foundation reads local media files.
            "xaudio2_9.dll",
            "mfplat.dll",
            "mfreadwrite.dll",
        ];
        HostPolicy {
            allow: allow.iter().map(|s| s.to_string()).collect(),
        }
    }
}

impl HostPolicy {
    /// This title opts into native BVH by packaging the PC provider under its own name.
    /// Other installations can still supply the original title module.
    pub fn for_title(dir: &std::path::Path) -> Self {
        let mut policy = Self::default();
        if dir.join("libraries").join("PcBvhBuilder.dll").is_file() {
            policy.allow.push("xboxbvhbuilder.dll".into());
            policy.allow.push("pcbvhbuilder.dll".into());
        }
        if dir.join("libraries/PcFidelityFX.dll").is_file() {
            policy.allow.push("amd_fidelityfx_loader_xbox.dll".into());
            policy.allow.push("pcfidelityfx.dll".into());
        }
        policy
    }
    /// Bind one of the packaged Windows libraries before resolving its exports.
    #[cfg(windows)]
    pub fn load_packaged(&self, title: &std::path::Path, name: &str) -> std::io::Result<()> {
        if !self.allows(name) {
            return Err(std::io::Error::other("packaged library disabled by host policy"));
        }
        imp::load_packaged(title, name)
    }

    /// The same allowlist and filenames that the Windows loader uses.
    #[cfg(windows)]
    pub fn packaged_path(&self, title_dir: &std::path::Path, dll: &str) -> Option<std::path::PathBuf> {
        let (file, _) = imp::registration(dll)?;
        self.allows(dll).then(|| title_dir.join("libraries").join(file))
    }

    /// No pass-through at all: shows the full surface a title needs.
    pub fn none() -> Self {
        HostPolicy { allow: Vec::new() }
    }

    pub fn allows(&self, dll: &str) -> bool {
        let dll = dll.to_ascii_lowercase();
        self.allow
            .iter()
            .any(|pattern| match pattern.strip_suffix('*') {
                Some(prefix) => dll.starts_with(prefix),
                None => dll == *pattern,
            })
    }

    pub(crate) fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Option<usize> {
        if !self.allows(dll) {
            return None;
        }
        let address = imp::resolve(dll, symbol)?;
        // The title's copies of memory look where they write.
        #[cfg(windows)]
        if let ImportSymbol::Name { name, .. } = symbol {
            let ours = scarlett_gpu::titlewrite::import(name, address);
            if ours != address {
                return Some(ours);
            }
        }
        // With a timeline asked for, what threads wait with is wrapped.
        #[cfg(all(windows, feature = "diagnostics"))]
        if let ImportSymbol::Name { name, .. } = symbol {
            return Some(scarlett_gpu::timeline::import(name, address));
        }
        Some(address)
    }
}

/// Dynamic lookups of a packaged alias return the same host module as static
/// imports. LoadLibrary takes a reference, while GetModuleHandle only borrows it.
#[cfg(windows)]
pub(crate) fn packaged_alias_handle(name: &str, load: bool) -> Option<*mut std::ffi::c_void> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleHandleExW, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
    };
    let (physical, slot) = imp::registration(name)?;
    // Patched title imports use these physical PC names directly. Dynamic
    // lookups must share the initialized module with their legacy aliases.
    let direct_pc_bridge = name.eq_ignore_ascii_case("PcBvhBuilder.dll")
        || name.eq_ignore_ascii_case("PcFidelityFX.dll");
    if name.eq_ignore_ascii_case(physical) && !direct_pc_bridge { return None; }
    let base = *slot.get()? as *mut std::ffi::c_void;
    if !load { return Some(base); }
    let mut owned = std::ptr::null_mut();
    // SAFETY: the registered module has a process-lifetime reference.
    unsafe { GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, base.cast(), &mut owned) };
    Some(owned)
}

/// The host's own `name` from the System32 DLL `dll`: what a title import
/// of it is bound to when we do not override it.
pub(crate) fn function(dll: &str, name: &str) -> Option<usize> {
    let name = ImportSymbol::Name {
        hint: 0,
        name: name.into(),
    };
    imp::resolve(dll, &name)
}

#[cfg(windows)]
mod imp {
    use std::collections::HashMap;
    use std::ffi::CString;
    use std::sync::{LazyLock, Mutex};

    use scarlett_pe::ImportSymbol;
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExA,
    };

    static PC_BINK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

    static PC_TEX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

    static PC_FFX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    pub(super) static PC_BVH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

    pub(super) fn registration(name: &str) -> Option<(&'static str, &'static std::sync::OnceLock<usize>)> {
        if name.eq_ignore_ascii_case("BinkPcBridge.dll") {
            Some(("BinkPcBridge.dll", &PC_BINK))
        } else if name.eq_ignore_ascii_case("pctex.dll") {
            Some(("pctex.dll", &PC_TEX))
        } else if name.eq_ignore_ascii_case("amd_fidelityfx_loader_xbox.dll")
            || name.eq_ignore_ascii_case("PcFidelityFX.dll")
        {
            Some(("PcFidelityFX.dll", &PC_FFX))
        } else if name.eq_ignore_ascii_case("XboxBvhBuilder.dll")
            || name.eq_ignore_ascii_case("PcBvhBuilder.dll")
        {
            Some(("PcBvhBuilder.dll", &PC_BVH))
        } else {
            None
        }
    }

    pub(super) fn load_packaged(title: &std::path::Path, name: &str) -> std::io::Result<()> {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::System::LibraryLoader::{
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LoadLibraryExW,
        };
        let (file, slot) = registration(name)
            .ok_or_else(|| std::io::Error::other("unknown packaged Windows library"))?;
        let path = title.join("libraries").join(file).canonicalize()?;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        if file == "BinkPcBridge.dll" {
            // SAFETY: this selects the bridge's title ABI before its first movie opens.
            unsafe { std::env::set_var("ASTERIA_BINK_TITLE_ABI", "1") };
        }
        // SAFETY: the absolute path and flags constrain the dependency search
        // to the installed bridge's directory and Windows system libraries.
        let module = unsafe {
            LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(),
                           LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)
        };
        if module.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        if file == "PcFidelityFX.dll" {
            let configure = unsafe { GetProcAddress(module, c"ffxConfigure".as_ptr().cast()) };
            let status = configure.map(|proc| unsafe {
                scarlett_gpu::fidelityfx::install(std::mem::transmute(proc))
            });
            if status != Some(0) {
                unsafe { windows_sys::Win32::Foundation::FreeLibrary(module) };
                return Err(std::io::Error::other(format!("FidelityFX adapter setup failed: {status:?}")));
            }
        }
        if let Err(other) = slot.set(module as usize) {
            // SAFETY: the existing registration owns its own reference.
            unsafe { windows_sys::Win32::Foundation::FreeLibrary(module) };
            if slot.get() != Some(&other) {
                return Err(std::io::Error::other("a different packaged library is already registered"));
            }
        }
        Ok(())
    }

    /// Module handles by lower-case DLL name (stored as usize: Send + Sync).
    static MODULES: LazyLock<Mutex<HashMap<String, usize>>> = LazyLock::new(Default::default);

    pub(super) fn resolve(dll: &str, symbol: &ImportSymbol) -> Option<usize> {
        let module = module(dll)?;
        let proc = match symbol {
            ImportSymbol::Name { name, .. } => {
                let name = CString::new(name.as_str()).ok()?;
                // SAFETY: valid module handle, NUL-terminated name.
                unsafe { GetProcAddress(module as _, name.as_ptr().cast()) }
            }
            // SAFETY: MAKEINTRESOURCE-style ordinal lookup on a valid module.
            ImportSymbol::Ordinal(o) => unsafe { GetProcAddress(module as _, *o as usize as _) },
        };
        proc.map(|f| f as *const () as usize)
    }

    fn module(dll: &str) -> Option<usize> {
        if let Some((_, slot)) = registration(dll) {
            return slot.get().copied();
        }
        let key = dll.to_ascii_lowercase();
        let cache = || MODULES.lock().unwrap_or_else(|e| e.into_inner());
        let cached = cache().get(&key).copied();
        if cached.is_some() {
            return cached;
        }
        let name = CString::new(key.as_str()).ok()?;
        // Not under the cache's lock: loading takes the OS loader lock, and
        // title code that runs under that one (a DLL's thread attach, a TLS
        // callback) may look a function up here.
        // System32 only: never pick up a same-named DLL from the current folder or PATH.
        // SAFETY: NUL-terminated DLL name; only allow-listed system DLLs get here.
        let handle = unsafe {
            LoadLibraryExA(
                name.as_ptr().cast(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        } as usize;
        // A thread that loaded it meanwhile got the same module, which stays loaded.
        (handle != 0).then(|| *cache().entry(key).or_insert(handle))
    }

    #[cfg(test)]
    mod tests {
        use std::ffi::c_void;
        use std::ptr::{null, null_mut};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};

        use windows_sys::Win32::System::Threading::{
            CreateThread, INFINITE, Sleep, WaitForSingleObject,
        };

        const CHILD: &str = "SCARLETT_HOST_LOCK_CHILD";
        static ARMED: AtomicBool = AtomicBool::new(false);
        static IN_ATTACH: AtomicBool = AtomicBool::new(false);
        static STARTED: AtomicBool = AtomicBool::new(false);

        #[test]
        fn pc_import_names_share_the_initialized_legacy_module_slots() {
            for (legacy, pc) in [
                ("XboxBvhBuilder.dll", "PcBvhBuilder.dll"),
                ("amd_fidelityfx_loader_xbox.dll", "PcFidelityFX.dll"),
            ] {
                let (old_file, old_slot) = super::registration(legacy).unwrap();
                let (pc_file, pc_slot) = super::registration(&pc.to_ascii_uppercase()).unwrap();
                assert_eq!(old_file, pc);
                assert_eq!(pc_file, pc);
                assert!(std::ptr::eq(old_slot, pc_slot));
            }
        }

        /// Runs as title TLS callbacks do: under the loader lock, as a new
        /// thread starts.
        #[used]
        #[unsafe(link_section = ".CRT$XLY")]
        static ON_THREAD: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) = attach;

        unsafe extern "system" fn attach(_: *mut c_void, reason: u32, _: *mut c_void) {
            const DLL_THREAD_ATTACH: u32 = 2;
            if reason == DLL_THREAD_ATTACH && ARMED.swap(false, Ordering::SeqCst) {
                IN_ATTACH.store(true, Ordering::SeqCst);
                // SAFETY: a plain sleep, for the other thread to start a load.
                unsafe { Sleep(500) };
                let found = super::super::function("kernel32.dll", "GetTickCount");
                assert!(found.is_some());
            }
        }

        unsafe extern "system" fn idle(_: *mut c_void) -> u32 {
            0
        }

        /// One thread loads a DLL nothing has loaded yet, which needs the
        /// loader lock, while another thread's attach holds that lock and
        /// looks a function up. Run in a child process: a deadlock inside the
        /// loader keeps a process from exiting, so the parent kills it.
        #[test]
        fn loading_a_host_dll_does_not_block_thread_attach() {
            if std::env::var_os(CHILD).is_none() {
                let name = "host::imp::tests::loading_a_host_dll_does_not_block_thread_attach";
                let mut child = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", name])
                    .env(CHILD, "1")
                    .spawn()
                    .unwrap();
                let start = Instant::now();
                loop {
                    if let Some(status) = child.try_wait().unwrap() {
                        assert!(status.success());
                        return;
                    }
                    if start.elapsed() > Duration::from_secs(30) {
                        child.kill().unwrap();
                        panic!("deadlock: a host DLL loads under the module cache's lock");
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
            // The attach below only needs the cache, no load of its own.
            assert!(super::super::function("kernel32.dll", "GetTickCount").is_some());
            let loader = std::thread::spawn(|| {
                STARTED.store(true, Ordering::SeqCst);
                while !IN_ATTACH.load(Ordering::SeqCst) {
                    std::hint::spin_loop();
                }
                super::super::function("cabinet.dll", "FDICreate")
            });
            // Its own attach is over: the next is the thread below.
            while !STARTED.load(Ordering::SeqCst) {
                std::hint::spin_loop();
            }
            ARMED.store(true, Ordering::SeqCst);
            let (security, start) = (std::ptr::null(), Some(idle as _));
            // SAFETY: a thread that returns at once.
            let thread = unsafe { CreateThread(security, 0, start, null(), 0, null_mut()) };
            assert!(!thread.is_null());
            assert!(loader.join().unwrap().is_some());
            // SAFETY: our own thread's handle.
            unsafe { WaitForSingleObject(thread, INFINITE) };
        }
    }
}

#[cfg(test)]
mod policy_tests {
    use super::HostPolicy;

    #[test]
    fn direct_pc_imports_require_their_packaged_provider() {
        let title = tempfile::tempdir().unwrap();
        let libraries = title.path().join("libraries");
        std::fs::create_dir(&libraries).unwrap();
        let pairs = [
            ("XboxBvhBuilder.dll", "PcBvhBuilder.dll"),
            ("amd_fidelityfx_loader_xbox.dll", "PcFidelityFX.dll"),
        ];
        let missing = HostPolicy::for_title(title.path());
        for (legacy, pc) in pairs {
            assert!(!missing.allows(legacy));
            assert!(!missing.allows(pc));
            assert!(!HostPolicy::none().allows(pc));
        }
        for (index, (legacy, pc)) in pairs.into_iter().enumerate() {
            // Presence gates policy; this test deliberately does not load a DLL.
            std::fs::write(libraries.join(pc), b"").unwrap();
            let policy = HostPolicy::for_title(title.path());
            assert!(policy.allows(legacy));
            assert!(policy.allows(&pc.to_ascii_uppercase()));
            #[cfg(windows)]
            {
                let path = Some(libraries.join(pc));
                assert_eq!(policy.packaged_path(title.path(), legacy), path);
                assert_eq!(policy.packaged_path(title.path(), pc), path);
            }
            for (later_legacy, later_pc) in &pairs[index + 1..] {
                assert!(!policy.allows(later_legacy));
                assert!(!policy.allows(later_pc));
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    pub(super) fn resolve(_dll: &str, _symbol: &scarlett_pe::ImportSymbol) -> Option<usize> {
        None
    }
}

