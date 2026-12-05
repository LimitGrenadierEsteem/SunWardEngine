//! Optional, in-process Script Hook VI bridge. No guest patching.
use anyhow::{Context, Result, ensure};
use std::cell::RefCell;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

type Abi = unsafe extern "C" fn() -> u32;
type Version = unsafe extern "C" fn() -> u32;
// ABI-1 optional export, called before Initialize on the same game thread.
type ConfigureGameExecutable = unsafe extern "C" fn(*const u16) -> i32;
type ConfigureGameIntegration = unsafe extern "C" fn(*const GameIntegrationV1) -> i32;

pub(crate) const GAME_INTEGRATION_VERSION: u32 = 1;
pub(crate) const GAME_REPORT_COMPLETE: u32 = 1;
pub(crate) const GAME_CODEVIEW_PRESENT: u32 = 2;
pub(crate) const GAME_PC_PROFILE: u32 = 4;
pub(crate) const FEATURE_ORIGIN_FRAME: u64 = 1 << 0;
pub(crate) const FEATURE_INPUT_SNAPSHOT: u64 = 1 << 1;
pub(crate) const FEATURE_SCALEFORM_UI: u64 = 1 << 2;
pub(crate) const FEATURE_NATIVE_INPUT: u64 = 1 << 3;
pub(crate) const FEATURE_PROMPTS: u64 = 1 << 4;
pub(crate) const FEATURE_NATIVE_FRONTEND: u64 = 1 << 5;
pub(crate) const FEATURE_PC_MEMORY: u64 = 1 << 6;
pub(crate) const FEATURE_PC_GRAPHICS: u64 = 1 << 7;
pub(crate) const FEATURE_PC_DSP: u64 = 1 << 8;
pub(crate) const FEATURE_PC_STORAGE: u64 = 1 << 9;
pub(crate) const FEATURE_PC_OPUS: u64 = 1 << 10;
pub(crate) const FEATURE_PC_AUDIO: u64 = 1 << 11;
pub(crate) const FEATURE_PC_TEXTURE: u64 = 1 << 12;
pub(crate) const FEATURE_PC_BVH: u64 = 1 << 13;
pub(crate) const FEATURE_PC_FIDELITYFX: u64 = 1 << 14;
pub(crate) const FEATURE_PC_VIDEO: u64 = 1 << 15;
pub(crate) const FEATURE_HTTP: u64 = 1 << 16;
pub(crate) const FEATURE_GAMEINPUT: u64 = 1 << 17;
pub(crate) const FEATURE_PC_ALLOCATION_HOOKS: u64 = 1 << 18;
pub(crate) const EXPORT_PC_ALLOCATION_HOOKS: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GameIntegrationV1 {
    pub size: u32,
    pub version: u32,
    pub flags: u32,
    pub machine: u32,
    pub features: u64,
    pub image_base: u64,
    pub image_size: u32,
    pub entry_rva: u32,
    pub import_modules: u32,
    pub imports_total: u32,
    pub imports_hle: u32,
    pub imports_host: u32,
    pub imports_title: u32,
    pub imports_missing: u32,
    pub dependency_modules: u32,
    pub dependency_imports_total: u32,
    pub dependency_imports_hle: u32,
    pub dependency_imports_host: u32,
    pub dependency_imports_title: u32,
    pub dependency_imports_missing: u32,
    pub export_count: u32,
    pub export_flags: u32,
    pub delay_import_count: u32,
    pub tls_callback_count: u32,
    pub build_blake3: [i8; 65],
    pub codeview_key: [i8; 48],
}

impl Default for GameIntegrationV1 {
    fn default() -> Self {
        Self {
            size: std::mem::size_of::<Self>() as u32,
            version: GAME_INTEGRATION_VERSION,
            flags: 0,
            machine: 0,
            features: 0,
            image_base: 0,
            image_size: 0,
            entry_rva: 0,
            import_modules: 0,
            imports_total: 0,
            imports_hle: 0,
            imports_host: 0,
            imports_title: 0,
            imports_missing: 0,
            dependency_modules: 0,
            dependency_imports_total: 0,
            dependency_imports_hle: 0,
            dependency_imports_host: 0,
            dependency_imports_title: 0,
            dependency_imports_missing: 0,
            export_count: 0,
            export_flags: 0,
            delay_import_count: 0,
            tls_callback_count: 0,
            build_blake3: [0; 65],
            codeview_key: [0; 48],
        }
    }
}type Initialize = unsafe extern "C" fn(*const u16) -> i32;
type Tick = unsafe extern "C" fn(f64) -> i32;
type PublishInput =
    unsafe extern "C" fn(*const scarlett_hle::modules::gameinput::InputSnapshotV1) -> i32;
type Shutdown = unsafe extern "C" fn() -> i32;
type Count = unsafe extern "C" fn() -> u32;
type GetStats = unsafe extern "C" fn(*mut HookStatsV2, u32) -> i32;
type GetModuleInfo = unsafe extern "C" fn(u32, *mut ModuleInfoV2, u32) -> i32;

const HOOK_ABI: u32 = 1;
const HOOK_VERSION_MAJOR: u32 = 4;
const OK: i32 = 0;
const MODULE_ACTIVE: u32 = 4;
const STATS_INTERVAL_FRAMES: u64 = 600;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct HookStatsV2 {
    size: u32,
    abi: u32,
    version: u32,
    discovered: u32,
    loaded: u32,
    rejected: u32,
    tick_active: u32,
    quarantined: u32,
    ticks: u64,
    callbacks: u64,
    callback_errors: u64,
    tick_total_us: u64,
    tick_max_us: u64,
    tasks_queued: u64,
    tasks_executed: u64,
    task_errors: u64,
    services_called: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ModuleInfoV2 {
    size: u32,
    state: u32,
    win32_error: u32,
    init_status: i32,
    load_us: u64,
    ticks: u64,
    tick_total_us: u64,
    tick_max_us: u64,
    name: [u16; 260],
    task_calls: u64,
    task_total_us: u64,
    task_max_us: u64,
    service_calls: u64,
}
impl Default for ModuleInfoV2 {
    fn default() -> Self {
        Self {
            size: 0,
            state: 0,
            win32_error: 0,
            init_status: 0,
            load_us: 0,
            ticks: 0,
            tick_total_us: 0,
            tick_max_us: 0,
            name: [0; 260],
            task_calls: 0,
            task_total_us: 0,
            task_max_us: 0,
            service_calls: 0,
        }
    }
}

#[cfg(feature = "diagnostics")]
#[repr(C)]
#[derive(Clone, Copy)]
struct MonitorSettingsV1 {
    size: u32,
    version: u32,
    detail_level: u32,
    dock_side: u32,
}

#[cfg(feature = "diagnostics")]
type ConfigureMonitorDisplay = unsafe extern "C" fn(
    unsafe extern "C" fn(*const MonitorSettingsV1, u32) -> i32,
) -> i32;

#[cfg(feature = "diagnostics")]
unsafe extern "C" fn configure_monitor_display(
    settings: *const MonitorSettingsV1,
    settings_size: u32,
) -> i32 {
    const SIZE: u32 = std::mem::size_of::<MonitorSettingsV1>() as u32;
    if settings.is_null() || settings_size != SIZE {
        return 1;
    }
    // The host validates this synchronous call and retains no borrowed pointer.
    let settings = unsafe { settings.read_unaligned() };
    if settings.size != SIZE || settings.version != 1 {
        return 1;
    }
    if scarlett_hle::configure_monitor_display(settings.detail_level, settings.dock_side) {
        0
    } else {
        1
    }
}

#[cfg(feature = "diagnostics")]
type ConfigureMonitor = unsafe extern "C" fn(extern "C" fn(u32) -> i32) -> i32;
#[cfg(feature = "diagnostics")]
extern "C" fn monitor_control(enabled: u32) -> i32 {
    match enabled {
        1 => {
            if scarlett_hle::start_monitor() {
                0
            } else {
                3
            }
        }
        0 => {
            scarlett_hle::stop_monitor();
            0
        }
        _ => 1,
    }
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
}

struct Library(*mut c_void);
impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: this wrapper owns one LoadLibrary reference.
        unsafe {
            FreeLibrary(self.0);
        }
    }
}
impl Library {
    fn symbol(&self, name: &std::ffi::CStr) -> Result<*mut c_void> {
        // SAFETY: module is live and name is NUL terminated.
        let ptr = unsafe { GetProcAddress(self.0, name.as_ptr().cast()) };
        ensure!(!ptr.is_null(), "Script Hook export missing: {:?}", name);
        Ok(ptr)
    }

    fn optional(&self, name: &std::ffi::CStr) -> Option<*mut c_void> {
        // SAFETY: module is live and name is NUL terminated.
        let ptr = unsafe { GetProcAddress(self.0, name.as_ptr().cast()) };
        (!ptr.is_null()).then_some(ptr)
    }
}

/// Load the dedicated early-policy extension without running normal ASI callbacks.
pub(crate) fn install_no_intro(exe: &Path) -> Result<()> {
    if std::env::var_os("SUNWARD_SCRIPT_HOOK").is_none_or(|value| value != "1") {
        return Ok(());
    }
    let exe = exe.canonicalize()?;
    let root = exe.parent().context("NoIntro: missing game directory")?;
    let path = root.join("scripts").join("SunwardNoIntro.asi");
    if !path.is_file() { return Ok(()); }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0x100 | 0x800) };
    ensure!(!module.is_null(), "NoIntro: could not load {}", path.display());
    let library = Library(module);
    let abi: Abi = unsafe { std::mem::transmute(library.symbol(c"SunwardScriptAbi")?) };
    ensure!(unsafe { abi() } == HOOK_ABI, "NoIntro: incompatible ABI");
    type Configure = unsafe extern "C" fn(*const u16) -> u32;
    let configure: Configure = unsafe { std::mem::transmute(library.symbol(c"SunwardNoIntroConfigure")?) };
    let policy: scarlett_hle::modules::bink::IntroPolicy = unsafe { std::mem::transmute(library.symbol(c"SunwardNoIntroShouldSkip")?) };
    let directory: Vec<u16> = root.as_os_str().encode_wide().chain([0]).collect();
    if unsafe { configure(directory.as_ptr()) } != 1 { return Ok(()); }
    ensure!(scarlett_hle::modules::bink::configure_intro(policy), "NoIntro: policy already registered");
    // Import wrappers can outlive run(); retain this library for the process.
    std::mem::forget(library);
    println!("SunwardNoIntro: early policy installed (exact signature or observation only)");
    Ok(())
}

static GAME_EXE: OnceLock<PathBuf> = OnceLock::new();
static GAME_INTEGRATION: OnceLock<GameIntegrationV1> = OnceLock::new();
static OWNER_CLAIMED: AtomicBool = AtomicBool::new(false);
static RETRY_AFTER_MS: AtomicU64 = AtomicU64::new(0);
static RETRY_CLOCK: OnceLock<Instant> = OnceLock::new();

fn retry_elapsed_ms() -> u64 {
    RETRY_CLOCK
        .get_or_init(Instant::now)
        .elapsed()
        .as_millis()
        .min(u64::MAX as u128) as u64
}
thread_local! {
    static INSTANCE: RefCell<Option<ScriptHook>> = const { RefCell::new(None) };
}

/// Install the frame callback before the title starts. Actual Hook loading and
/// initialization are deferred to the first guest ORIGIN wait so lifecycle
/// callbacks and every Tick run on the same game-owned thread.
pub(crate) fn install(exe: &Path, integration: GameIntegrationV1) -> Result<()> {
    if std::env::var_os("SUNWARD_SCRIPT_HOOK").is_none_or(|value| value != "1") {
        return Ok(());
    }
    let exe = exe
        .canonicalize()
        .context("resolve game executable for Script Hook")?;
    GAME_EXE
        .set(exe)
        .map_err(|_| anyhow::anyhow!("Script Hook frame callback already configured"))?;
    GAME_INTEGRATION.set(integration).map_err(|_| anyhow::anyhow!("Script Hook guest report already configured"))?;
    scarlett_hle::register_frame_callback(on_frame)
        .map_err(|error| anyhow::anyhow!("register Script Hook frame callback: {error}"))?;
    println!("Script Hook VI: waiting for the first guest frame");
    Ok(())
}

fn on_frame(_frame: u64, delta_seconds: f64) {
    INSTANCE.with(|slot| {
        let Ok(mut slot) = slot.try_borrow_mut() else {
            return;
        };
        if slot.is_none() {
            if retry_elapsed_ms() < RETRY_AFTER_MS.load(Ordering::Acquire) {
                return;
            }
            if OWNER_CLAIMED
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                return;
            }
            let Some(exe) = GAME_EXE.get() else {
                OWNER_CLAIMED.store(false, Ordering::Release);
                return;
            };
            match ScriptHook::start(exe) {
                Ok(Some(hook)) => {
                    RETRY_AFTER_MS.store(0, Ordering::Release);
                    *slot = Some(hook);
                }
                Ok(None) => {
                    OWNER_CLAIMED.store(false, Ordering::Release);
                    return;
                }
                Err(error) => {
                    eprintln!("Script Hook VI unavailable: {error:#}; retrying in 2 seconds");
                    RETRY_AFTER_MS
                        .store(retry_elapsed_ms().saturating_add(2_000), Ordering::Release);
                    OWNER_CLAIMED.store(false, Ordering::Release);
                    return;
                }
            }
        }
        if let Some(hook) = slot.as_mut() {
            hook.publish_input();
            hook.tick(delta_seconds);
        }
    });
}

/// This guard is deliberately !Send: Init, Tick and Shutdown must stay on the
/// same title frame thread for the entire Hook lifetime.
struct ScriptHook {
    library: Option<Library>,
    tick: Tick,
    publish_input: PublishInput,
    shutdown: Shutdown,
    frames: u64,
    tick_enabled: bool,
    _thread: PhantomData<Rc<()>>,
}
impl ScriptHook {
    fn start(exe: &Path) -> Result<Option<Self>> {
        if std::env::var_os("SUNWARD_SCRIPT_HOOK").is_none_or(|value| value != "1") {
            return Ok(None);
        }
        let root = exe.parent().context("game directory missing")?;
        let path = std::env::var_os("SUNWARD_SCRIPT_HOOK_DLL")
            .map(PathBuf::from)
            .context("Script Hook not selected by native library registry")?;
        ensure!(
            path.is_absolute(),
            "Script Hook requires absolute library path"
        );

        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32.
        let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0x100 | 0x800) };
        if module.is_null() {
            return Err(std::io::Error::last_os_error())
                .with_context(|| format!("load {}", path.display()));
        }
        let library = Library(module);

        // Signatures and layouts are defined by sunward_script_hook.h, ABI 1.
        let abi: Abi = unsafe { std::mem::transmute(library.symbol(c"SunwardHookAbi")?) };
        let version: Version =
            unsafe { std::mem::transmute(library.symbol(c"SunwardHookVersion")?) };
        let initialize: Initialize =
            unsafe { std::mem::transmute(library.symbol(c"SunwardHookInitialize")?) };
        let tick: Tick = unsafe { std::mem::transmute(library.symbol(c"SunwardHookTick")?) };
        let publish_input: PublishInput =
            unsafe { std::mem::transmute(library.symbol(c"SunwardHookPublishInput")?) };
        let shutdown: Shutdown =
            unsafe { std::mem::transmute(library.symbol(c"SunwardHookShutdown")?) };
        let count: Count =
            unsafe { std::mem::transmute(library.symbol(c"SunwardHookLoadedCount")?) };

        ensure!(unsafe { abi() } == HOOK_ABI, "unsupported Script Hook ABI");
        let version_value = unsafe { version() };
        ensure!(
            version_value >> 16 == HOOK_VERSION_MAJOR,
            "unsupported Script Hook version: 0x{version_value:08X}"
        );

        // Preserve the actual title EXE from --execute. The process module is
        // ScarlettPort-Runtime.exe, so GetModuleFileName(nullptr) would log a
        // misleading version. Old Hooks lacking this extension still work.
        if let Some(ptr) = library.optional(c"SunwardHookConfigureGameExecutable") {
            let configure_game: ConfigureGameExecutable =
                unsafe { std::mem::transmute(ptr) };
            let game_executable: Vec<u16> =
                exe.as_os_str().encode_wide().chain([0]).collect();
            let game_status = unsafe { configure_game(game_executable.as_ptr()) };
            ensure!(
                game_status == OK,
                "Script Hook rejected selected game executable {}: status {game_status}",
                exe.display()
            );
        }

        #[cfg(feature = "diagnostics")]
        if let Some(ptr) = library.optional(c"SunwardHookConfigureMonitor") {
            let configure: ConfigureMonitor = unsafe { std::mem::transmute(ptr) };
            ensure!(
                unsafe { configure(monitor_control) } == OK,
                "Script Hook monitor service registration failed"
            );
        }

        // Optional ABI 1 extension: older Hook builds retain legacy defaults.
        #[cfg(feature = "diagnostics")]
        if let Some(ptr) = library.optional(c"SunwardHookConfigureMonitorDisplay") {
            let configure: ConfigureMonitorDisplay = unsafe { std::mem::transmute(ptr) };
            ensure!(
                unsafe { configure(configure_monitor_display) } == OK,
                "Script Hook monitor display registration failed"
            );
        }

        // Runtime preflight requires the 0.4.7 guest integration report export.
        if let Some(ptr) = library.optional(c"SunwardHookConfigureGameIntegration") {
            let configure: ConfigureGameIntegration = unsafe { std::mem::transmute(ptr) };
            let mut integration = *GAME_INTEGRATION.get().context("missing guest integration report")?;
            // This call is reached only from the registered, observed ORIGIN callback.
            integration.features |= FEATURE_ORIGIN_FRAME;
            let status = unsafe { configure(&integration) };
            ensure!(status == OK, "Script Hook guest report rejected ({status})");
        }
        let directory: Vec<u16> = root.as_os_str().encode_wide().chain([0]).collect();
        let status = unsafe { initialize(directory.as_ptr()) };
        ensure!(
            status == OK,
            "Script Hook initialization failed: status {status}"
        );

        let hook = Self {
            library: Some(library),
            tick,
            publish_input,
            shutdown,
            frames: 0,
            tick_enabled: true,
            _thread: PhantomData,
        };
        println!(
            "Script Hook VI 0.{}.{} loaded in-process for {}: {} script(s)",
            (version_value >> 16) & 0xffff,
            (version_value >> 8) & 0xff,
            exe.display(),
            unsafe { count() }
        );
        println!("Script Hook VI: executable PE metadata and guest build/API integration recorded in <game>/ScriptHookVI.log");
        hook.log_diagnostics();
        Ok(Some(hook))
    }

    fn publish_input(&self) {
        let snapshot = scarlett_hle::modules::gameinput::input_snapshot();
        let status = unsafe { (self.publish_input)(&snapshot) };
        if status != OK {
            eprintln!("Script Hook VI: input snapshot publish failed ({status})");
        }
    }

    fn tick(&mut self, delta_seconds: f64) {
        if !self.tick_enabled || !delta_seconds.is_finite() || delta_seconds < 0.0 {
            return;
        }
        self.frames = self.frames.saturating_add(1);
        let status = unsafe { (self.tick)(delta_seconds) };
        if status != OK {
            self.tick_enabled = false;
            eprintln!("Script Hook VI Tick disabled after status {status}");
            return;
        }
        if self.frames % STATS_INTERVAL_FRAMES == 0 {
            self.log_diagnostics();
        }
    }

    fn log_diagnostics(&self) {
        let Some(stats_ptr) = self
            .library
            .as_ref()
            .and_then(|library| library.optional(c"SunwardHookGetStats"))
        else {
            return;
        };
        let get_stats: GetStats = unsafe { std::mem::transmute(stats_ptr) };
        let mut stats = HookStatsV2::default();
        stats.size = std::mem::size_of::<HookStatsV2>() as u32;
        if unsafe { get_stats(&mut stats, stats.size) } != OK {
            eprintln!("Script Hook VI: statistics query failed");
            return;
        }
        println!(
            "Script Hook VI stats: frames={}, discovered={}, loaded={}, rejected={}, quarantined={}, callbacks={}, callback_errors={}, tick_total_us={}, tick_max_us={}, tasks_queued={}, tasks_executed={}, task_errors={}, services_called={}",
            self.frames,
            stats.discovered,
            stats.loaded,
            stats.rejected,
            stats.quarantined,
            stats.callbacks,
            stats.callback_errors,
            stats.tick_total_us,
            stats.tick_max_us,
            stats.tasks_queued,
            stats.tasks_executed,
            stats.task_errors,
            stats.services_called
        );

        let Some(info_ptr) = self
            .library
            .as_ref()
            .and_then(|library| library.optional(c"SunwardHookGetModuleInfo"))
        else {
            return;
        };
        let get_info: GetModuleInfo = unsafe { std::mem::transmute(info_ptr) };
        for index in 0..stats.discovered {
            let mut info = ModuleInfoV2::default();
            info.size = std::mem::size_of::<ModuleInfoV2>() as u32;
            let status = unsafe { get_info(index, &mut info, info.size) };
            if status != OK {
                eprintln!("Script Hook VI: module record {index} unavailable ({status})");
                continue;
            }
            let end = info
                .name
                .iter()
                .position(|&ch| ch == 0)
                .unwrap_or(info.name.len());
            let name = String::from_utf16_lossy(&info.name[..end]);
            if info.state != MODULE_ACTIVE {
                eprintln!(
                    "Script Hook VI module {name} state={} init_status={} win32_error={}",
                    info.state, info.init_status, info.win32_error
                );
            } else if info.tick_max_us >= 2_000 || info.task_max_us >= 2_000 {
                eprintln!(
                    "Script Hook VI slow module {name}: tick_max={}us tick_total={}us ticks={} task_max={}us task_total={}us tasks={} service_calls={}",
                    info.tick_max_us,
                    info.tick_total_us,
                    info.ticks,
                    info.task_max_us,
                    info.task_total_us,
                    info.task_calls,
                    info.service_calls
                );
            }
        }
    }
}

impl Drop for ScriptHook {
    fn drop(&mut self) {
        // TLS destruction occurs on the owning frame thread.
        let status = unsafe { (self.shutdown)() };
        if status != OK {
            eprintln!(
                "Script Hook shutdown failed ({status}); keeping DLL mapped until process exit"
            );
            if let Some(library) = self.library.take() {
                std::mem::forget(library);
            }
        }
    }
}
