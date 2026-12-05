//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
pub mod agility;
#[cfg(windows)]
mod ambient;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod compose;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(windows)]
mod frametl;
#[cfg(windows)]
mod gpuprof;
#[cfg(windows)]
mod prep_profile;
#[cfg(all(windows, feature = "diagnostics"))]
mod skinlog;
#[cfg(windows)]
mod slow_profile;
// The process's allocator, which says so when memory runs out
// (`scarlett_core::oom`); in diagnostics builds `copystat`'s, which counts
// blocks too.
#[cfg(all(windows, not(feature = "diagnostics")))]
#[global_allocator]
static HEAP: scarlett_core::oom::Reporting = scarlett_core::oom::Reporting;
#[cfg(any(windows, test))]
mod atomic_stats;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod cores;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
pub mod fastboot;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
pub mod fence;
#[cfg(windows)]
pub mod fidelityfx;
pub mod frame;
#[cfg(windows)]
mod host;
#[cfg(any(windows, test))]
mod idle_pool;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
mod intervals;
#[cfg(windows)]
mod land;
pub mod list;
#[cfg(windows)]
mod native_memory;
pub mod object;
#[cfg(windows)]
mod picked;
pub mod pipeline;
#[cfg(any(windows, test))]
mod small_list;
#[cfg(windows)]
pub use native_memory::preflight as native_memory_preflight;
#[cfg(all(windows, feature = "diagnostics"))]
mod ab;
#[cfg(windows)]
#[path = "memory/allocation_registry.rs"]
mod allocation_registry;
#[cfg(windows)]
mod compute_pool;
#[cfg(any(windows, test))]
#[path = "memory/fence_completion.rs"]
mod fence_completion;
#[cfg(windows)]
#[path = "memory/fence_ownership.rs"]
mod fence_ownership;
#[cfg(windows)]
#[path = "memory/lifetime_notice.rs"]
mod lifetime_notice;
#[cfg(windows)]
mod memory;
#[path = "memory/reservation.rs"]
mod memory_reservation;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
pub mod queue_dependencies;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
#[cfg(windows)]
mod residency;
pub mod resource;
pub mod root;
#[cfg(any(windows, test))]
mod rt_alias;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod shadow;
pub mod signature;
mod switch;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texback;
#[cfg(windows)]
mod texture;
#[cfg(windows)]
mod tiles;
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod watch;

#[cfg(windows)]
pub use host::on_failure;
#[cfg(all(windows, feature = "diagnostics"))]
pub use host::smoke::run as title_gpu_smoke;

/// Whether `switch` is on now, if it is one of those `SCARLETT_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

#[cfg(all(windows, feature = "diagnostics"))]
pub fn start_monitor() -> bool {
    host::panel::start()
}

/// Configure the optional native monitor before its first display.
/// Returns false for unsupported detail or dock values without changing state.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn configure_monitor_display(detail_level: u32, dock_side: u32) -> bool {
    host::panel::configure_display(detail_level, dock_side)
}

#[cfg(all(windows, feature = "diagnostics"))]
pub fn stop_monitor() {
    host::panel::stop();
}

/// Handles the host's F1 stats key before it reaches the title. Returns
/// whether the message was consumed; repeats and key-up never toggle it.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn handle_host_key(message: u32, wparam: usize, lparam: isize) -> bool {
    host::panel::enabled() && handle_panel_key(message, wparam, lparam, host::panel::message_toggle)
}

#[cfg(all(windows, feature = "diagnostics"))]
fn handle_panel_key(message: u32, wparam: usize, lparam: isize, toggle: impl FnOnce()) -> bool {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::VK_F1;
    use windows_sys::Win32::UI::WindowsAndMessaging::{WM_KEYDOWN, WM_KEYUP};

    if wparam != usize::from(VK_F1) {
        return false;
    }
    match message {
        WM_KEYDOWN => {
            // Bit 30 records whether the key was already down before this message.
            if lparam & (1 << 30) == 0 {
                toggle();
            }
            true
        }
        WM_KEYUP => true,
        _ => false,
    }
}

#[cfg(all(test, windows, feature = "diagnostics"))]
mod host_key_tests {
    use super::handle_panel_key;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{VK_F1, VK_F11};
    use windows_sys::Win32::UI::WindowsAndMessaging::{WM_KEYDOWN, WM_KEYUP, WM_MOUSEMOVE};

    #[test]
    fn f1_toggles_once_per_press_and_consumes_release() {
        let mut toggles = 0;
        for flags in [0, 1 << 30, 1 << 30] {
            assert!(handle_panel_key(
                WM_KEYDOWN,
                usize::from(VK_F1),
                flags,
                || toggles += 1
            ));
        }
        assert!(handle_panel_key(
            WM_KEYUP,
            usize::from(VK_F1),
            (1 << 30) | (1 << 31),
            || toggles += 1
        ));
        assert_eq!(toggles, 1);
        assert!(handle_panel_key(WM_KEYDOWN, usize::from(VK_F1), 0, || {
            toggles += 1
        }));
        assert_eq!(toggles, 2);
    }

    #[test]
    fn other_keys_and_messages_are_forwarded() {
        for (message, key) in [
            (WM_KEYDOWN, VK_F11),
            (WM_KEYUP, VK_F11),
            (WM_MOUSEMOVE, VK_F1),
        ] {
            assert!(!handle_panel_key(message, usize::from(key), 0, || panic!(
                "unexpected panel toggle"
            )));
        }
    }
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}
#[cfg(windows)]
pub use inplace::{
    title_memory_freeing, title_memory_section, title_memory_section_gone, title_memory_view,
};
#[cfg(windows)]
mod gpu_protection;
#[cfg(windows)]
pub use gpu_protection::{title_memory_gpu_readonly, title_memory_gpu_writable};
#[cfg(windows)]
pub use watch::{
    kernel_writing, physical_storage_written, title_memory_allocated, title_memory_freed,
    title_memory_reading, title_memory_remapped, title_memory_remapping, title_memory_splitting,
    title_memory_unmapping, title_memory_written, writing as kernel_will_write,
    writing_ranges as kernel_will_write_ranges,
};

/// The unit tests opt into the Agility SDK as `scarlett` does: Windows 10's
/// own D3D12 refuses root signatures with the heaps directly indexed (shader
/// model 6.6) as "The parameter is incorrect". The test executable loads
/// `.\D3D12\D3D12Core.dll` beside it (`deps\D3D12` in the target folder,
/// which `build.rs` fills from `scarlett.exe`'s; without one the OS runtime
/// is used as before).
#[cfg(all(test, scarlett_agility_tests))]
mod agility_opt_in {
    /// Linker directives: MSVC's link.exe exports `#[no_mangle]` statics of
    /// an executable only when told to, and a build script's link arguments
    /// do not reach a library's unit-test executable.
    #[cfg(target_env = "msvc")]
    #[used]
    #[unsafe(link_section = ".drectve")]
    static EXPORTS: [u8; 56] = *b" /EXPORT:D3D12SDKVersion,DATA /EXPORT:D3D12SDKPath,DATA ";

    #[repr(transparent)]
    pub struct SdkPath(*const u8);
    // SAFETY: a pointer to a constant string.
    unsafe impl Sync for SdkPath {}

    #[used]
    #[unsafe(no_mangle)]
    #[allow(non_upper_case_globals)]
    pub static D3D12SDKVersion: u32 = 614;

    #[used]
    #[unsafe(no_mangle)]
    #[allow(non_upper_case_globals)]
    pub static D3D12SDKPath: SdkPath = SdkPath(c".\\D3D12\\".as_ptr().cast());
}
