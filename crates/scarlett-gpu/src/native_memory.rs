//! Optional native allocator for texture staging blocks.
use std::ffi::c_void;
use std::os::windows::ffi::OsStrExt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Resource};
use windows::core::{HRESULT, Interface};
use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};
type Create = unsafe extern "system" fn(
    *mut c_void,
    u64,
    *mut *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;
type Release = unsafe extern "system" fn(*mut c_void);
struct Api {
    create: Create,
    release: Release,
}
static API: OnceLock<Option<Api>> = OnceLock::new();
static LIVE: AtomicU64 = AtomicU64::new(0);
static CREATED: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
fn api() -> Option<&'static Api> {
    API.get_or_init(|| {
        if std::env::var_os("SCARLETT_NATIVE_GPU_MEMORY").is_none_or(|v| v != "1") {
            return None;
        }
        let path = match std::env::var_os("SCARLETT_NATIVE_GPU_MEMORY_DLL") {
            Some(path) => std::path::PathBuf::from(path),
            None => std::env::current_exe()
                .ok()?
                .parent()?
                .join("libraries")
                .join("NativeGpuMemory.dll"),
        };
        if !path.is_absolute() {
            return None;
        }
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: absolute app-local path; restricted dependency lookup.
        let module = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if module.is_null() {
            tracing::warn!(path = %path.display(), error = %std::io::Error::last_os_error(),
                "NativeGpuMemory unavailable; using legacy staging allocator");
            return None;
        }
        // Keep loaded for process lifetime, including all allocation owners.
        let (create, release) = unsafe {
            (
                GetProcAddress(module, c"NativeCreateUpload".as_ptr().cast()),
                GetProcAddress(module, c"NativeReleaseUpload".as_ptr().cast()),
            )
        };
        let (Some(create), Some(release)) = (create, release) else {
            tracing::warn!("NativeGpuMemory ABI missing; using legacy staging allocator");
            return None;
        };
        tracing::info!(path = %path.display(), "NativeGpuMemory staging backend loaded");
        // SAFETY: exact signatures from native-backend/memory.cpp.
        Some(Api {
            create: unsafe { std::mem::transmute::<_, Create>(create) },
            release: unsafe { std::mem::transmute::<_, Release>(release) },
        })
    })
    .as_ref()
}
pub fn preflight() -> bool {
    api().is_some()
}
pub(crate) struct Owner {
    raw: *mut c_void,
    release: Release,
    bytes: u64,
}
// SAFETY: thread-safe D3D12MA allocator, module retained for process lifetime.
unsafe impl Send for Owner {}
unsafe impl Sync for Owner {}
impl Drop for Owner {
    fn drop(&mut self) {
        // SAFETY: exactly one owner returned by the native allocator.
        unsafe { (self.release)(self.raw) };
        LIVE.fetch_sub(self.bytes, Ordering::Relaxed);
        RELEASED.fetch_add(1, Ordering::Relaxed);
    }
}
pub(crate) fn stats() -> [u64; 3] {
    [
        CREATED.load(Ordering::Relaxed),
        RELEASED.load(Ordering::Relaxed),
        LIVE.load(Ordering::Relaxed),
    ]
}
/// None means unavailable; Err means allocation failed, without double allocation.
pub(crate) fn create(
    device: &ID3D12Device,
    bytes: u64,
) -> Option<windows::core::Result<(ID3D12Resource, *mut u8, Arc<Owner>)>> {
    let api = api()?;
    let pending = crate::allocation_registry::begin(
        crate::allocation_registry::Class::Texture,
        bytes,
        std::panic::Location::caller(),
    );
    let (mut resource, mut data, mut owner) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    // SAFETY: valid device and writable output pointers.
    let hr = unsafe { (api.create)(device.as_raw(), bytes, &mut resource, &mut data, &mut owner) };
    if hr < 0 || resource.is_null() || data.is_null() || owner.is_null() {
        if !resource.is_null() {
            drop(unsafe { ID3D12Resource::from_raw(resource) });
        }
        if !owner.is_null() {
            unsafe { (api.release)(owner) };
        }
        return Some(Err(windows::core::Error::from_hresult(HRESULT(
            if hr < 0 { hr } else { 0x80004005u32 as i32 },
        ))));
    }
    // SAFETY: DLL transferred one reference to each object.
    let resource = unsafe { ID3D12Resource::from_raw(resource) };
    crate::lifetime_notice::watch_allocation(&resource, pending);
    let count = CREATED.fetch_add(1, Ordering::Relaxed) + 1;
    LIVE.fetch_add(bytes, Ordering::Relaxed);
    if count == 1 {
        tracing::info!(bytes, "NativeGpuMemory first staging block allocated");
    }
    Some(Ok((
        resource,
        data.cast(),
        Arc::new(Owner {
            raw: owner,
            release: api.release,
            bytes,
        }),
    )))
}
