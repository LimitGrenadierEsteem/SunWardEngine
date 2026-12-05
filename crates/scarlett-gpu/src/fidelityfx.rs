//! Translate the title's FidelityFX objects on the owning D3D12 recording thread.
use std::ffi::c_void;
use windows::core::Interface;

type Emit = unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void) -> u32;
#[repr(C)]
struct Install {
    kind: u64,
    next: *const c_void,
    device: extern "system" fn(usize) -> *mut c_void,
    record: unsafe extern "system" fn(usize, usize, *const usize, Emit, *mut c_void) -> u32,
}

/// Configure the packaged module before exposing any exports to a title.
/// The procedure must be ffxConfigure from the verified Windows module.
pub unsafe fn install(proc: unsafe extern "system" fn(*mut c_void, *const c_void) -> u32) -> u32 {
    let descriptor = Install {
        kind: 0x5357464658010001,
        next: std::ptr::null(),
        device,
        record,
    };
    unsafe { proc(std::ptr::null_mut(), std::ptr::from_ref(&descriptor).cast()) }
}

extern "system" fn device(guest: usize) -> *mut c_void {
    if guest == crate::device::device() as usize {
        if let Some(host) = crate::host::host() {
            return host.device().clone().into_raw();
        }
    }
    std::ptr::null_mut()
}

unsafe extern "system" fn record(
    guest_list: usize,
    count: usize,
    pointers: *const usize,
    emit: Emit,
    user: *mut c_void,
) -> u32 {
    if !matches!(count, 3 | 7) || pointers.is_null() {
        return 6;
    }
    // The bridge owns this array until the synchronous callback returns.
    let guests = unsafe { std::slice::from_raw_parts(pointers, count) };
    let mut native = [std::ptr::null_mut(); 7];
    let mut leases = Vec::with_capacity(count);
    let mut indices = Vec::with_capacity(count);
    for (i, &guest) in guests.iter().enumerate() {
        if guest == 0 { continue; }
        let Some(lease) = crate::resource::ffx_texture(guest) else { return 6 };
        native[i] = lease.resource().as_raw();
        if i + 1 == count && (!lease.allows_uav() || native[..i].contains(&native[i])) {
            return 6;
        }
        leases.push(lease);
        indices.push(i);
    }
    // The title owns the open list during dispatch. This call validates its
    // vtable, retains every backing through submission, and replays guest bindings.
    unsafe { crate::list::with_native_recording_resources(guest_list, &leases, &[], |list| {
        let Some(host) = crate::list::host_list(guest_list as _) else { return 6 };
        for (&i, lease) in indices.iter().zip(&leases) {
            let write = i + 1 == count;
            host.twin_use(guests[i] as _, false, write);
            lease.settle_ffx(host, write);
        }
        let rc = emit(user, list.as_raw(), native.as_ptr());
        if rc == 0 {
            let out = guests[count-1] as _;
            crate::texture::host_written(out);
            host.texture_written(out);
        }
        rc
    }) }.unwrap_or(6)
}
