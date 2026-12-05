//! A D3D12 private-data interface owns one notification until its final release.
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use windows::Win32::Graphics::Direct3D12::{ID3D12Object, ID3D12Resource};
use windows::core::{GUID, HRESULT, IUnknown, Interface};

enum Owner {
    Allocation(crate::allocation_registry::Token),
    Mapping { _claim: std::sync::Arc<crate::memory::read_mapping::Claim> },
    #[cfg(feature = "diagnostics")]
    Book {
        id: u64,
        object: usize,
        removed: fn(u64, usize),
    },
}
impl Drop for Owner {
    fn drop(&mut self) {
        #[cfg(feature = "diagnostics")]
        if let Self::Book {
            id,
            object,
            removed,
        } = self
        {
            removed(*id, *object);
        }
    }
}
#[repr(C)]
struct Notice {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    _owner: Owner,
}
struct Methods([*const (); 3]);
// SAFETY: immutable function addresses.
unsafe impl Sync for Methods {}
static NOTICE: Methods = Methods([
    query as *const (),
    add_ref as *const (),
    release as *const (),
]);

unsafe extern "system" fn query(
    this: *mut c_void,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: COM arguments; the caller holds a reference.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    HRESULT(0x8000_4002u32 as i32)
}
unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: a live notice.
    unsafe {
        (*this.cast::<Notice>())
            .references
            .fetch_add(1, Ordering::Relaxed)
            + 1
    }
}
unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: the last COM reference owns the allocation.
    unsafe {
        let left = (*this.cast::<Notice>())
            .references
            .fetch_sub(1, Ordering::AcqRel)
            - 1;
        if left == 0 {
            drop(Box::from_raw(this.cast::<Notice>()));
        }
        left
    }
}
fn attach(object: &ID3D12Object, key: &GUID, owner: Owner) -> bool {
    let raw = Box::into_raw(Box::new(Notice {
        methods: &NOTICE.0,
        references: AtomicU32::new(1),
        _owner: owner,
    }));
    // SAFETY: one local COM reference; the resource takes its own on success.
    unsafe {
        let notice = IUnknown::from_raw(raw.cast());
        object.SetPrivateDataInterface(key, &notice).is_ok()
    }
}
#[cfg(feature = "diagnostics")]
pub(crate) fn watch_book(object: &ID3D12Object, id: u64, removed: fn(u64, usize)) {
    const KEY: GUID = GUID::from_u128(0x2c7d1a55_9e0b_46f2_8c11_5b8e70a4d913);
    let _ = attach(
        object,
        &KEY,
        Owner::Book {
            id,
            object: object.as_raw() as usize,
            removed,
        },
    );
}
/// D3D12 owns the claim until the resource's final release. This notice
/// holds no reference to that resource, so destruction cannot form a cycle.
pub(crate) fn watch_mapping(
    resource: &ID3D12Resource,
    claim: std::sync::Arc<crate::memory::read_mapping::Claim>,
) -> bool {
    const KEY: GUID = GUID::from_u128(0x7b929944_88ad_4f79_a83c_f62d0d5f30de);
    resource.cast::<ID3D12Object>().is_ok_and(|object| {
        attach(&object, &KEY, Owner::Mapping { _claim: claim })
    })
}

const ALLOCATION_ID: GUID = GUID::from_u128(0x581d9541_53d6_4632_98b8_962dc00804de);
pub(crate) fn allocation_id(resource: &ID3D12Resource) -> Option<u64> {
    let mut id = 0u64;
    let mut size = std::mem::size_of::<u64>() as u32;
    // SAFETY: the private key contains a copied u64; the output is writable.
    unsafe {
        resource
            .GetPrivateData(
                &ALLOCATION_ID,
                &mut size,
                Some((&mut id as *mut u64).cast()),
            )
            .ok()?;
    }
    (size == 8 && id != 0).then_some(id)
}
pub(crate) fn watch_allocation(
    resource: &ID3D12Resource,
    pending: Option<crate::allocation_registry::Pending>,
) {
    let Some(pending) = pending else {
        return;
    };
    const KEY: GUID = GUID::from_u128(0x99a3ed27_53c1_44a4_9852_79b7cba38921);
    let Ok(object) = resource.cast::<ID3D12Object>() else {
        crate::allocation_registry::attach_failed();
        return;
    };
    let token = pending.commit_with_domain(crate::resource::pc_native_profile::domain(resource));
    let id = token.id();
    if !attach(&object, &KEY, Owner::Allocation(token)) {
        crate::allocation_registry::attach_failed();
        return;
    }
    // SAFETY: SetPrivateData copies these eight bytes into the live object.
    if unsafe { object.SetPrivateData(&ALLOCATION_ID, 8, Some((&id as *const u64).cast())) }
        .is_err()
    {
        crate::allocation_registry::attach_failed();
    }
}
