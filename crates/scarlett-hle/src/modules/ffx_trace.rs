//! Opt-in trace of the confirmed Xbox loader ffxCreateContext ABI.
//! This is not a native replacement. No descriptor is rewritten.
use scarlett_loader::{ImportResolver, Provenance, Resolution};
use scarlett_pe::ImportSymbol;
use std::sync::{
    OnceLock,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);
static OTHER_ORIGINALS: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];
static OTHER_CALLS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
#[derive(Default)]
struct ContextRegistry {
    next: u64,
    live: std::collections::BTreeMap<usize, u64>,
}
impl ContextRegistry {
    fn insert(&mut self, handle: usize) -> u64 {
        self.next = self.next.checked_add(1).expect("FFX generation overflow");
        self.live.insert(handle, self.next);
        self.next
    }
    fn generation(&self, handle: usize) -> Option<u64> {
        self.live.get(&handle).copied()
    }
    fn remove(&mut self, handle: usize, generation: u64) -> bool {
        if self.generation(handle) != Some(generation) {
            return false;
        }
        self.live.remove(&handle);
        true
    }
}
fn contexts() -> &'static std::sync::Mutex<ContextRegistry> {
    static LIVE: OnceLock<std::sync::Mutex<ContextRegistry>> = OnceLock::new();
    LIVE.get_or_init(Default::default)
}
fn context_handle(slot: usize) -> Option<usize> {
    read::<8>(slot)
        .map(|b| u64::from_le_bytes(b) as usize)
        .filter(|&p| p != 0)
}
const NAMES: [&str; 5] = [
    "ffxConfigure",
    "ffxCreateContext",
    "ffxDestroyContext",
    "ffxDispatch",
    "ffxQuery",
];

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("SCARLETT_FFX_TRACE").is_some_and(|v| v == "1"))
}
fn decode_header(b: [u8; 16]) -> (u64, u64) {
    (
        u64::from_le_bytes(b[..8].try_into().unwrap()),
        u64::from_le_bytes(b[8..].try_into().unwrap()),
    )
}
#[cfg(windows)]
fn read<const N: usize>(address: usize) -> Option<[u8; N]> {
    use windows_sys::Win32::System::{
        Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess,
    };
    if address == 0 || address.checked_add(N).is_none() {
        return None;
    }
    let mut bytes = [0u8; N];
    let mut copied = 0usize;
    // ReadProcessMemory validates the range; no direct guest-pointer dereference.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as _,
            bytes.as_mut_ptr().cast(),
            N,
            &mut copied,
        )
    };
    (ok != 0 && copied == N).then_some(bytes)
}
#[cfg(not(windows))]
fn read<const N: usize>(_: usize) -> Option<[u8; N]> {
    None
}

type Create = unsafe extern "system" fn(usize, usize, usize) -> u32;
extern "system" fn create(context_out: usize, descriptor: usize, callbacks: usize) -> u32 {
    let address = ORIGINAL.load(Ordering::Acquire);
    // SAFETY: installed only after resolving the original loader's named
    // ffxCreateContext, whose three-argument Microsoft x64 ABI was inspected.
    let original: Create = unsafe { std::mem::transmute(address) };
    let call = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    let sample = call <= 16 || call.is_power_of_two();
    if sample {
        let mut seen = [0usize; 8];
        let mut at = descriptor;
        for i in 0..seen.len() {
            if at == 0 {
                break;
            }
            if seen[..i].contains(&at) {
                tracing::warn!(call, "FFX descriptor trace: cyclic header chain");
                break;
            }
            seen[i] = at;
            let Some(b) = read::<16>(at) else {
                tracing::warn!(
                    call,
                    index = i,
                    address = at,
                    "FFX descriptor trace: unreadable header"
                );
                break;
            };
            let (kind, next) = decode_header(b);
            tracing::info!(
                call,
                index = i,
                descriptor_type = kind,
                "FFX guest descriptor header"
            );
            at = next as usize;
        }
        tracing::info!(
            call,
            has_callbacks = callbacks != 0,
            "FFX original create begin"
        );
    }
    let result = unsafe { original(context_out, descriptor, callbacks) };
    let handle = if result == 0 {
        context_handle(context_out)
    } else {
        None
    };
    if let Some(handle) = handle {
        let mut registry = contexts().lock().unwrap_or_else(|e| e.into_inner());
        let generation = registry.insert(handle);
        tracing::info!(
            call,
            generation,
            live_contexts = registry.live.len(),
            "FFX context registered"
        );
    }
    if sample {
        tracing::info!(
            call,
            result,
            context_present = handle.is_some(),
            "FFX original create end"
        );
    }
    result
}

// Disassembly of the loader confirms two pointer arguments and a u32 result
// for configure, destroy, dispatch and query. No provider layout is assumed.
type TwoArgs = unsafe extern "system" fn(usize, usize) -> u32;
fn forward_two(index: usize, context: usize, arg: usize) -> u32 {
    let address = OTHER_ORIGINALS[index].load(Ordering::Acquire);
    // SAFETY: the wrapper is returned only after storing this exact export.
    let original: TwoArgs = unsafe { std::mem::transmute(address) };
    let call = OTHER_CALLS[index].fetch_add(1, Ordering::Relaxed) + 1;
    let sample = call <= 16 || call.is_power_of_two();
    if sample {
        let kind = if index == 2 {
            None
        } else {
            read::<16>(arg).map(|b| decode_header(b).0)
        };
        tracing::info!(api=NAMES[index], call, context_present=context != 0,
            descriptor_type=?kind, "FFX original call begin");
    }
    let identity = context_handle(context).and_then(|handle| {
        contexts()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .generation(handle)
            .map(|g| (handle, g))
    });
    let result = unsafe { original(context, arg) };
    if index == 2 && result == 0 {
        if let Some((handle, generation)) = identity {
            let mut registry = contexts().lock().unwrap_or_else(|e| e.into_inner());
            let removed = registry.remove(handle, generation);
            tracing::info!(
                generation,
                removed,
                live_contexts = registry.live.len(),
                "FFX context retired"
            );
        }
    }
    if sample {
        tracing::info!(api=NAMES[index], call, result, generation=?identity.map(|(_,g)|g), "FFX original call end");
    }
    result
}
extern "system" fn configure(c: usize, d: usize) -> u32 {
    forward_two(0, c, d)
}
extern "system" fn destroy(c: usize, cb: usize) -> u32 {
    forward_two(2, c, cb)
}
extern "system" fn dispatch(c: usize, d: usize) -> u32 {
    forward_two(3, c, d)
}
extern "system" fn query(c: usize, d: usize) -> u32 {
    forward_two(4, c, d)
}

/// Shared by static imports and dynamic lookups. The original module stays
/// mapped for the lifetime of the title.
pub fn wrap_original(dll: &str, name: &str, address: usize) -> usize {
    if address == 0
        || !enabled()
        || !dll.eq_ignore_ascii_case("amd_fidelityfx_loader_xbox.dll")
        || !NAMES.contains(&name)
    {
        return address;
    }
    tracing::info!(dll, name, "FFX original export resolved");
    let index = NAMES.iter().position(|n| *n == name).unwrap();
    if index == 1 {
        if ORIGINAL
            .compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire)
            .map_or_else(|old| old == address, |_| true)
        {
            return create as *const () as usize;
        }
    } else if OTHER_ORIGINALS[index]
        .compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire)
        .map_or_else(|old| old == address, |_| true)
    {
        return match index {
            0 => configure as *const () as usize,
            2 => destroy as *const () as usize,
            3 => dispatch as *const () as usize,
            4 => query as *const () as usize,
            _ => unreachable!(),
        };
    }
    address
}

/// Called only for a successfully resolved export of a mapped title DLL.
/// Ordinals 1..5 were checked against the original PE export table.
pub fn wrap_dynamic(module: usize, name: *const u8, address: usize) -> usize {
    if address == 0
        || !enabled()
        || crate::runtime::image_named("amd_fidelityfx_loader_xbox.dll") != Some(module)
    {
        return address;
    }
    let symbol = if (name as usize) < 0x10000 {
        let Some(n) = (name as usize).checked_sub(1).and_then(|i| NAMES.get(i)) else {
            return address;
        };
        std::borrow::Cow::Borrowed(*n)
    } else {
        // The original GetProcAddress has already accepted this name.
        // SAFETY: Windows-compatible lookup requires a NUL-terminated name.
        unsafe { std::ffi::CStr::from_ptr(name.cast()) }.to_string_lossy()
    };
    wrap_original("amd_fidelityfx_loader_xbox.dll", &symbol, address)
}

pub struct TraceFidelityFx<'a> {
    pub inner: &'a dyn ImportResolver,
}
impl ImportResolver for TraceFidelityFx<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        if !enabled() || !dll.eq_ignore_ascii_case("amd_fidelityfx_loader_xbox.dll") {
            return found;
        }
        match (found, symbol) {
            (
                Resolution::Found {
                    address,
                    provenance: Provenance::Title,
                },
                ImportSymbol::Name { name, .. },
            ) if NAMES.contains(&name.as_str()) => {
                let address = wrap_original(dll, name, address);
                Resolution::Found {
                    address,
                    provenance: Provenance::Title,
                }
            }
            (other, _) => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn two_argument_traces_preserve_return_value_and_arguments() {
        extern "system" fn original(a: usize, b: usize) -> u32 {
            (a as u32).wrapping_mul(3).wrapping_add(b as u32)
        }
        for index in [0, 2, 3, 4] {
            OTHER_ORIGINALS[index].store(original as *const () as usize, Ordering::Release);
            assert_eq!(forward_two(index, 7, 11), 32);
            OTHER_ORIGINALS[index].store(0, Ordering::Release);
        }
    }
    #[test]
    fn context_generations_prevent_stale_retirement() {
        let mut r = ContextRegistry::default();
        let a = r.insert(0x1000);
        assert_eq!(r.generation(0x1000), Some(a));
        let b = r.insert(0x1000);
        assert!(b > a);
        assert!(!r.remove(0x1000, a));
        assert_eq!(r.generation(0x1000), Some(b));
        assert!(r.remove(0x1000, b));
        assert_eq!(r.generation(0x1000), None);
    }
    #[test]
    fn header_layout_matches_observed_offsets() {
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&0x10009u64.to_le_bytes());
        b[8..].copy_from_slice(&0x12345678u64.to_le_bytes());
        assert_eq!(decode_header(b), (0x10009, 0x12345678));
    }
    #[cfg(windows)]
    #[test]
    fn checked_header_read() {
        let b = [42u8; 16];
        assert_eq!(read::<16>(b.as_ptr() as usize), Some(b));
        assert_eq!(read::<16>(0), None);
        assert_eq!(read::<16>(usize::MAX), None);
    }
}
