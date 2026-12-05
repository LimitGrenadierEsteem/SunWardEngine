//! `d3d12_xs.dll`: virtual memory setup, device creation, root signature
//! serialization. The device and everything it creates live in
//! `scarlett-gpu`.

use std::ffi::c_void;

use scarlett_gpu::device;
use scarlett_gpu::object::{HRESULT, Iid, Object};

use crate::{HleExport, HleModule};

/// Device creation; first hands the device the title's general allocator
/// (`XMemAlloc`, which honours the title's hooks) for resource memory.
extern "system" fn create_device(
    adapter: *const c_void,
    parameters: *const u32,
    iid: *const Iid,
    out: *mut *const Object,
) -> HRESULT {
    #[cfg(windows)]
    {
        scarlett_gpu::resource::use_allocator(super::pc_memory::PcAlloc, super::pc_memory::PcFree);
        scarlett_gpu::resource::use_page_mapper(super::pc_memory::map_alias);
        scarlett_gpu::resource::use_many_page_mapper(super::pc_memory::map_aliases);
    }
    #[cfg(windows)]
    scarlett_gpu::on_failure(host_gpu_failed);
    device::create(adapter, parameters, iid, out)
}

/// A host GPU failure ends the run like a crash: reported to the crash log,
/// then the process ends as the console ends a title.
#[cfg(windows)]
fn host_gpu_failed(what: &str) -> ! {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
    scarlett_loader::log_crash(&format!("ScarlettPort: host GPU failure: {what}"));
    const DXGI_ERROR_DEVICE_REMOVED: u32 = 0x887A_0005;
    // SAFETY: ends our own process.
    unsafe { TerminateProcess(GetCurrentProcess(), DXGI_ERROR_DEVICE_REMOVED) };
    unreachable!("the process has ended")
}

/// Translates `container` into the cache ([`use_shader_cache`]) ahead of
/// any run: whether it was there already, or why it does not translate.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    #[cfg(windows)]
    {
        scarlett_gpu::shader_cache::precompile(container)
    }
    #[cfg(not(windows))]
    {
        let _ = container;
        Err("no host".into())
    }
}

/// The fork's offline warm-up (`scarlett translate --warm`), by
/// [`precompile`]: whether it was translated now.
pub fn warm_shader(container: &[u8]) -> Result<bool, String> {
    #[cfg(windows)]
    {
        scarlett_gpu::shader_cache::precompile(container).map(|was_there| !was_there)
    }
    #[cfg(not(windows))]
    {
        let _ = container;
        Err("no shader cache on this host".into())
    }
}

/// Keeps the host's translations of the title's shaders in `dir` (a
/// folder of the cache) across runs, and its compiled pipelines beside it
/// (`pipelines`).
pub fn use_shader_cache(dir: std::path::PathBuf) {
    #[cfg(windows)]
    {
        scarlett_gpu::pipeline::use_pipeline_cache(dir.with_file_name("pipelines"));
        scarlett_gpu::shader_cache::use_shader_cache(dir);
    }
    #[cfg(not(windows))]
    let _ = dir;
}

// Versioned guest-VA contract for the paired Sunward PE import patch.
// This entry deliberately preserves guest addresses; native D3D12 resource
// GPU virtual addresses belong to the separate host resource registry.
const NATIVE_VA_ABI_V1: &str = "SunwardConfigureVirtualMemV1";

extern "system" fn configure_native_va_v1(
    config: *mut device::VirtualMemory,
) -> HRESULT {
    let result = device::configure_virtual_memory(config);
    tracing::info!(
        abi = NATIVE_VA_ABI_V1,
        guest_va_namespace = "cpu-visible guest addresses",
        native_gpu_va_namespace = "host resource registry",
        result,
        "Sunward versioned memory ABI"
    );
    result
}

const NATIVE_DEVICE_ABI_V2: &str = "SunwardCreateDeviceV2";

extern "system" fn create_native_device_v2(
    adapter: *const c_void,
    parameters: *const u32,
    iid: *const Iid,
    out: *mut *const Object,
) -> HRESULT {
    let result = create_device(adapter, parameters, iid, out);
    if result == scarlett_gpu::object::S_OK {
        scarlett_gpu::dxgi::enable_native_adapter_description();
    }
    result
}

const NATIVE_VA_ABI_V2: &str = "SunwardConfigureVirtualMemV2";
const NATIVE_DEVICE_ABI_V3: &str = "SunwardCreateDeviceV3";
const NATIVE_DEVICE_ABI_V4: &str = "SunwardCreateDeviceV4";
const NATIVE_DEVICE_ABI_V5: &str = "SunwardCreateDeviceV5";
const NATIVE_DEVICE_ABI_V6: &str = "SunwardCreateDeviceV6";

extern "system" fn configure_native_va_v2(config: *mut device::VirtualMemory) -> HRESULT {
    let hr = configure_native_va_v1(config);
    #[cfg(windows)]
    if hr == scarlett_gpu::object::S_OK {
        super::pc_memory::enable_pc_accounting();
    }
    hr
}

extern "system" fn create_native_device_v3(
    adapter: *const c_void, parameters: *const u32, iid: *const Iid, out: *mut *const Object,
) -> HRESULT {
    let hr = create_device(adapter, parameters, iid, out);
    if hr != scarlett_gpu::object::S_OK { return hr; }
    let hr = device::enable_pc_capabilities();
    if hr != scarlett_gpu::object::S_OK {
        // The guest object is static; do not report success without hardware.
        if !out.is_null() { unsafe { out.write(std::ptr::null()) }; }
        return hr;
    }
    scarlett_gpu::dxgi::enable_native_adapter_description();
    #[cfg(windows)]
    super::pc_memory::enable_pc_accounting();
    hr
}

extern "system" fn create_native_device_v4(
    adapter: *const c_void, parameters: *const u32, iid: *const Iid, out: *mut *const Object,
) -> HRESULT {
    let hr = create_native_device_v3(adapter, parameters, iid, out);
    if hr != scarlett_gpu::object::S_OK { return hr; }
    let hr = device::enable_pc_queue_profile();
    if hr != scarlett_gpu::object::S_OK && !out.is_null() {
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

extern "system" fn create_native_device_v5(
    adapter: *const c_void, parameters: *const u32, iid: *const Iid, out: *mut *const Object,
) -> HRESULT {
    let hr=create_native_device_v4(adapter,parameters,iid,out);
    if hr!=scarlett_gpu::object::S_OK {return hr;}
    let hr=device::enable_pc_compute_uploads();
    if hr!=scarlett_gpu::object::S_OK && !out.is_null() {
        unsafe {out.write(std::ptr::null())};
    }
    hr
}

extern "system" fn create_native_device_v6(
    adapter: *const c_void, parameters: *const u32, iid: *const Iid, out: *mut *const Object,
) -> HRESULT {
    let hr=create_native_device_v5(adapter,parameters,iid,out);
    if hr!=scarlett_gpu::object::S_OK {return hr;}
    let hr=device::enable_pc_native_resources();
    if hr!=scarlett_gpu::object::S_OK && !out.is_null() {
        unsafe {out.write(std::ptr::null())};
    }
    hr
}

/// Initialize exactly the same V6 resource/descriptor/adapter profile
/// as the PC title before compiling its known PSOs. No title is mapped.
#[cfg(windows)]
pub fn prepare_native_pipeline_device() -> Result<(),String> {
    let mut object = std::ptr::null();
    let version = device::CHECKED_VERSION;
    let hr = create_native_device_v6(std::ptr::null(), &version, &device::IID, &mut object);
    if hr != scarlett_gpu::object::S_OK || object.is_null() {
        return Err(format!("PC device ABI failed: {hr:#x}"));
    }
    Ok(())
}

/// Diagnostic entry for the exact versioned adapters, no game code involved.
#[cfg(windows)]
pub fn pc_hardware_probe() -> Result<(), String> {
    use super::pc_memory::{PcMemoryStatisticsV5, PcTransferMemory, WorkingSet};
    prepare_native_pipeline_device()?;
    device::pc_hardware_probe()?;
    device::pc_resources_probe()?;
    #[cfg(feature="diagnostics")]
    super::pc_memory::pc_mapping_probe()?;
    device::pc_queue_probe()?;
    let mut before = WorkingSet::default();
    if PcMemoryStatisticsV5(0x20000001,&mut before) == 0 ||
        before.title_limit == 0 || before.title_used == 0 ||
        before.gpu_optimal_limit != 0 || before.gpu_optimal_used != 0 {
        return Err("invalid native CPU memory statistics".into());
    }
    if PcMemoryStatisticsV5(0x20000001,std::ptr::null_mut()) != 0 {
        return Err("null statistics output accepted".into());
    }
    let mut after = WorkingSet::default();
    if PcTransferMemory(0,2<<20) == 0 ||
        PcMemoryStatisticsV5(0x20000001,&mut after) == 0 ||
        before.title_limit.checked_sub(after.title_limit) != Some(2<<20) {
        return Err("PC transfer budget contract failed".into());
    }
    println!("PC_PROBE cpu_limit={} cpu_pressure={} gpu_optimal_cpu_class={} transfer_bytes={}",
        before.title_limit,before.title_used,before.gpu_optimal_limit,2<<20);
    println!("PC_PROBE PASS");
    Ok(())
}

/// Entry points used by the PC title. The device and VA functions preserve
/// the title's ABI. Root signature serialization delegates to system D3D12
/// after translating the title's flags.
pub(crate) fn pc_module() -> HleModule {
    HleModule {
        name: "pcgfx",
        dlls: &["pcgfx.dll"],
        exports: vec![
            HleExport {
                name: NATIVE_VA_ABI_V1,
                address: configure_native_va_v1 as *const () as usize,
            },
            HleExport {
                name: NATIVE_DEVICE_ABI_V2,
                address: create_native_device_v2 as *const () as usize,
            },
            HleExport {
                name: NATIVE_VA_ABI_V2,
                address: configure_native_va_v2 as *const () as usize,
            },
            HleExport {
                name: NATIVE_DEVICE_ABI_V3,
                address: create_native_device_v3 as *const () as usize,
            },
            HleExport {
                name: NATIVE_DEVICE_ABI_V4,
                address: create_native_device_v4 as *const () as usize,
            },
            HleExport {
                name: NATIVE_DEVICE_ABI_V5,
                address: create_native_device_v5 as *const () as usize,
            },
            HleExport {
                name: NATIVE_DEVICE_ABI_V6,
                address: create_native_device_v6 as *const () as usize,
            },
            HleExport {
                name: "D3D12SerializeVersionedRootSignature",
                address: scarlett_gpu::root::serialize_versioned as *const () as usize,
            },
        ],
    }
}

pub(crate) fn module() -> HleModule {
    let mut exports = pc_module().exports;
    exports.extend([
        HleExport {
            name: "D3D12ConfigureVirtualMemoryX",
            address: device::configure_virtual_memory as *const () as usize,
        },
        HleExport {
            name: "D3D12XboxCreateDevice",
            address: create_device as *const () as usize,
        },
        HleExport {
            name: "D3D12SerializeRootSignature",
            address: scarlett_gpu::root::serialize as *const () as usize,
        },
        // The AMD upscaler's (Series S).
        HleExport {
            name: "D3D12CreateRootSignatureDeserializer",
            address: scarlett_gpu::root::create_deserializer as *const () as usize,
        },
        // A data import: the title reads the id at this address.
        HleExport {
            name: "IID_ID3D12Device",
            address: (&raw const device::IID) as usize,
        },
    ]);
    HleModule { name: "d3d12x", dlls: &["d3d12_xs.dll"], exports }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HleResolver, HostPolicy};
    use scarlett_loader::ImportResolver;
    use scarlett_loader::Resolution;
    use scarlett_pe::ImportSymbol;

    #[test]
    fn pc_graphics_imports_bind_the_title_contract() {
        let resolver = HleResolver::new(HostPolicy::none());
        for (name, expected) in [
            (NATIVE_VA_ABI_V1, configure_native_va_v1 as *const () as usize),
            (NATIVE_DEVICE_ABI_V2, create_native_device_v2 as *const () as usize),
            (NATIVE_VA_ABI_V2, configure_native_va_v2 as *const () as usize),
            (NATIVE_DEVICE_ABI_V3, create_native_device_v3 as *const () as usize),
            (NATIVE_DEVICE_ABI_V4, create_native_device_v4 as *const () as usize),
            (NATIVE_DEVICE_ABI_V5, create_native_device_v5 as *const () as usize),
            (NATIVE_DEVICE_ABI_V6, create_native_device_v6 as *const () as usize),
            (
                "D3D12SerializeVersionedRootSignature",
                scarlett_gpu::root::serialize_versioned as *const () as usize,
            ),
        ] {
            let symbol = ImportSymbol::Name { hint: 0, name: name.into() };
            for dll in ["pcgfx.dll", "d3d12_xs.dll"] {
                let Resolution::Found { address, .. } = resolver.resolve(dll, &symbol) else {
                    panic!("unresolved {dll}!{name}");
                };
                assert_eq!(address, expected);
            }
        }
        let legacy = ImportSymbol::Name { hint: 0, name: "D3D12XboxCreateDevice".into() };
        assert!(matches!(resolver.resolve("pcgfx.dll", &legacy), Resolution::Missing));
    }

    #[test]
    fn native_va_v1_and_legacy_imports_resolve() {
        let r = HleResolver::new(HostPolicy::none());
        for (name, expected) in [
            (NATIVE_VA_ABI_V1, configure_native_va_v1 as *const () as usize),
            ("D3D12ConfigureVirtualMemoryX", device::configure_virtual_memory as *const () as usize),
        ] {
            let symbol = ImportSymbol::Name { hint: 1, name: name.into() };
            let Resolution::Found { address, .. } = r.resolve("d3d12_xs.dll", &symbol) else {
                panic!("memory ABI not bound: {name}");
            };
            assert_eq!(address, expected);
        }
        assert_eq!(
            configure_native_va_v1(std::ptr::null_mut()),
            device::configure_virtual_memory(std::ptr::null_mut()),
        );
    }

    #[test]
    fn native_device_v2_and_legacy_imports_resolve() {
        let r = HleResolver::new(HostPolicy::none());
        for (name, expected) in [
            (NATIVE_DEVICE_ABI_V2, create_native_device_v2 as *const () as usize),
            ("D3D12XboxCreateDevice", create_device as *const () as usize),
        ] {
            let symbol = ImportSymbol::Name { hint: 9, name: name.into() };
            let Resolution::Found { address, .. } = r.resolve("d3d12_xs.dll", &symbol) else {
                panic!("device ABI not bound: {name}");
            };
            assert_eq!(address, expected);
        }
    }

    #[test]
    fn the_interface_id_import_is_bound_to_data() {
        let symbol = ImportSymbol::Name {
            hint: 0,
            name: "IID_ID3D12Device".into(),
        };
        let r = HleResolver::new(HostPolicy::none());
        let Resolution::Found { address, .. } = r.resolve("d3d12_xs.dll", &symbol) else {
            panic!("not bound");
        };
        // SAFETY: the address is our static id.
        assert_eq!(unsafe { *(address as *const [u8; 16]) }, device::IID);
    }
}
