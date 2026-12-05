//! Legacy XMem and kernel memory ABI aliases for the native PC manager.
//!
//! There is no allocator, mapping registry or worker pool here. Both imported
//! spellings use the same canonical PC handlers and guest-compatible layouts.
#![allow(non_snake_case)]

use crate::{HleModule, hle_export};
// Windows VirtualFree is registered by the native PC memory module.

pub use super::pc_memory::{
    BasicInformation, WorkingSet, SunwardMemoryStatisticsV3,
    PcAllocDefault, PcFreeDefault, PcMemoryStatisticsV4,
    PcAlloc as XMemAlloc,
    PcFree as XMemFree,
    PcAllocDefault as XMemAllocDefault,
    PcFreeDefault as XMemFreeDefault,
    PcIsToolsMemAvailable as XMemIsToolsMemAvailable,
    PcAllocatePhysicalPages as XMemAllocatePhysicalPages,
    PcFreePhysicalPages as XMemFreePhysicalPages,
    PcMapPhysicalPages as XMemMapPhysicalPages,
    PcMapPhysicalPagesScatter as XMemMapPhysicalPagesScatter,
    PcVirtualAlloc as XMemVirtualAlloc,
    PcVirtualQuery as XMemVirtualQuery,
    PcGetWorkingSetStatistics as XMemGetWorkingSetStatistics,
    PcTransferMemory as XMemTransferMemory,
    map_alias, map_aliases,
};

// Only title-facing ABI aliases remain here; engine code calls pc_memory directly.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(SunwardMemoryStatisticsV3),
            hle_export!(XMemTransferMemory),
        ],
    }
}


#[cfg(test)]
mod abi_tests {
    use super::*;
    use crate::{HleResolver, HostPolicy};
    use crate::modules::pc_memory as pc;
    use scarlett_loader::{ImportResolver, Resolution};
    use scarlett_pe::ImportSymbol;

    fn resolved(resolver: &HleResolver, dll: &str, name: &str) -> usize {
        let symbol = ImportSymbol::Name { hint: 0, name: name.into() };
        let Resolution::Found { address, .. } = resolver.resolve(dll, &symbol) else {
            panic!("missing memory ABI {dll}!{name}");
        };
        address
    }

    #[test]
    fn legacy_and_pc_exports_share_canonical_handlers() {
        let resolver = HleResolver::new(HostPolicy::none());
        let pairs = [
            ("XMemAlloc", "PcAlloc", pc::PcAlloc as *const () as usize),
            ("XMemFree", "PcFree", pc::PcFree as *const () as usize),
            ("XMemAllocDefault", "PcAllocDefault", pc::PcAllocDefault as *const () as usize),
            ("XMemFreeDefault", "PcFreeDefault", pc::PcFreeDefault as *const () as usize),
            ("XMemIsToolsMemAvailable", "PcIsToolsMemAvailable", pc::PcIsToolsMemAvailable as *const () as usize),
            ("XMemAllocatePhysicalPages", "PcAllocatePhysicalPages", pc::PcAllocatePhysicalPages as *const () as usize),
            ("XMemFreePhysicalPages", "PcFreePhysicalPages", pc::PcFreePhysicalPages as *const () as usize),
            ("XMemMapPhysicalPages", "PcMapPhysicalPages", pc::PcMapPhysicalPages as *const () as usize),
            ("XMemMapPhysicalPagesScatter", "PcMapPhysicalPagesScatter", pc::PcMapPhysicalPagesScatter as *const () as usize),
            ("XMemVirtualAlloc", "PcVirtualAlloc", pc::PcVirtualAlloc as *const () as usize),
            ("XMemTransferMemory", "PcTransferMemory", pc::PcTransferMemory as *const () as usize),
        ];
        assert_eq!(module().exports.len(), 14);
        assert_eq!(pc::pc_module().exports.len(), 14);
        assert_eq!(pc::host_memory_module().exports.len(), 1);
        assert_eq!(pc::host_memory_module().exports[0].name, "VirtualFree");
        assert!(!module().exports.iter().any(|e| e.name == "VirtualFree"));
        for (legacy, current, canonical) in pairs {
            assert_eq!(resolved(&resolver, "xmem.dll", legacy), canonical);
            assert_eq!(resolved(&resolver, "pcvm.dll", current), canonical);
        }
        assert_eq!(resolved(&resolver, "xmem.dll", "XMemVirtualQuery"), pc::PcVirtualQuery as *const () as usize);
        assert_eq!(resolved(&resolver, "xmem.dll", "XMemGetWorkingSetStatistics"), pc::PcGetWorkingSetStatistics as *const () as usize);
        assert_eq!(resolved(&resolver, "xmem.dll", "SunwardMemoryStatisticsV3"), pc::SunwardMemoryStatisticsV3 as *const () as usize);
        assert_eq!(resolved(&resolver, "pcvm.dll", "PcMemoryStatisticsV4"), pc::PcMemoryStatisticsV4 as *const () as usize);
        for dll in ["kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-l1-1-0.dll"] {
            assert_eq!(resolved(&resolver, dll, "VirtualFree"), pc::PcVirtualFree as *const () as usize);
        }
    }

    #[test]
    fn default_heap_allocations_free_through_either_abi() {
        let attrs = 16u64 << 24;
        for legacy_first in [false, true] {
            let at = if legacy_first { XMemAllocDefault(65537, attrs) }
                else { pc::PcAllocDefault(65537, attrs) };
            assert!(!at.is_null());
            assert_eq!(at as usize % 65536, 0);
            // SAFETY: this live allocation covers all 65537 writable bytes.
            unsafe { at.cast::<u8>().write_bytes(0x5a, 65537) };
            if legacy_first { pc::PcFreeDefault(at, attrs); }
            else { XMemFreeDefault(at, attrs); }
        }
    }
}
