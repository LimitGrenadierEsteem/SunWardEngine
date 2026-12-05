//! Implementations, one module per area of the console API.
//!
//! Adding an API: write an `extern "system"` function named exactly like
//! the import, then list it with `hle_export!` in the module's `module()`.
//! Run `scarlett census` over your titles to see what is still missing.
//!
//! Planned areas (driven by census results, not by completeness):
//! `file` (package paths), `thread` (TLS callbacks for title threads),
//! `xaudio2`, `xstore` stubs.

#[cfg(windows)]
pub mod apu;
pub mod audio;
pub mod bink;
pub mod d3d12x;
pub mod display;
pub mod dsp;
#[cfg(windows)]
pub mod dstorage;
pub mod ffx_trace;
#[cfg(windows)]
mod native_storage;
#[cfg(windows)]
pub use native_storage::preflight as native_storage_preflight;
#[cfg(windows)]
pub mod files;
pub mod gameinput;
pub mod kernel;
#[cfg(windows)]
pub mod lifecycle;
#[cfg(windows)]
pub mod media;
#[cfg(windows)]
pub mod net;
#[cfg(windows)]
pub mod prefetch;
pub mod rpcrt4;
pub mod speech;
pub mod storage;
#[cfg(windows)]
pub(crate) mod waitlog;
pub mod xasync;
pub mod xg;
pub mod xgame;
pub mod xgameruntime;
pub mod xgamesave;
pub mod xgameui;
#[cfg(windows)]
pub mod pc_memory;
#[cfg(windows)]
pub mod xmem;
pub mod xnetworking;
pub mod xpackage;
pub mod xstore;
pub mod xsystem;
pub mod xuser;

use crate::HleModule;

pub(crate) fn all() -> Vec<HleModule> {
    let mut all = vec![
        kernel::module(),
        xgameruntime::module(),
        gameinput::module(),
        d3d12x::module(),
        d3d12x::pc_module(),
        audio::module(),
        audio::pc_module(),
        dsp::module(),
        dsp::pc_module(),
        xg::module(),
    ];
    #[cfg(windows)]
    all.push(apu::module());
    #[cfg(windows)]
    all.push(apu::pc_module());
    #[cfg(windows)]
    all.push(media::module());
    #[cfg(windows)]
    all.push(dstorage::module());
    #[cfg(windows)]
    all.push(dstorage::pc_module());
    #[cfg(windows)]
    all.push(files::module());
    #[cfg(windows)]
    all.push(lifecycle::module());
    #[cfg(windows)]
    all.push(net::module());
    all.push(rpcrt4::module());
    #[cfg(windows)]
    all.push(xmem::module());
    #[cfg(windows)]
    all.push(pc_memory::host_memory_module());
    #[cfg(windows)]
    all.push(pc_memory::pc_module());
    #[cfg(windows)]
    all.push(xsystem::module());
    all
}

#[cfg(test)]
mod pc_import_tests {
    use super::*;
    use crate::{HleResolver, HostPolicy};
    use scarlett_loader::{ImportResolver, Resolution};
    use scarlett_pe::ImportSymbol;

    fn check_exports(pc_dll: &str, legacy_dll: &str, exports: &[(&str, &str, usize)]) {
        // A denied host fallback proves these names are registered by the
        // runtime itself; finding a similarly named system DLL cannot pass.
        let resolver = HleResolver::new(HostPolicy::none());
        assert!(pc_dll.len() <= legacy_dll.len());
        for &(pc_name, legacy_name, expected) in exports {
            // The patched PE reuses each original ASCII name's byte span.
            assert!(pc_name.len() <= legacy_name.len(), "{pc_name}");
            for (dll, name) in [(pc_dll, pc_name), (legacy_dll, legacy_name)] {
                let symbol = ImportSymbol::Name {
                    hint: 0,
                    name: name.into(),
                };
                let Resolution::Found { address, .. } = resolver.resolve(dll, &symbol) else {
                    panic!("missing runtime import {dll}!{name}");
                };
                assert_eq!(address, expected, "wrong backend for {dll}!{name}");
            }
        }
    }

    #[test]
    fn pc_audio_imports_resolve_to_software_backends() {
        check_exports(
            "pcau.dll",
            "AcpHal.dll",
            &[
                (
                    "PcHalAllocateShapeContexts",
                    "AcpHalAllocateShapeContexts",
                    audio::AcpHalAllocateShapeContexts as *const () as usize,
                ),
                (
                    "PcHalCreate",
                    "AcpHalCreate",
                    audio::AcpHalCreate as *const () as usize,
                ),
                (
                    "PcHalReleaseShapeContexts",
                    "AcpHalReleaseShapeContexts",
                    audio::AcpHalReleaseShapeContexts as *const () as usize,
                ),
                (
                    "PcAAlloc",
                    "ApuAlloc",
                    audio::ApuAlloc as *const () as usize,
                ),
                (
                    "PcACreateHeap",
                    "ApuCreateHeap",
                    audio::ApuCreateHeap as *const () as usize,
                ),
                (
                    "PcAFree",
                    "ApuFree",
                    audio::ApuFree as *const () as usize,
                ),
                (
                    "PcAIsVirtualAddressValid",
                    "ApuIsVirtualAddressValid",
                    audio::ApuIsVirtualAddressValid as *const () as usize,
                ),
                (
                    "PcAMapAddress",
                    "ApuMapApuAddress",
                    audio::ApuMapApuAddress as *const () as usize,
                ),
                (
                    "PcAMapVirtualAddress",
                    "ApuMapVirtualAddress",
                    audio::ApuMapVirtualAddress as *const () as usize,
                ),
            ],
        );
    }

    #[test]
    fn pc_dsp_imports_resolve_to_existing_compatibility_stubs() {
        check_exports(
            "pcds.dll",
            "chad.dll",
            &[
                (
                    "PcDsActivate",
                    "XDspActivate",
                    dsp::XDspActivate as *const () as usize,
                ),
                (
                    "PcDsConnectWithMaximumStreamLimit",
                    "XDspConnectWithMaximumStreamLimit",
                    dsp::XDspConnectWithMaximumStreamLimit as *const () as usize,
                ),
                (
                    "PcDsDeactivate",
                    "XDspDeactivate",
                    dsp::XDspDeactivate as *const () as usize,
                ),
                (
                    "PcDsDisconnect",
                    "XDspDisconnect",
                    dsp::XDspDisconnect as *const () as usize,
                ),
                (
                    "PcDsSubmitCommand",
                    "XDspSubmitCommand",
                    dsp::XDspSubmitCommand as *const () as usize,
                ),
            ],
        );
    }

    #[cfg(windows)]
    #[test]
    fn pc_opus_imports_resolve_to_cpu_decoder() {
        check_exports(
            "pcop.dll",
            "xapu.dll",
            &[
                (
                    "PcOpConnect",
                    "XApuConnect",
                    apu::XApuConnect as *const () as usize,
                ),
                (
                    "PcOpDequeueResult",
                    "XApuDequeueResult",
                    apu::XApuDequeueResult as *const () as usize,
                ),
                (
                    "PcOpDisconnect",
                    "XApuDisconnect",
                    apu::XApuDisconnect as *const () as usize,
                ),
                (
                    "PcOpEnqueueCommand",
                    "XApuEnqueueCommand",
                    apu::XApuEnqueueCommand as *const () as usize,
                ),
                (
                    "PcOpGetResultCount",
                    "XApuGetResultCount",
                    apu::XApuGetResultCount as *const () as usize,
                ),
            ],
        );
    }

    #[cfg(windows)]
    #[test]
    fn pc_storage_import_resolves_to_guest_abi_adapter() {
        check_exports(
            "pcio.dll",
            "XCRDAPI.dll",
            &[(
                "PcIoGetFactory",
                "DStorageGetFactory",
                dstorage::DStorageGetFactory as *const () as usize,
            )],
        );
    }
}

