//! device creation.
use super::*;

pub(super) static HOST: OnceLock<Option<Host>> = OnceLock::new();

/// The host GPU if it is made already.
pub(crate) fn made_host() -> Option<&'static Host> {
    HOST.get()?.as_ref()
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
pub(crate) fn host() -> Option<&'static Host> {
    let host = HOST
        .get_or_init(|| match create() {
            Ok(host) => Some(host),
            Err(e) => {
                tracing::warn!(error = %e, "no host D3D12 device; command lists will not run");
                None
            }
        })
        .as_ref();
    if let Some(h) = host {
        crate::indirect::prewarm(&h.device);
    }
    host
}

pub(super) fn create() -> windows::core::Result<Host> {
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics.
        let debug = cfg!(feature = "diagnostics") && crate::switch::on("SCARLETT_D3D12_DEBUG");
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
            // GPU-based validation (`SCARLETT_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if crate::switch::on("SCARLETT_D3D12_GBV")
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        if dred_any() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                if dred_on() || dred_light() {
                    dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                }
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                tracing::info!(
                    breadcrumbs = dred_on() || dred_light(),
                    markers = dred_on(),
                    "crash tracing on (device-removed data)"
                );
            } else {
                tracing::warn!(
                    "crash tracing asked for and not there: no device-removed data settings"
                );
            }
        }
        let mut device: Option<ID3D12Device> = None;
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        if cfg!(feature = "diagnostics") && crate::switch::on("SCARLETT_D3D12_WARP") {
            let adapter = warp_adapter()?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            tracing::info!("host device on the software adapter (WARP)");
        } else {
            // The high-performance adapter, as Windows' graphics preference
            // asks: the default adapter on an Optimus laptop is the iGPU.
            match high_performance_adapter() {
                Some((adapter, name))
                    if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_ok() =>
                {
                    tracing::info!(adapter = %name, "host device on the high-performance adapter");
                }
                _ => {
                    device = None;
                    D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?;
                }
            }
            // Whether a GPU hang ends the run or freezes the PC (#1054).
            crate::tdr::log();
        }
        let device = device.ok_or_else(windows::core::Error::empty)?;
        // Before anything is made with it (`SCARLETT_RECORD`).
        #[cfg(feature = "diagnostics")]
        crate::replay::record::from_env(&device);
        // `SCARLETT_D3D12_BACKGROUND=0`: the runtime's background work (the
        // driver compiling shaders again on the "D3D Background Thread"s,
        // for minutes after pipelines were made or loaded) is switched off.
        // An experiment: while those threads ran, the same shot took
        // 1,000-1,200 ms a frame, and 830-950 ms from the moment they
        // stopped (run 54, 08:32:01 to 08:32:06). Left as it is by default:
        // whether the card is slower with the shaders it then keeps is not
        // known.
        if std::env::var_os("SCARLETT_D3D12_BACKGROUND").is_some_and(|v| v == "0")
            && let Ok(device6) = device.cast::<ID3D12Device6>()
        {
            let set = device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                None,
                None,
            );
            tracing::info!(
                ok = set.is_ok(),
                "the host's background shader work is switched off (SCARLETT_D3D12_BACKGROUND=0)"
            );
        }
        let mut o3=D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
        let barycentrics=device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3,
            (&raw mut o3).cast(),size_of_val(&o3) as u32).is_ok()&&o3.BarycentricsSupported.as_bool();
        scarlett_shader::emit::set_host_barycentrics(barycentrics);
        tracing::info!(barycentrics,"host hardware barycentric capability");
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        scarlett_shader::emit::set_host_wave64_pair_sync(false);
        if device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut o1).cast(),
                size_of_val(&o1) as u32,
            )
            .is_ok()
        {
            tracing::info!(
                min = o1.WaveLaneCountMin,
                max = o1.WaveLaneCountMax,
                "host wave lanes"
            );
            scarlett_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
            // This backend relies on NVIDIA's progress between resident
            // warps of one thread group. It is not a generic D3D12 promise.
            // Resolve the adapter from the created device, including the
            // fallback/default-adapter path, before enabling the lowering.
            let pair_sync = {
                use windows::Win32::Graphics::Dxgi::{
                    CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS,
                    IDXGIAdapter1, IDXGIFactory4,
                };
                o1.WaveOps.as_bool()
                    && o1.WaveLaneCountMin == 32
                    && o1.WaveLaneCountMax == 32
                    && CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                        .and_then(|factory| {
                            factory.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid())
                        })
                        .and_then(|adapter| adapter.GetDesc1())
                        .is_ok_and(|desc| {
                            desc.VendorId == 0x10de
                                && desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0
                        })
            };
            scarlett_shader::emit::set_host_wave64_pair_sync(pair_sync);
            tracing::info!(
                pair_sync,
                "host wave64 paired-wave synchronization capability"
            );
            // (RDNA has waves of 32 and 64, the vendor's older cards of 64 alone.)
            let amd = crate::indirect::amd(&device);
            scarlett_shader::emit::set_host_rdna(
                amd && o1.WaveLaneCountMin == 32 && o1.WaveLaneCountMax == 64,
            );
        }
        // RDNA 4 (Navi 48: RX 9070, 9070 XT, Radeon AI PRO R9700; Navi 44:
        // RX 9060 XT) are AMD's device ids 0x7550-0x75ff; RDNA 3 lies below
        // (0x744c: RX 7900 XTX). Its shader compiler faults on a raw view's
        // size asked through the handle of a load (#73; ported from
        // avatarmanz/VIctory-7900XTX#357, GPL-3.0).
        let rdna4 = crate::indirect::rdna4(&device);
        scarlett_shader::emit::set_host_rdna4(rdna4);
        tracing::info!(rdna4, "host RDNA 4 check");
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let rtvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        if let Some(desc) = adapter.as_ref().and_then(|a| a.GetDesc1().ok()) {
            tracing::info!(
                dedicated_video_bytes = desc.DedicatedVideoMemory,
                dedicated_system_bytes = desc.DedicatedSystemMemory,
                shared_system_bytes = desc.SharedSystemMemory,
                vendor = desc.VendorId,
                device = desc.DeviceId,
                luid_low = desc.AdapterLuid.LowPart,
                luid_high = desc.AdapterLuid.HighPart,
                "native D3D12 adapter capacity"
            );
        }
        tracing::info!("host D3D12 device ready");
        // Said once here rather than only as one refusal per pipeline
        // (#168): without these flags nothing the title draws is made.
        if let Some(why) =
            crate::pipeline::host::runtime_refuses(crate::pipeline::host::DIRECTLY_INDEXED)
        {
            tracing::error!(
                %why,
                "the D3D12 runtime refuses directly indexed descriptor heaps (shader model 6.6),                  so every host pipeline will be refused; Windows 10's in-box runtime does this,                  and only a newer D3D12 runtime (the Agility SDK) takes them"
            );
        }
        Ok(Host {
            device,
            capabilities: OnceLock::new(),
            queue,
            fence,
            submitted: Mutex::new(0),
            event,
            rtvs,
            rtv_size,
            dsvs,
            dsv_size,
            next_dsv: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(None),
            adapter,
            fallback_view: OnceLock::new(),
            fallback_sampler: OnceLock::new(),
        })
    }
}

impl Host {
    /// The driver's version, as the system counts it (0: not known).
    pub(crate) fn driver(&self) -> i64 {
        let adapter = self.adapter.as_ref();
        // SAFETY: a plain query.
        adapter.map_or(0, |a| {
            unsafe { a.CheckInterfaceSupport(&IDXGIDevice::IID) }.unwrap_or(0)
        })
    }
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
pub(crate) fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}
