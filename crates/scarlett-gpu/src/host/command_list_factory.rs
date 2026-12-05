//! command list factory for Host.
use super::*;

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn capabilities(&self) -> &Capabilities {
        self.capabilities.get_or_init(|| {
            fn query<T>(device: &ID3D12Device, feature: D3D12_FEATURE, value: &mut T) -> bool {
                // SAFETY: the caller passes the structure corresponding to the feature.
                unsafe {
                    device.CheckFeatureSupport(
                        feature,
                        (value as *mut T).cast(),
                        std::mem::size_of::<T>() as u32,
                    )
                }
                .is_ok()
            }
            let mut c = Capabilities::default();
            for requested in [
                D3D_SHADER_MODEL_6_6,
                D3D_SHADER_MODEL_6_5,
                D3D_SHADER_MODEL_6_0,
                D3D_SHADER_MODEL_5_1,
            ] {
                let mut m = D3D12_FEATURE_DATA_SHADER_MODEL {
                    HighestShaderModel: requested,
                };
                if query(&self.device, D3D12_FEATURE_SHADER_MODEL, &mut m) {
                    c.shader_model = m.HighestShaderModel.0;
                    break;
                }
            }
            let mut o7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            if query(&self.device, D3D12_FEATURE_D3D12_OPTIONS7, &mut o7) {
                c.mesh_tier = o7.MeshShaderTier.0;
            }
            let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
            if query(&self.device, D3D12_FEATURE_D3D12_OPTIONS1, &mut o1) && o1.WaveOps.as_bool() {
                c.wave_min = o1.WaveLaneCountMin;
                c.wave_max = o1.WaveLaneCountMax;
            }
            let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
            if query(&self.device, D3D12_FEATURE_D3D12_OPTIONS5, &mut o5) {
                c.ray_tier = o5.RaytracingTier.0;
            }
            let mut o2 = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            if query(&self.device, D3D12_FEATURE_D3D12_OPTIONS2, &mut o2) {
                c.depth_bounds = o2.DepthBoundsTestSupported.as_bool();
            }
            let mut o19 = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
            if query(&self.device, D3D12_FEATURE_D3D12_OPTIONS19, &mut o19) {
                c.aniso_point_mip = o19.AnisoFilterWithPointMipSupported.as_bool();
            }
            c.mesh = native_mesh(c.mesh_tier, c.shader_model);
            tracing::info!(
                mesh = c.mesh,
                shader_model = c.shader_model,
                mesh_tier = c.mesh_tier,
                wave_min = c.wave_min,
                wave_max = c.wave_max,
                ray_tier = c.ray_tier,
                depth_bounds = c.depth_bounds,
                aniso_point_mip = c.aniso_point_mip,
                "host GPU capabilities"
            );
            c
        })
    }

    pub(crate) fn mesh_shaders(&self) -> bool {
        self.capabilities().mesh
    }
    pub(crate) fn depth_bounds(&self) -> bool {
        self.capabilities().depth_bounds
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        scarlett_core::profile_scope!("new_list", 1);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list();
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list for a prelude.
    pub(super) fn make_prelude(&self) -> Option<Prelude> {
        let mut api = "ID3D12Device::CreateCommandAllocator";
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator = self
                    .device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                api = "ID3D12Device::CreateCommandList";
                let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &allocator,
                    None,
                )?;
                api = "ID3D12GraphicsCommandList::Close";
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => Some(prelude),
            Err(e) => {
                tracing::warn!(api, hresult = %format_args!("{:#010x}", e.code().0 as u32), error = %e, "no host list for a prelude");
                // Report the first failed API now, before a cached None can
                // turn it into the later generic state-prelude failure.
                // SAFETY: a plain query; fail collects the removal context.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    fail(format_args!(
                        "host prelude {api} failed ({e}; HRESULT {:#010x})",
                        e.code().0 as u32
                    ));
                }
                None
            }
        }
    }

    pub(super) fn make_list(&self) -> windows::core::Result<HostList> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None,
            )?;
            let prelude = OnceLock::new();
            if !lazy_prelude() {
                let _ = prelude.set(self.make_prelude());
            }
            #[cfg(feature = "diagnostics")]
            let notes = std::sync::Arc::<Mutex<Vec<Note>>>::default();
            let pipelines = std::sync::Arc::<Mutex<std::collections::BTreeSet<String>>>::default();
            #[cfg(feature = "diagnostics")]
            let indirects = indirects::Shared::default();
            #[cfg(feature = "diagnostics")]
            if dred_on() || dred_light() {
                static NUMBER: AtomicU32 = AtomicU32::new(0);
                let number = NUMBER.fetch_add(1, Ordering::Relaxed);
                name(&list, || format!("scarlett host list {number}"));
                let mut all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                if number.is_multiple_of(256) {
                    all.retain(|_, l| l.0.strong_count() > 0);
                }
                all.insert(
                    number,
                    (
                        std::sync::Arc::downgrade(&notes),
                        std::sync::Arc::downgrade(&pipelines),
                        std::sync::Arc::downgrade(&indirects),
                    ),
                );
            }
            Ok(HostList {
                allocator,
                list,
                deferred: Mutex::default(),
                scratch: ScratchArena::default(),
                states: Mutex::default(),
                twins: Mutex::default(),
                prelude,
                pipelines,
                #[cfg(feature = "diagnostics")]
                indirects,
                budget: OnceLock::new(),
                card_budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                mesh_scratch: Mutex::default(),
                batch_args: Mutex::default(),
                coming: Mutex::default(),
                epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                recording_id: std::sync::atomic::AtomicU64::new(next_epoch()),
                native_open: std::sync::atomic::AtomicBool::new(true),
                native_recorded: std::sync::atomic::AtomicBool::new(false),
                _alive: Counted::new(),
                #[cfg(feature = "diagnostics")]
                notes,
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
            })
        }
    }
}
