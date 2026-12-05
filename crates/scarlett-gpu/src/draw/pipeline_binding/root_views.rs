//! Root descriptor tables, range validation and retained resource ownership.
use super::*;
fn bind_table(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    param: u32,
    compute: bool,
) -> bool {
    let Some(handle) = host.gpu_handle(index) else {
        return false;
    };
    // SAFETY: an open list; the slot is in the bound view heap.
    unsafe {
        if compute {
            list.list.SetComputeRootDescriptorTable(param, handle);
        } else {
            list.list.SetGraphicsRootDescriptorTable(param, handle);
        }
    }
    true
}
impl State {
    /// Bind an exact retained root UAV and return its actual shader bias.
    pub(in crate::draw) fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> Option<RootExtent> {
        let _phase = crate::slow_profile::scope("binding", "bind::root_uav", 0, "none");
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("SCARLETT_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb.saturating_mul(1 << 20))
        });
        let find = |a: u64| {
            let (s, logical) = crate::shadow::find_root(a)?;
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
                return None;
            }
            let span = s.native_span(a, logical.min(limit))?;
            Some((s, span))
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>, len: u64| {
            s.refresh(list, a, len);
            if writes {
                s.shader_writes(list, a, len, self.pipeline);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let a = address?;
            let (s, span) = find(a)?;
            let (_, _, extent) = RootExtent::plan(span.offset, span.len, s.width(), true)?;
            let gpu = span.gpu.checked_sub(u64::from(extent.bias))?;
            ready(a, &s, span.len);
            unsafe {
                if compute {
                    list.list.SetComputeRootUnorderedAccessView(param, gpu);
                } else {
                    list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                }
            }
            return Some(extent);
        }
        let heap = crate::descriptor::heap(*self.heaps.first().filter(|&&h| h != 0)? as This);
        let host = heap.host_lease()?;
        let key = (host.id(), address.unwrap_or(0));
        if let Some(slot) = self.root_uav_slots.get(&key) {
            if let Some((a, s)) = address.zip(slot.shadow.as_ref()) {
                ready(a, s, u64::from(slot.extent.bytes));
            }
            return bind_table(list, host, slot.index, param, compute).then_some(slot.extent);
        }
        let Some(index) = host
            .dynamic(1)
            .or_else(|| crate::host::recover_descriptor_slots(host, 1))
        else {
            crate::descriptor::pressure_drop(compute);
            return None;
        };
        list.keep_descriptor_heap(host);
        self.dynamic
            .push((std::ptr::from_ref(heap) as usize, host.id(), index, 1));
        let mut slot = RootSlot {
            index,
            shadow: None,
            extent: RootExtent::default(),
        };
        if let Some((a, (s, span))) = address.and_then(|a| Some((a, find(a)?))) {
            if let Some((offset, physical, extent)) = RootExtent::plan(span.offset, span.len, s.width(), true)
                && host.raw_uav_at(index, &s.buffer, offset, physical)
            {
                slot.extent = extent;
                ready(a, &s, span.len);
                slot.shadow = Some(s);
            } else {
                host.null_raw_uav_at(index);
            }
        } else {
            host.null_raw_uav_at(index);
        }
        // A missing root is an intentional null; a supplied address whose
        // backing could not be made resident is not. Do not cache or bind
        // the failed slot in the native profile. Nothing bound the
        // new slot, so the reservation can be returned immediately.
        if crate::resource::pc_native_profile::enabled()
            && address.is_some() && slot.shadow.is_none()
        {
            self.dynamic.pop();
            host.release(host.id(), index, 1);
            return None;
        }
        let extent = slot.extent;
        self.root_uav_slots.insert(key, slot);
        bind_table(list, host, index, param, compute).then_some(extent)
    }

    /// The shader bias is derived from the exact backing that was published
    /// into this native slot. Do not look up the guest address a second time.
    pub(in crate::draw) fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> Option<RootExtent> {
        let heap = crate::descriptor::heap(*self.heaps.first().filter(|&&h| h != 0)? as This);
        let host = heap.host_lease()?;
        let _phase = crate::slow_profile::scope("binding", "bind::root_srv_table", 0, "none");
        let key = (host.id(), address.unwrap_or(0), biased);
        if let Some(slot) = self.root_srv_slots.get(&key) {
            if let Some((a, s)) = address.zip(slot.shadow.as_ref()) {
                s.refresh(list, a, u64::from(slot.extent.bytes));
            }
            return bind_table(list, host, slot.index, param, compute).then_some(slot.extent);
        }
        let Some(index) = host
            .dynamic(1)
            .or_else(|| crate::host::recover_descriptor_slots(host, 1))
        else {
            crate::descriptor::pressure_drop(compute);
            return None;
        };
        list.keep_descriptor_heap(host);
        self.dynamic
            .push((std::ptr::from_ref(heap) as usize, host.id(), index, 1));
        let mut slot = RootSlot {
            index,
            shadow: None,
            extent: RootExtent::default(),
        };
        let found = address.and_then(|a| {
            let (s, logical) = crate::shadow::find_root(a)?;
            let span = s.native_span(a, logical)?;
            Some((a, s, span))
        });
        if let Some((a, s, span)) = found {
            if let Some((offset, physical, extent)) = RootExtent::plan(span.offset, span.len, s.width(), biased)
                && host.raw_at(index, &s.buffer, offset, physical)
            {
                slot.extent = extent;
                s.refresh(list, a, span.len);
                slot.shadow = Some(s);
            } else {
                host.null_raw_at(index);
            }
        } else {
            host.null_raw_at(index);
        }
        if crate::resource::pc_native_profile::enabled()
            && address.is_some() && slot.shadow.is_none()
        {
            self.dynamic.pop();
            host.release(host.id(), index, 1);
            return None;
        }
        let extent = slot.extent;
        self.root_srv_slots.insert(key, slot);
        bind_table(list, host, index, param, compute).then_some(extent)
    }
}
