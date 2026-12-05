//! Ambient fallback after a compute dispatch.
use super::*;
use windows::core::Interface;

// Validate the guest view's class, but obtain the actual resource from the
// physical descriptor snapshot. Placed views have no resource-object handle;
// resolving them again here could create a second backing or use stale state.
fn ambient_texture_view(kind: ResourceType, view: &View) -> bool {
    match (kind, view) {
        (ResourceType::Srv, View::Shader(r, _))
        | (ResourceType::Uav, View::Unordered(r, _, _)) => *r != 0,
        (ResourceType::Srv | ResourceType::Uav, View::Placed(unordered, resource, desc)) =>
            *unordered == (kind == ResourceType::Uav)
                && matches!(resource[0], 2..=4)
                && (desc[10] != 0 || desc[11] != 0),
        _ => false,
    }
}

impl State {
    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    pub(in crate::draw) fn ambient(
        &self,
        list: &HostList,
        p: &HostPipeline,
        role: crate::ambient::Role,
    ) -> bool {
        use crate::ambient::{AIR, DEPTH, LIGHT, RADIANCE, Role, Views};
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let Some(title_heap) =
            (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This))
        else {
            return false;
        };
        let Some(heap) = title_heap.host() else {
            return false;
        };
        let entry = |kind: ResourceType, (slot, offset): (u8, u32)| {
            t.used.iter().find(|u| {
                u.kind == kind
                    && u.root == RootType::Table
                    && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            // The post-pass must use the very same CBV/SRV/UAV heap and
            // relocated table as the dispatch it follows.
            if !std::ptr::eq(self.heap_of(*table)?, title_heap) {
                return None;
            }
            let handle = table.checked_add(u64::from(offset).checked_mul(4)?)?;
            table_plan::checked_table_span(handle, title_heap.start, heap.count(), 1, 32)?;
            let view = crate::descriptor::view(handle)?;
            if !ambient_texture_view(kind, &view) {
                return None;
            }
            let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
                Some(m) => m.1,
                // In a virtual heap only an explicitly relocated table
                // supplies a physical offset. A guest offset is unrelated.
                None if heap.is_virtualized() => return None,
                None => self.user_value(true, slot, RootType::Table, 0),
            };
            let index = table_plan::physical_table_index(start, offset)?;
            let gpu = heap.gpu_handle(index)?;
            let backing = heap.kept_in(index)?;
            // SAFETY: a live resource retained by the published slot.
            let desc = unsafe { backing.GetDesc() };
            if !matches!(desc.Dimension, D3D12_RESOURCE_DIMENSION_TEXTURE2D | D3D12_RESOURCE_DIMENSION_TEXTURE3D) {
                return None;
            }
            let identity = backing.as_raw() as usize;
            list.keep(&backing);
            Some((desc, gpu, identity))
        };
        if role == Role::Gather {
            // Each place the light from behind may be written to, once an
            // image: the program's own register there, and an image of a
            // format that form of the light can have.
            let mut cleared: crate::small_list::Few<usize, 8> = Default::default();
            let mut recorded = false;
            for (slot, offset, register) in crate::ambient::BACKLIGHT {
                let ours = t.used.iter().any(|u| {
                    u.kind == ResourceType::Uav
                        && u.root == RootType::Table
                        && (u.slot, u.table_offset_dwords, u.lower_bound)
                            == (slot, offset, register)
                });
                let Some((of, image, resource)) =
                    entry(ResourceType::Uav, (slot, offset)).filter(|_| ours)
                else {
                    continue;
                };
                let plane = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D;
                let Some(form) =
                    crate::ambient::backlight_form(offset, of.Format.0).filter(|_| plane)
                else {
                    continue;
                };
                if cleared.contains(&resource) {
                    continue;
                }
                cleared.push(resource);
                if !crate::ambient::clear_backlight(
                    list,
                    image,
                    [of.Width as u32, of.Height],
                    form,
                    offset,
                ) {
                    break;
                }
                recorded = true;
            }
            if !recorded {
                once!(
                    "translucent surfaces' light from behind left as it is: another image or other tables"
                );
            }
            return recorded;
        }
        let at = match role {
            Role::Resolve => LIGHT,
            Role::Radiance => RADIANCE,
            Role::Air => AIR,
            Role::Gather => return false,
        };
        let image = entry(ResourceType::Uav, at);
        let depth = match role {
            Role::Resolve => entry(ResourceType::Srv, DEPTH),
            Role::Radiance | Role::Air | Role::Gather => image,
        };
        let (Some((of, image, _)), Some((seen, depth, _))) = (image, depth) else {
            once!(?role, "no stand-in for the indirect light: other tables");
            return false;
        };
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT.)
        let format = if role == Role::Resolve { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        if of.Format.0 != format
            || (seen.Width, seen.Height) != (of.Width, of.Height)
            || volume != (role == Role::Air)
            || (role == Role::Resolve && seen.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D)
        {
            once!(
                ?role,
                format = of.Format.0,
                "no stand-in for the indirect light: another image"
            );
            return false;
        }
        crate::ambient::after(
            list,
            role,
            &Views {
                image,
                depth,
                size: [of.Width as u32, of.Height],
                slices: u32::from(of.DepthOrArraySize),
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ambient_accepts_only_backed_texture_views_of_the_bound_kind() {
        let mut shape = [0u32; 14];
        let mut view = [0u32; 16];
        shape[0] = 3;
        view[10] = 0x10000;
        assert!(ambient_texture_view(ResourceType::Srv, &View::Placed(false, shape, view)));
        assert!(ambient_texture_view(ResourceType::Uav, &View::Placed(true, shape, view)));
        assert!(!ambient_texture_view(ResourceType::Uav, &View::Placed(false, shape, view)));
        assert!(!ambient_texture_view(ResourceType::Srv, &View::Placed(true, shape, view)));
        shape[0] = 1;
        assert!(!ambient_texture_view(ResourceType::Srv, &View::Placed(false, shape, view)));
        shape[0] = 3;
        view[10] = 0;
        assert!(!ambient_texture_view(ResourceType::Srv, &View::Placed(false, shape, view)));
        assert!(!ambient_texture_view(ResourceType::Srv, &View::Shader(0, None)));
        assert!(!ambient_texture_view(ResourceType::Uav, &View::Unordered(0, 0, None)));
    }
}
