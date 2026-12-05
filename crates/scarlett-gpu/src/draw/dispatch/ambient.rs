//! Ambient fallback after a compute dispatch.
use super::*;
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
            let handle = table.checked_add(u64::from(offset).checked_mul(4)?)?;
            table_plan::checked_table_span(handle, title_heap.start, heap.count(), 1, 32)?;
            let resource = match crate::descriptor::view(handle)? {
                View::Shader(r, _) | View::Unordered(r, ..) => r,
                _ => return None,
            };
            let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
                Some(m) => m.1,
                // In a virtual heap only an explicitly relocated table
                // supplies a physical offset. A guest offset is unrelated.
                None if heap.is_virtualized() => return None,
                None => self.user_value(true, slot, RootType::Table, 0),
            };
            let host = crate::resource::host_resource(resource as This)?;
            // SAFETY: a live resource.
            let desc = unsafe { host.texture.GetDesc() };
            let index = table_plan::physical_table_index(start, offset)?;
            Some((desc, heap.gpu_handle(index)?, resource))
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
