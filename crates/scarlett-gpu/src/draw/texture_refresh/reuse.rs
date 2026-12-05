//! Resolve reusable textures without creating or enlarging host resources.
use super::*;

pub(super) fn resolve(
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    handle: Option<u64>,
) -> Option<(View, This, std::sync::Arc<crate::resource::HostTexture>)> {
    handle
        .filter(|&handle| host.texture_slot_made_from(index, handle))
        .and_then(crate::descriptor::view)
        .and_then(|view| {
            let (resource, first) = match &view {
                View::Shader(object, _) => (*object as This, 0),
                View::Placed(false, resource, desc) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    (
                        crate::resource::placed_known(address, resource)?,
                        crate::resource::first_mip(desc),
                    )
                }
                _ => return None,
            };
            // Alias copies may create a UAV transfer buffer or grow
            // a source texture: leave them to the normal budget.
            if crate::resource::alias_of(resource).is_some() {
                return None;
            }
            let copy = crate::resource::made_copy(resource)?;
            (copy.tiled.is_none() && first >= copy.base).then_some((view, resource, copy))
        })
}
