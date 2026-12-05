//! Record upload commands with the scoped picking hint.
use super::*;

pub(super) fn upload(
    list: &HostList,
    view: Option<&View>,
    placed: Option<&View>,
    reuse_only: bool,
    ahead: bool,
    there: Option<u64>,
    partly: Option<u64>,
) -> bool {
    let before_upload = list.epoch();
    let _ = crate::residency::take_staging_deferred();
    if let Some(view) = view
        && !ahead
    {
        // (What was found mapped of it a moment ago is not asked
        // again, unless the host copy may need more.)
        crate::texture::with_picking(
            there.filter(|_| partly.is_none()).unwrap_or(u64::MAX),
            || {
                let _span = crate::texture::tex_span(15, 0);
                if reuse_only {
                    // Already resolved without growth: do not re-enter
                    // placed_texture/texture_at/want_level in readable.
                    let first = match view {
                        View::Placed(_, _, desc) => crate::resource::first_mip(desc),
                        _ => 0,
                    };
                    readable_resolved(list, ResourceType::Srv, placed.unwrap_or(view), first);
                } else {
                    readable(list, ResourceType::Srv, view);
                }
            },
        );
    }
    // An already-prepared view may add no command to this list.
    // Only newly recorded work advances the synchronous batch.
    list.epoch() != before_upload
}
