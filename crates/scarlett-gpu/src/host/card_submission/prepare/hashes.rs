//! First-use hash backing allocation and full-initialization tracking.
use super::*;
use std::sync::Arc;

pub(super) type Dirty = Vec<(Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>;

pub(super) fn ensure(
    host: &Host,
    declared: &[Declared],
    looked: &[&crate::picked::Range],
    dirty: &mut Dirty,
) -> ByCopy<()> {
    // A copy whose shader writes are declared for the first time gets
    // its bytes from before, whole.
    let mut whole = ByCopy::default();
    let mut dirty_ids = None::<ByCopy<()>>;
    for shadow in declared
        .iter()
        .map(|d| &d.0)
        .chain(looked.iter().map(|l| &l.0))
    {
        if shadow.card_make_before(|size| {
            let before = host.uav_buffer(crate::shadow::card_hash_bytes(size))?;
            name(&before, || {
                "title buffer on the card, hashes of its pieces".into()
            });
            Some(before)
        }) {
            let id = Arc::as_ptr(shadow) as usize;
            whole.insert(id, ());
            let ids = dirty_ids.get_or_insert_with(|| {
                dirty
                    .iter()
                    .map(|(s, _)| (Arc::as_ptr(s) as usize, ()))
                    .collect()
            });
            if ids.insert(id, ()).is_none() {
                dirty.push((shadow.clone(), Vec::new()));
            }
        }
    }
    whole
}
