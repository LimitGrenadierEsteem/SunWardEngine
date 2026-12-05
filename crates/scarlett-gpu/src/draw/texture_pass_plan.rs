//! Texture pass planning. Keep queue maintenance and ordered selection separate
//! from command recording; publication and synchronous bakes retain their order.
use super::*;
mod membership;

pub(super) struct TexturePassPlan {
    pub(super) due: Vec<(u32, u64)>,
    pub(super) census: [u64; 5],
    pub(super) on_time: usize,
}

pub(super) fn prepare(
    host: &crate::descriptor::host::HostHeap,
    frame: u64,
    room: bool,
    baking: bool,
) -> TexturePassPlan {
    let _phase = crate::slow_profile::scope("texture_heap", "pass_plan", frame, "frame");
    // Room again: the slots held back while the card was full are due
    // now (`full_card_pass`).
    if room {
        let _phase = crate::slow_profile::scope("texture_heap", "wake_room", frame, "frame");
        host.texture_slots_room(frame);
    }
    // Slots whose texture's memory the runtime mapped, unmapped or
    // wrote since the last pass are due again.
    {
        let _phase =
            crate::slow_profile::scope("texture_heap", "remap_notifications", frame, "frame");
        host.texture_slots_remapped(frame);
    }

    if baking {
        host.texture_slots_bake_written(frame);
    }
    host.texture_slots_short(frame);
    // The slots of textures whose first level with memory (levels on
    // demand), or whose host copy for one with more levels, changed since
    // the last pass are made again from it; those whose new view's upload
    // has run are made from that.
    {
        let _phase =
            crate::slow_profile::scope("texture_heap", "publish_ready_views", frame, "frame");
        host.texture_views_remade();
        host.texture_slots_flip();
    }
    // And with room, the textures whose upload left a held level
    // without the card's memory are uploaded again.
    if room {
        host.texture_slots_waiting(frame);
    }

    static PAIR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
    // Keep the paired queue scan opt-in until scene measurements establish
    // a repeatable improvement under host memory pressure. Both paths
    // preserve the same queue state and service order.
    let paired = baking
        && *PAIR
            .get_or_init(|| std::env::var_os("SCARLETT_BAKE_QUEUE_PAIR").is_some_and(|v| v != "0"));
    let (mut due, census, lookahead) = if paired {
        let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
        let (now, ahead, census) =
            host.texture_slots_due_pair(frame, frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
        (now, census, Some(ahead))
    } else {
        let _phase = crate::slow_profile::scope("texture_heap", "queue_snapshot", frame, "frame");
        let (now, census) = host.texture_slots_due(frame, if baking { 1 << 16 } else { 4096 });
        (now, census, None)
    };
    // (Those that are due later after all that are due.)
    let on_time = due.len();
    if baking {
        let _phase = crate::slow_profile::scope(
            "texture_heap",
            "bake_lookahead_plan",
            due.len() as u64,
            "slots",
        );
        let ahead = lookahead.unwrap_or_else(|| {
            let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
            host.texture_slots_due(frame + BAKE_AHEAD[usize::from(again)], 1 << 16)
                .0
        });
        membership::append_lookahead(&mut due, ahead);
    }
    TexturePassPlan {
        due,
        census,
        on_time,
    }
}

/// A local staging deferral is not a successful upload. Only speculative work
/// can proceed to another slot, and only for a bounded number per pass.
pub(super) fn skip_deferred(
    enabled: bool,
    required: bool,
    baking: bool,
    synchronous: bool,
    deferred: bool,
    refused: bool,
    skipped: u64,
) -> bool {
    enabled && !required && !baking && !synchronous && deferred && !refused && skipped < 8
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deferred_skip_is_bounded_and_never_skips_required_work() {
        assert!(skip_deferred(true, false, false, false, true, false, 7));
        assert!(!skip_deferred(true, false, false, false, true, false, 8));
        assert!(!skip_deferred(false, false, false, false, true, false, 0));
        assert!(!skip_deferred(true, true, false, false, true, false, 0));
        assert!(!skip_deferred(true, false, true, false, true, false, 0));
        assert!(!skip_deferred(true, false, false, true, true, false, 0));
        assert!(!skip_deferred(true, false, false, false, false, false, 0));
        assert!(!skip_deferred(true, false, false, false, true, true, 0));
    }
}
