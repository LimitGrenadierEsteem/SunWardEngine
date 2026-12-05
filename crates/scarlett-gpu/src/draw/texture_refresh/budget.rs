//! Frame and pass limits for texture staging; no descriptor publication.
use super::*;

pub(super) struct PassLimits {
    pub(super) span: std::time::Duration,
    pub(super) bytes_at_most: u64,
    pub(super) growth_byte_budget: u64,
    pub(super) reuse_byte_budget: u64,
    pub(super) reuse_only: bool,
    pub(super) spent_before_pass: u64,
    pub(super) protect: bool,
    pub(super) optional: bool,
}
impl PassLimits {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        per_frame: u64,
        explicit: bool,
        on_time: usize,
        required: bool,
        baking: bool,
        synchronous: bool,
        spent: &AtomicU64,
    ) -> Self {
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("SCARLETT_TEXTURE_STAGE_MS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(250)
        }));
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `SCARLETT_TEXTURE_CATCHUP=0` keeps the plain budget.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP
            .get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let (per_frame, span) = if catchup && on_time >= 1024 {
            (per_frame * 3, span * 3)
        } else {
            (per_frame, span)
        };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes, _)) => (
                std::time::Duration::from_millis(ms),
                spent.load(Ordering::Relaxed).saturating_add(bytes),
            ),
            None => (span, per_frame),
        };
        // Apply the shared frame ceiling after early-pass and catch-up budgets.
        // A bake samples its inputs immediately and cannot retry that draw.
        let adaptive = crate::residency::adaptive_submit_enabled();
        let protect = protect_speculative_staging(required, explicit, adaptive);
        let (growth_byte_budget, reuse_byte_budget) = if !protect {
            (bytes_at_most, 0)
        } else {
            let base = crate::residency::prefetch_limit(
                bytes_at_most,
                crate::residency::pressured(),
                crate::residency::critical_commit(),
                crate::residency::limited_host_ram(),
                crate::texture::live_staging_bytes(),
            );
            let reuse = if !baking && !synchronous {
                crate::residency::staging_reuse_budget(base)
            } else {
                0
            };
            (crate::residency::adaptive_prefetch_ceiling(base), reuse)
        };
        // An explicit MB setting and catch-up multiplier are ceilings, not
        // permission to consume the host's last physical pages.
        // Required synchronous bakes retain their existing admission policy.
        let optional = !required && !baking && !synchronous;
        let (growth_byte_budget, reuse_byte_budget) = if optional {
            (
                crate::residency::texture_ram_guard_ceiling(growth_byte_budget),
                crate::residency::texture_ram_guard_ceiling(reuse_byte_budget),
            )
        } else {
            (growth_byte_budget, reuse_byte_budget)
        };
        let reuse_only = reuse_byte_budget != 0;
        // Reuse is a bounded credit per pass, separate from prior growth this frame.
        // The scoped allocator independently caps successful pooled allocations.
        let spent_before_pass = spent.load(Ordering::Relaxed);
        let bytes_at_most = if reuse_only {
            reuse_byte_budget
        } else {
            growth_byte_budget
        };

        Self {
            span,
            bytes_at_most,
            growth_byte_budget,
            reuse_byte_budget,
            reuse_only,
            spent_before_pass,
            protect,
            optional,
        }
    }
}

pub(super) fn frame_budget(memory_budget: Option<u64>) -> (u64, bool) {
    // `SCARLETT_TEXTURE_STAGE_MB` sets it: a backlog of tens of thousands of
    // textures (a scene's first minutes) then drains in fewer frames.
    static PER_FRAME_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let asked = *PER_FRAME_MB.get_or_init(|| {
        std::env::var("SCARLETT_TEXTURE_STAGE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    });
    let per_frame = match asked {
        Some(mb) => mb << 20,
        None => {
            let base = staging_budget_per_frame(memory_budget);
            if crate::residency::limited_host_ram() {
                base.min(128 << 20)
            } else {
                base
            }
        }
    };
    (per_frame, asked.is_some())
}
