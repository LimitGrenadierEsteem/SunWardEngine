//! Stable PC guest memory-budget policy, independent of the DXGI VRAM budget.
const MIB: usize = 1 << 20;
const GIB: usize = 1 << 30;

/// Reserve host RAM and commit capacity. Keep the existing guest memory
/// classes, but never advertise more GPU-class CPU memory than the legacy
/// ABI allows. Any extra host capacity belongs to standard memory.
pub(super) fn choose(legacy: (usize, usize), ram: usize, commit: usize) -> Option<(usize, usize)> {
    let capacity = ram.min(commit);
    let reserve = (capacity / 8).max(2 * GIB);
    let total = capacity.saturating_sub(reserve) / (2 * MIB) * (2 * MIB);
    if total == 0 {
        return None;
    }
    let standard_min = legacy.1.min(total);
    let gpu = legacy.0.min(total - standard_min) / (2 * MIB) * (2 * MIB);
    Some((gpu, total - gpu))
}

/// Single CPU-addressable PC budget; never add dedicated VRAM.
pub(super) fn pc_capacity(ram: usize, commit_limit: usize) -> Option<usize> {
    let cap = ram.min(commit_limit);
    let reserve = (cap / 8).max(2 * GIB);
    let usable = cap.saturating_sub(reserve) / (2 * MIB) * (2 * MIB);
    (usable != 0).then_some(usable)
}

/// Conservative pressure: process-private commit and separately owned
/// section commitments. Heap bytes are not counted twice. Not full attribution.
pub(super) fn pc_pressure(private_commit: usize, owned_heap: usize, sections: usize) -> usize {
    private_commit.max(owned_heap).saturating_add(sections)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pc_capacity_and_pressure_separate_gpu_memory() {
        assert_eq!(pc_capacity(16 * GIB, 24 * GIB), Some(14 * GIB));
        assert_eq!(pc_capacity(32 * GIB, 8 * GIB), Some(6 * GIB));
        assert_eq!(pc_capacity(2 * GIB, 2 * GIB), None);
        assert_eq!(pc_pressure(5 * GIB, 2 * GIB, 3 * GIB), 8 * GIB);
        assert_eq!(pc_pressure(1, 2, 3), 5);
        assert_eq!(pc_pressure(usize::MAX, 1, 1), usize::MAX);
    }

    #[test]
    fn ram_is_not_added_to_vram() {
        assert_eq!(choose((0, 7776 * MIB), 16 * GIB, 24 * GIB), Some((0, 14 * GIB)));
        assert_eq!(choose((10 * GIB, 7 * GIB / 2), 32 * GIB, 48 * GIB),
            Some((10 * GIB, 18 * GIB)));
    }
    #[test]
    fn commit_limit_and_low_capacity_are_respected() {
        assert_eq!(choose((0, 8 * GIB), 32 * GIB, 8 * GIB), Some((0, 6 * GIB)));
        assert_eq!(choose((10 * GIB, 7 * GIB / 2), 8 * GIB, 8 * GIB),
            Some((5 * GIB / 2, 7 * GIB / 2)));
        assert_eq!(choose((0, 8 * GIB), 2 * GIB, 2 * GIB), None);
        assert_eq!(choose((0, 8 * GIB), 0, 0), None);
    }
}
