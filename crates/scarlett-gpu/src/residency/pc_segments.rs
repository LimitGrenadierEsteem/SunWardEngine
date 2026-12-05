//! Select the CPU-visible memory budget by actual adapter topology.
//! WDDM LOCAL on UMA is the shared physical pool, not additional VRAM.
pub(super) fn cpu_visible_group(groups: [[u64; 4]; 2], unified: Option<bool>) -> [u64; 4] {
    groups[if unified == Some(true) { 0 } else { 1 }]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selects_only_the_real_cpu_visible_segment() {
        let local = [8192, 4096, 20, 10];
        let nonlocal = [16384, 2048, 40, 30];
        assert_eq!(cpu_visible_group([local, nonlocal], Some(false)), nonlocal);
        assert_eq!(cpu_visible_group([local, nonlocal], Some(true)), local);
        assert_eq!(cpu_visible_group([local, nonlocal], None), nonlocal);
    }
    #[test]
    fn zero_or_missing_budget_is_not_replaced_by_another_pool() {
        let missing = [0; 4];
        let local = [8192, 4096, 20, 10];
        assert_eq!(cpu_visible_group([local, missing], Some(false)), missing);
        assert_eq!(cpu_visible_group([missing, local], Some(true)), missing);
    }
}
