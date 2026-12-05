use super::staging_budget_per_frame;

#[test]
fn staging_budget_scales_with_vram_budget() {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    assert_eq!(staging_budget_per_frame(None), 192 * MIB);
    assert_eq!(staging_budget_per_frame(Some(4 * GIB)), 96 * MIB);
    assert_eq!(staging_budget_per_frame(Some(6 * GIB)), 96 * MIB);
    assert_eq!(staging_budget_per_frame(Some(8 * GIB)), 192 * MIB);
    assert_eq!(staging_budget_per_frame(Some(12 * GIB)), 192 * MIB);
    assert_eq!(staging_budget_per_frame(Some(13 * GIB)), 256 * MIB);
    assert_eq!(staging_budget_per_frame(Some(14 * GIB)), 256 * MIB);
    assert_eq!(staging_budget_per_frame(Some(16 * GIB)), 256 * MIB);
    assert_eq!(staging_budget_per_frame(Some(20 * GIB)), 384 * MIB);
    assert_eq!(staging_budget_per_frame(Some(24 * GIB)), 384 * MIB);
    assert_eq!(staging_budget_per_frame(Some(32 * GIB)), 384 * MIB);
}
