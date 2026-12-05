//! Immutable descriptor table planning.
use scarlett_shader::resource::RootIndexedView;
use scarlett_shader::{ResourceType, RootType, UsedResource};

/// Shader interface metadata shared by every pipeline variant and draw.
pub(crate) struct TablePlan {
    pub(super) groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    pub(super) direct: Vec<(usize, usize)>,
}

pub(super) struct TableGroup {
    pub(super) slot: u8,
    pub(super) has_cbv: bool,
    pub(super) has_uav: bool,
    pub(super) single_cbv: bool,
    pub(super) max_dword: u32,
    pub(super) entries: Vec<UsedResource>,
    pub(super) indexed: Vec<RootIndexedView>,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
    // Immutable declaration validation, computed once per shader interface.
    declared: [Option<u32>; 2],
}

impl TablePlan {
    pub(crate) fn new(used: &[UsedResource], indexed: &[RootIndexedView]) -> Self {
        // Root slots are u8: direct indexing avoids sort, dedup and
        // repeated binary searches. Indexed-only tables also need a group:
        // a virtual heap cannot expose a guest offset as a physical table.
        // Keep the groups in ascending slot order.
        let mut present = [false; 256];
        for u in used.iter().filter(|u| u.root == RootType::Table) {
            present[usize::from(u.slot)] = true;
        }
        for v in indexed {
            present[usize::from(v.table_slot)] = true;
        }
        let mut lookup = [usize::MAX; 256];
        let mut groups = Vec::new();
        for (slot, &used) in present.iter().enumerate() {
            if !used {
                continue;
            }
            lookup[slot] = groups.len();
            groups.push(TableGroup {
                slot: slot as u8,
                has_cbv: false,
                has_uav: false,
                single_cbv: false,
                max_dword: 0,
                entries: Vec::new(),
                indexed: Vec::new(),
                by_descriptor: Vec::new(),
                declared: [None; 2],
            });
        }
        for &v in indexed {
            let i = lookup[usize::from(v.table_slot)];
            if i != usize::MAX {
                groups[i].indexed.push(v);
            }
        }
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = lookup[usize::from(u.slot)];
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_uav |= u.kind == ResourceType::Uav;
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            group
                .by_descriptor
                .push((u.table_offset_dwords / 8, group.entries.len()));
            group.entries.push(u);
        }
        for group in &mut groups {
            group.single_cbv = group.has_cbv
                && !group.has_uav
                && group.indexed.is_empty()
                && group
                    .entries
                    .iter()
                    .all(|u| u.kind == ResourceType::Cbv && u.table_offset_dwords == 0);
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
            group.declared = [
                group.scan_declared_count(false),
                group.scan_declared_count(true),
            ];
        }
        Self { groups, direct }
    }
}

impl TableGroup {
    pub(super) fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    /// Sorted first declarations, with the same duplicate resolution as entry().
    pub(super) fn ordered_entries(&self) -> impl Iterator<Item = (u32, &UsedResource)> {
        self.by_descriptor
            .iter()
            .map(|&(k, i)| (k, &self.entries[i]))
    }

    pub(super) fn samplers(&self) -> bool {
        !self.entries.is_empty()
            && self.indexed.is_empty()
            && self.entries.iter().all(|u| u.kind == ResourceType::Sampler)
    }

    /// The statically declared part of this table lies in one guest heap.
    /// A descriptor must start at its guest descriptor boundary, not in
    /// the middle of a different record.
    pub(super) fn declared_span(
        &self,
        heap: &crate::descriptor::Heap,
        guest_count: u32,
        table: u64,
    ) -> Option<std::ops::Range<u32>> {
        let step = if heap.samplers() { 16 } else { 32 };
        let n = self.declared_count(heap.samplers())?;
        checked_table_span(table, heap.start, guest_count, n, step)
    }

    /// Check every declaration: a mixed sampler/view table must not be
    /// accepted as a view table merely because not all entries are samplers.
    fn declared_count(&self, samplers: bool) -> Option<u32> {
        self.declared[usize::from(samplers)]
    }

    fn scan_declared_count(&self, samplers: bool) -> Option<u32> {
        let dwords = if samplers { 4 } else { 8 };
        if self.samplers() != samplers
            || self.entries.iter().any(|u| {
                (u.kind == ResourceType::Sampler) != samplers || u.table_offset_dwords % dwords != 0
            })
        {
            return None;
        }
        (self.max_dword / dwords).checked_add(1)
    }
}

/// Validates the whole guest range before a record is read. Guest indices
/// above the physical heap limit remain valid here; relocation supplies
/// their physical destination separately.
pub(super) fn checked_table_span(
    table: u64,
    heap_start: u64,
    guest_count: u32,
    count: u32,
    step: u32,
) -> Option<std::ops::Range<u32>> {
    if count == 0 || !matches!(step, 16 | 32) {
        return None;
    }
    let offset = table.checked_sub(heap_start)?;
    if offset % u64::from(step) != 0 {
        return None;
    }
    let first = u32::try_from(offset / u64::from(step)).ok()?;
    let end = first.checked_add(count)?;
    if end > guest_count {
        return None;
    }
    // Also cover the last record's bytes, not just its start address.
    table.checked_add(u64::from(count).checked_mul(u64::from(step))?)?;
    Some(first..end)
}

/// Resolve current indexed reads into reusable caller-owned storage.
/// An invalid shift never leaves a partially accepted table.
pub(super) fn selected_slots(
    selected: &mut Vec<u32>,
    indexed: &[RootIndexedView],
    mut value: impl FnMut(&RootIndexedView) -> u32,
) -> bool {
    selected.clear();
    for index in indexed {
        let Some(slot) =
            indexed_descriptor(index.byte_offset, value(index), u32::from(index.shift))
        else {
            selected.clear();
            return false;
        };
        selected.push(slot);
    }
    selected.sort_unstable();
    selected.dedup();
    true
}

/// Matches the shader's 32-bit offset arithmetic, while rejecting an
/// invalid shift before the CPU evaluates it.
pub(super) fn indexed_descriptor(byte_offset: u32, constant: u32, shift: u32) -> Option<u32> {
    Some(byte_offset.wrapping_add(constant.checked_shl(shift)?) / 32)
}

/// Convert a relocated byte offset plus a descriptor offset into a
/// physical index without wrapping or rounding a misaligned address.
pub(super) fn physical_table_index(start: u32, dword_offset: u32) -> Option<u32> {
    let bytes = start.checked_add(dword_offset.checked_mul(4)?)?;
    (bytes % 32 == 0).then_some(bytes / 32)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn used(slot: u8, offset: u32, kind: ResourceType) -> UsedResource {
        UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: offset,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot,
        }
    }
    #[test]
    fn table_plan_preserves_direct_order_and_first_descriptor() {
        let p = TablePlan::new(
            &[
                used(255, 8, ResourceType::Srv),
                used(0, 0, ResourceType::Cbv),
                used(255, 8, ResourceType::Uav),
                used(0, 16, ResourceType::Srv),
            ],
            &[],
        );
        assert_eq!(
            p.groups.iter().map(|g| g.slot).collect::<Vec<_>>(),
            [0, 255]
        );
        assert_eq!(p.direct, [(1, 0), (0, 0), (1, 1), (0, 1)]);
        assert!(p.groups[0].has_cbv && p.groups[1].has_uav);
        assert_eq!(p.groups[0].max_dword, 16);
        assert_eq!(p.groups[1].entry(1).unwrap().kind, ResourceType::Srv);
        assert!(p.groups[1].entry(2).is_none());
        for group in &p.groups {
            let walked: Vec<_> = group.ordered_entries().map(|(k, u)| (k, u.kind)).collect();
            let searched: Vec<_> = (0..=group.max_dword / 8)
                .filter_map(|k| group.entry(k).map(|u| (k, u.kind)))
                .collect();
            assert_eq!(walked, searched);
        }
        assert!(TablePlan::new(&[], &[]).groups.is_empty());
    }

    #[test]
    fn descriptor_tables_reject_mixed_heap_kinds_and_misaligned_entries() {
        let p = TablePlan::new(
            &[
                used(0, 0, ResourceType::Srv),
                used(0, 8, ResourceType::Uav),
                used(0, 16, ResourceType::Cbv),
                used(1, 0, ResourceType::Sampler),
                used(1, 4, ResourceType::Sampler),
                used(2, 0, ResourceType::Srv),
                used(2, 8, ResourceType::Sampler),
                used(3, 2, ResourceType::Sampler),
                used(4, 4, ResourceType::Srv),
            ],
            &[],
        );
        assert_eq!(p.groups[0].declared_count(false), Some(3));
        assert_eq!(p.groups[0].declared_count(true), None);
        assert_eq!(p.groups[1].declared_count(true), Some(2));
        assert_eq!(p.groups[1].declared_count(false), None);
        assert_eq!(p.groups[2].declared_count(false), None);
        assert_eq!(p.groups[2].declared_count(true), None);
        assert_eq!(p.groups[3].declared_count(true), None);
        assert_eq!(p.groups[4].declared_count(false), None);

        let indexed = RootIndexedView {
            table_slot: 0,
            constant_slot: 1,
            constant_dword: 0,
            byte_offset: 0,
            shift: 5,
        };
        let only = TablePlan::new(&[], &[indexed]);
        assert_eq!(only.groups[0].declared_count(false), Some(1));
        assert_eq!(only.groups[0].declared_count(true), None);
        let mixed = TablePlan::new(&[used(0, 0, ResourceType::Sampler)], &[indexed]);
        assert_eq!(mixed.groups[0].declared_count(false), None);
        assert_eq!(mixed.groups[0].declared_count(true), None);
    }

    #[test]
    fn full_guest_namespace_is_valid_independent_of_physical_capacity() {
        const GUEST: u32 = 1_245_184;
        let base = 0x1000_0000;
        for first in [0, 737_854, 737_855, 999_999, 1_000_000, GUEST - 1] {
            assert_eq!(
                checked_table_span(base + u64::from(first) * 32, base, GUEST, 1, 32),
                Some(first..first + 1)
            );
        }
        assert_eq!(
            checked_table_span(base + u64::from(GUEST - 2) * 32, base, GUEST, 2, 32),
            Some(GUEST - 2..GUEST)
        );
        assert_eq!(
            checked_table_span(base + u64::from(GUEST - 2) * 32, base, GUEST, 3, 32),
            None
        );
        assert_eq!(
            checked_table_span(base + u64::from(GUEST) * 32, base, GUEST, 1, 32),
            None
        );
    }

    #[test]
    fn invalid_guest_ranges_are_rejected_before_memory_reads() {
        assert_eq!(checked_table_span(0x1000, 0x1000, 8, 0, 32), None);
        assert_eq!(checked_table_span(0x0fff, 0x1000, 8, 1, 32), None);
        assert_eq!(checked_table_span(0x1010, 0x1000, 8, 1, 32), None);
        assert_eq!(
            checked_table_span(u64::MAX - 15, u64::MAX - 15, 8, 1, 32),
            None
        );
        assert_eq!(
            checked_table_span(u64::from(u32::MAX) * 32, 0, u32::MAX, 1, 32),
            None
        );
        assert_eq!(
            checked_table_span((u64::from(u32::MAX) + 1) * 32, 0, u32::MAX, 1, 32),
            None
        );
        assert_eq!(checked_table_span(0x1010, 0x1000, 8, 1, 16), Some(1..2));
        assert_eq!(checked_table_span(0x1000, 0x1000, 8, 1, 0), None);
    }

    #[test]
    fn descriptor_offset_math_preserves_shader_wrap_without_native_overflow() {
        assert_eq!(indexed_descriptor(32, 3, 5), Some(4));
        assert_eq!(indexed_descriptor(32, u32::MAX, 5), Some(0));
        assert_eq!(indexed_descriptor(0, 1, 32), None);
        assert_eq!(physical_table_index(737_855 * 32, 8), Some(737_856));
        assert_eq!(physical_table_index(u32::MAX - 3, 1), None);
        assert_eq!(physical_table_index(0, u32::MAX), None);
        assert_eq!(physical_table_index(1, 0), None);
        assert_eq!(physical_table_index(0, 1), None);
    }

    #[test]
    fn indexed_only_tables_are_not_lost_before_relocation() {
        let indexed = RootIndexedView {
            table_slot: 7,
            constant_slot: 2,
            constant_dword: 3,
            byte_offset: 64,
            shift: 5,
        };
        let only = TablePlan::new(&[], &[indexed]);
        assert_eq!(only.groups.len(), 1);
        assert!(only.direct.is_empty());
        let group = &only.groups[0];
        assert_eq!(group.slot, 7);
        assert!(group.entries.is_empty());
        assert!(!group.samplers());
        assert_eq!(group.indexed.len(), 1);
        let address = &group.indexed[0];
        assert_eq!(
            (
                address.constant_slot,
                address.constant_dword,
                address.byte_offset,
                address.shift
            ),
            (2, 3, 64, 5)
        );
        assert_eq!(
            indexed_descriptor(address.byte_offset, 4, u32::from(address.shift)),
            Some(6)
        );

        // Adding an indexed-only group must not change which group a
        // direct declaration refers to after ascending slot ordering.
        let mixed = TablePlan::new(&[used(255, 8, ResourceType::Srv)], &[indexed]);
        assert_eq!(
            mixed.groups.iter().map(|g| g.slot).collect::<Vec<_>>(),
            [7, 255]
        );
        assert_eq!(mixed.direct, [(1, 0)]);
        assert_eq!(mixed.groups[1].entry(1).unwrap().kind, ResourceType::Srv);
    }
    #[test]
    fn cached_declarations_match_scanning_for_mixed_interfaces() {
        let mut seed = 17u64;
        for n in [0, 1, 2, 7, 32, 128, 4096] {
            let mut resources = Vec::new();
            for i in 0..n {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let kind = [
                    ResourceType::Srv,
                    ResourceType::Uav,
                    ResourceType::Cbv,
                    ResourceType::Sampler,
                ][(seed >> 32) as usize % 4];
                resources.push(used((i % 8) as u8, (seed >> 40) as u32 % 512, kind));
            }
            let p = TablePlan::new(&resources, &[]);
            for g in &p.groups {
                for samplers in [false, true] {
                    assert_eq!(g.declared_count(samplers), g.scan_declared_count(samplers));
                }
            }
        }
        let p = TablePlan::new(
            &[used(0, 0, ResourceType::Srv), used(0, 8, ResourceType::Srv)],
            &[],
        );
        assert_eq!(p.groups[0].declared_count(false), Some(2));
    }

    #[test]
    fn selected_slots_reuses_storage_and_rejects_bad_shifts() {
        let entry = |offset, shift| RootIndexedView {
            table_slot: 0,
            constant_slot: 0,
            constant_dword: 0,
            byte_offset: offset,
            shift,
        };
        let indices = [entry(64, 5), entry(0, 5), entry(64, 5), entry(32, 5)];
        let mut selected = Vec::with_capacity(16);
        let allocation = selected.as_ptr();
        for v in [0, 1, 19, u32::MAX] {
            let mut expected = indices
                .iter()
                .map(|i| indexed_descriptor(i.byte_offset, v, u32::from(i.shift)).unwrap())
                .collect::<Vec<_>>();
            expected.sort_unstable();
            expected.dedup();
            assert!(selected_slots(&mut selected, &indices, |_| v));
            assert_eq!(selected, expected);
            assert_eq!(selected.as_ptr(), allocation);
        }
        assert!(!selected_slots(
            &mut selected,
            &[entry(0, 5), entry(0, 32)],
            |_| 0
        ));
        assert!(selected.is_empty());
        assert!(selected_slots(&mut selected, &[], |_| unreachable!()));
        assert_eq!(selected.as_ptr(), allocation);
    }
}
