//! physical identity.
use super::*;

/// Resolve an owned section's incarnation without needing a title view.
pub(crate) fn physical_section_now(section: usize, offset: u64, len: usize) -> Option<u64> {
    let v = VIEWS.try_read().ok()?;
    let generation = *v.section_generation.get(&section)?;
    let &(_, bytes, _) = v.sections.iter().find(|s| s.0 == section)?;
    (len != 0 && offset.checked_add(len as u64)? <= bytes).then_some(generation)
}

/// Nonblocking section-backed identity lookup for write observation.
/// Not a lease: caller must validate mapping epoch; never use to access memory.
pub(crate) fn physical_identity_now(at: usize, len: usize) -> Option<(u64, u64)> {
    let v = VIEWS.try_read().ok()?;
    let (_, generation, offset) =
        physical_run_in(&v.views, &v.view_generation, &v.section_generation, at, len)?;
    Some((generation, offset))
}

/// Small, exact alias group from one VIEWS snapshot. This is only a
/// plan: the caller must pin mappings and acquire every member's claim.
pub(crate) struct ProtectionGroup {
    pub(crate) incarnation: u64,
    pub(crate) offset: u64,
    blocks: [usize; 8],
    len: usize,
}
impl ProtectionGroup {
    pub(crate) fn blocks(&self) -> &[usize] {
        &self.blocks[..self.len]
    }
}
pub(crate) fn protection_group_now(at: usize) -> Option<ProtectionGroup> {
    if at % K64 != 0 {
        return None;
    }
    let v = VIEWS.try_read().ok()?;
    let (section, incarnation, offset) =
        physical_run_in(&v.views, &v.view_generation, &v.section_generation, at, K64)?;
    if offset % K64 as u64 != 0 {
        return None;
    }
    let shown = v.pages.get(&(section, offset))?;
    if !(2..=8).contains(&shown.len()) || !shown.contains(&at) {
        return None;
    }
    let mut group = ProtectionGroup {
        incarnation,
        offset,
        blocks: [0; 8],
        len: shown.len(),
    };
    for (i, &other) in shown.iter().enumerate() {
        if other % K64 != 0
            || physical_run_in(
                &v.views,
                &v.view_generation,
                &v.section_generation,
                other,
                K64,
            ) != Some((section, incarnation, offset))
        {
            return None;
        }
        group.blocks[i] = other / K64;
    }
    group.blocks[..group.len].sort_unstable();
    if group.blocks().windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    Some(group)
}

/// Existing continuous shared section view and its incarnation/offset.
/// Caller holds title_memory_reading. No new mapping or wait on VIEWS.
pub(crate) fn beside_existing(at: usize, len: usize) -> Option<(usize, u64, u64)> {
    if len == 0 || at.checked_add(len).is_none() {
        return None;
    }
    let v = VIEWS.try_read().ok()?;
    let (section, generation, offset) =
        physical_run_in(&v.views, &v.view_generation, &v.section_generation, at, len)?;
    let &(_, base) = v.whole.iter().find(|w| w.0 == section)?;
    if base == 0 {
        return None;
    }
    let address = base.checked_add(usize::try_from(offset).ok()?)?;
    address.checked_add(len)?;
    Some((address, generation, offset))
}

/// Our own address of the 64 KiB page the title sees at `page` ([`beside`]),
/// and every address the title sees it at (0: no more); `None` if the page is
/// in no view of a section, or in very many. While the caller holds
/// `crate::watch::title_memory_reading`.
pub(crate) fn beside_page(page: usize) -> Option<(usize, [usize; 8])> {
    for asked in [false, true] {
        {
            let v = views();
            let (&base, &(bytes, section, offset)) = v.views.range(..=page).next_back()?;
            let within = page.wrapping_sub(base);
            if within >= bytes || !within.is_multiple_of(K64) {
                return None;
            }
            let offset = offset + within as u64;
            if let Some(whole) = v.whole.iter().find(|w| w.0 == section) {
                let mut shown = [0; 8];
                let all = v.pages.get(&(section, offset))?;
                shown.get_mut(..all.len())?.copy_from_slice(all);
                return (whole.1 != 0).then(|| (whole.1 + offset as usize, shown));
            }
        }
        if asked || beside(page, K64).is_none() {
            return None;
        }
    }
    None
}

/// Whether `[at, at + len)` is private memory, all committed and
/// read-write: what [`From::Part`] takes. One question to Windows (it
/// walks the page tables to the end of the pages that share the first
/// one's state: a millisecond in the title's big blocks, so ask when a
/// copy is made, not when it is used).
pub(crate) fn private_whole(at: usize, len: usize) -> bool {
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { mem::VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == mem::MEM_COMMIT
        && info.Type == mem::MEM_PRIVATE
        && info.Protect == mem::PAGE_READWRITE
        && (info.BaseAddress as usize).saturating_add(info.RegionSize) >= at.saturating_add(len)
}
