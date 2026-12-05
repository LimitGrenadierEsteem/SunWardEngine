//! view queries.
use super::*;

/// The 64 KiB pages of `[start, end)` that the title shows at other
/// addresses too, in address order, each with those; not the ones it shows
/// in very many views (`crate::watch::MANY_VIEWS`).
pub(crate) fn shown_elsewhere(start: usize, end: usize) -> Vec<(usize, Vec<usize>)> {
    let v = views();
    let mut out = Vec::new();
    if start >= end || v.pages_twice == 0 {
        return out;
    }
    let first = v
        .views
        .range(..=start)
        .next_back()
        .filter(|(base, view)| *base + view.0 > start)
        .map(|(base, _)| *base);
    for (&base, &(bytes, section, offset)) in v.views.range(first.unwrap_or(start)..end) {
        let from = start.max(base) & !(K64 - 1);
        for page in (from..end.min(base + bytes)).step_by(K64) {
            let Some(shown) = v.pages.get(&(section, offset + (page - base) as u64)) else {
                continue;
            };
            if (2..=crate::watch::MANY_VIEWS).contains(&shown.len()) {
                out.push((
                    page,
                    shown.iter().copied().filter(|&at| at != page).collect(),
                ));
            }
        }
    }
    out
}

/// The address of the 64 KiB page shown at `page` in every title view that
/// shows it, `page`'s own address included; empty if `page` is not a view.
pub(crate) fn pages_of(page: usize) -> Vec<usize> {
    let v = views();
    let Some((&base, &(bytes, section, offset))) = v.views.range(..=page).next_back() else {
        return Vec::new();
    };
    let within = page.wrapping_sub(base);
    if within >= bytes || !within.is_multiple_of(K64) {
        return Vec::new();
    }
    v.pages
        .get(&(section, offset + within as u64))
        .cloned()
        .unwrap_or_default()
}

/// Enumerate only existing aligned pages of a physical section.
fn section_pages(
    pages: &BTreeMap<(usize, u64), Vec<usize>>,
    section: usize,
    offset: u64,
    end: u64,
    many: usize,
) -> Vec<usize> {
    let first = offset - offset % K64 as u64;
    let mut out = Vec::new();
    if first >= end {
        return out;
    }
    for (&(_, at), shown) in pages.range((section, first)..(section, end)) {
        if at % K64 as u64 == 0 && shown.len() <= many {
            out.extend(shown.iter().copied());
        }
    }
    out
}

#[cfg(test)]
mod section_tests {
    use super::*;
    fn legacy(
        pages: &BTreeMap<(usize, u64), Vec<usize>>,
        section: usize,
        offset: u64,
        end: u64,
        many: usize,
    ) -> Vec<usize> {
        let mut out = Vec::new();
        let mut at = offset - offset % K64 as u64;
        while at < end {
            if let Some(shown) = pages.get(&(section, at)) {
                if shown.len() <= many {
                    out.extend(shown.iter().copied());
                }
            }
            match at.checked_add(K64 as u64) {
                Some(next) => at = next,
                None => break,
            }
        }
        out
    }
    #[test]
    fn sparse_page_range_matches_legacy() {
        let mut pages = BTreeMap::new();
        let k = K64 as u64;
        for section in [1, 2, usize::MAX] {
            for i in 0..256u64 {
                if i % 7 == 0 {
                    pages.insert((section, i * k), vec![i as usize, section]);
                }
                if i % 13 == 0 {
                    pages.insert((section, i * k + 1), vec![42]);
                }
                if i % 19 == 0 {
                    pages.insert((section, i * k), vec![1, 2, 3, 4, 5]);
                }
            }
        }
        pages.insert((usize::MAX, u64::MAX - u64::MAX % k), vec![99]);
        for section in [0, 1, 2, usize::MAX] {
            for i in 0..256u64 {
                let from = i * k + 17;
                let end = from.saturating_add((i % 31 + 1) * k);
                assert_eq!(
                    section_pages(&pages, section, from, end, 3),
                    legacy(&pages, section, from, end, 3)
                );
            }
        }
        assert_eq!(
            section_pages(&pages, usize::MAX, u64::MAX - k, u64::MAX, 3),
            legacy(&pages, usize::MAX, u64::MAX - k, u64::MAX, 3)
        );
    }

    #[test]
    #[ignore]
    fn benchmark_sparse_physical_pages() {
        use std::{hint::black_box, time::Instant};
        let k = K64 as u64;
        for stride in [1, 16, 128u64] {
            let pages: BTreeMap<_, _> = (0..16384u64)
                .step_by(stride as usize)
                .map(|i| ((1, i * k), vec![i as usize]))
                .collect();
            let end = 16384 * k;
            assert_eq!(
                section_pages(&pages, 1, 0, end, 8),
                legacy(&pages, 1, 0, end, 8)
            );
            let mut times = [[0.; 9]; 2];
            for round in 0..9 {
                for j in 0..2 {
                    let mode = (round + j) % 2;
                    let start = Instant::now();
                    for _ in 0..128 {
                        let map = black_box(&pages);
                        let out = if mode == 0 {
                            legacy(map, 1, 0, end, 8)
                        } else {
                            section_pages(map, 1, 0, end, 8)
                        };
                        black_box(out);
                    }
                    times[mode][round] = start.elapsed().as_secs_f64() * 1e6 / 128.;
                }
            }
            for t in &mut times {
                t.sort_by(f64::total_cmp);
            }
            println!(
                "stride={stride} old_us={:.3} new_us={:.3} ratio={:.3}",
                times[0][4],
                times[1][4],
                times[0][4] / times[1][4]
            );
        }
    }
}

/// The title views that show any of the physical bytes `[offset, offset +
/// len)` of `section`, as `(address, bytes)` ranges in address order; not
/// those of a page shown in very many views (`MANY_VIEWS`).
pub(crate) fn views_of_section(section: usize, offset: u64, len: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let v = views();
    let end = offset.saturating_add(len as u64);
    let mut pages = section_pages(&v.pages, section, offset, end, crate::watch::MANY_VIEWS);
    drop(v); // sort and coalesce the owned snapshot outside the read lock
    pages.sort_unstable();
    pages.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
    for page in pages {
        match runs.last_mut() {
            Some((first, bytes)) if *first + *bytes == page => *bytes += K64,
            _ => runs.push((page, K64)),
        }
    }
    runs
}

/// How many bytes of `[at, at + len)` views of physical pages show; `None`
/// if no view touches it (nothing is mapped there, or memory of another
/// kind). The runtime's own record of what it mapped: no question to the
/// host.
pub(crate) fn shown_bytes(at: usize, len: usize) -> Option<u64> {
    shown_bytes_in(&views(), at, len)
}

/// Contention is distinct from an unknown mapping.
pub(crate) fn try_shown_bytes(at: usize, len: usize) -> Result<Option<u64>, ()> {
    let v = VIEWS.try_read().map_err(|_| ())?;
    Ok(shown_bytes_in(&v, at, len))
}

/// Shared clipping and traversal policy for mapped-byte and mapped-run queries.
fn overlapping_views(
    views: &BTreeMap<usize, (usize, usize, u64)>,
    at: usize,
    len: usize,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    let end = at.saturating_add(len);
    let first = views.range(..=at).next_back();
    let rest = views.range(at.saturating_add(1)..end.max(at.saturating_add(1)));
    first
        .into_iter()
        .chain(rest)
        .filter_map(move |(&base, view)| {
            let (from, to) = (base.max(at), base.saturating_add(view.0).min(end));
            (from < to).then_some((from, to))
        })
}

pub(super) fn shown_bytes_in(v: &Views, at: usize, len: usize) -> Option<u64> {
    let mut there = 0u64;
    let mut any = false;
    for (from, to) in overlapping_views(&v.views, at, len) {
        there += (to - from) as u64;
        any = true;
    }
    any.then_some(there)
}

/// What of `[at, at + len)` views of physical pages show, in order, pieces
/// that touch as one: (address, bytes). Empty: nothing, or memory of another
/// kind.
pub(crate) fn shown_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    let v = views();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (from, to) in overlapping_views(&v.views, at, len) {
        match runs.last_mut() {
            Some((run, bytes)) if *run + *bytes == from => *bytes += to - from,
            _ => runs.push((from, to - from)),
        }
    }
    runs
}

/// How the views cover `[at, at + len)`.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Cover {
    /// No view holds its first byte.
    None,
    /// Views hold a part of it only.
    Holes,
    /// Views hold all of it, from more than one place.
    Scattered,
    /// All of it is one run of one section: the section and the offset of
    /// `at` in it.
    Run(usize, u64),
}

pub(super) fn cover_in(
    views: &BTreeMap<usize, (usize, usize, u64)>,
    at: usize,
    len: usize,
) -> Cover {
    let end = at + len.max(1);
    let Some((&base, &(bytes, section, offset))) = views
        .range(..=at)
        .next_back()
        .filter(|(base, view)| *base + view.0 > at)
    else {
        return Cover::None;
    };
    let first = (section, offset + (at - base) as u64);
    let (mut reached, mut one) = (base + bytes, true);
    if reached < end {
        for (&base, &(bytes, s, o)) in views.range(reached..end) {
            if base != reached {
                return Cover::Holes;
            }
            one &= s == first.0 && o == first.1 + (reached - at) as u64;
            reached += bytes;
            if reached >= end {
                break;
            }
        }
        if reached < end {
            return Cover::Holes;
        }
    }
    if one {
        Cover::Run(first.0, first.1)
    } else {
        Cover::Scattered
    }
}

/// [`Cover`] of `[at, at + len)` by the title's views as they are now.
pub(crate) fn cover(at: usize, len: usize) -> Cover {
    cover_in(&views().views, at, len)
}

/// Another address of the title memory `[at, at + len)`, if it is a view of
/// the title's pages, all of it one run of a section: in a view of ours of
/// the whole section, which is never guarded (`crate::watch`) nor changed.
///
/// The section's pages are reserved and the runtime commits each before it
/// shows it, which holds for every view of the section. The caller holds
/// `crate::watch::title_memory_reading`: until it lets go the title sees
/// the same pages at `at`.
pub(crate) fn beside(at: usize, len: usize) -> Option<usize> {
    let known = {
        let v = views();
        let Cover::Run(section, offset) = cover_in(&v.views, at, len) else {
            return None;
        };
        v.whole
            .iter()
            .find(|w| w.0 == section)
            .map(|w| (w.1, offset))
    };
    if let Some((base, offset)) = known {
        return (base != 0).then(|| base + offset as usize);
    }
    let mut v = views_mut();
    let Cover::Run(section, offset) = cover_in(&v.views, at, len) else {
        return None;
    };
    let base = match v.whole.iter().find(|w| w.0 == section) {
        Some(w) => w.1,
        None => {
            let &(_, bytes, _) = v.sections.iter().find(|s| s.0 == section)?;
            // SAFETY: the whole of a section the runtime made; a view the
            // title sees is of it, so its handle is open.
            let base = unsafe {
                mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, 0, 0, bytes as usize)
            }
            .Value as usize;
            if base == 0 {
                tracing::warn!(error = %std::io::Error::last_os_error(), "no view of the title's pages beside its own");
            }
            v.whole.push((section, base));
            base
        }
    };
    (base != 0).then(|| base + offset as usize)
}
