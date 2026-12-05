//! Select and compact exact declared ranges; reserve compare output space.
use super::*;
use std::sync::Arc;

pub(super) fn select<'a>(
    declared: &[Declared],
    picked: &'a crate::picked::Ranges,
) -> (Vec<Declared>, Vec<&'a crate::picked::Range>) {
    // The ranges this submission's shaders may write, per copy.
    let declared: Vec<Declared> = declared
        .iter()
        .filter(|(shadow, _)| shadow.carded())
        .cloned()
        .collect();
    let declared = if crate::picked::lands() {
        crate::picked::with(declared, &picked.written)
    } else {
        declared
    };
    let ids = if !picked.looked.is_empty() && declared.len() > 16 {
        Some(
            declared
                .iter()
                .map(|(s, _)| (Arc::as_ptr(s) as usize, ()))
                .collect::<ByCopy<()>>(),
        )
    } else {
        None
    };
    let looked = picked
        .looked
        .iter()
        .filter(|l| match &ids {
            Some(ids) => !ids.contains_key(&(Arc::as_ptr(&l.0) as usize)),
            None => !declared.iter().any(|(s, _)| Arc::ptr_eq(s, &l.0)),
        })
        .collect();
    (declared, looked)
}

pub(super) fn append(
    out: &mut Vec<CardRange>,
    declared: Vec<Declared>,
    looked: Vec<&crate::picked::Range>,
    taken: &mut u32,
    capacity: u64,
) {
    // Each byte once, as the copy-back joins the declared ranges. The
    // results go behind those of plans still in the air.
    let mut at = *taken;
    for (shadow, mut spans) in declared {
        crate::intervals::coalesce(&mut spans);
        let twin = shadow.card_has_before();
        for (from, to) in spans {
            let Some(span) = shadow.card_span(from, to) else {
                continue;
            };
            let reserved = if twin {
                reserve(at, span.pieces, capacity)
            } else {
                None
            };
            let compared = reserved.is_some();
            out.push(CardRange {
                shadow: shadow.clone(),
                declared: (from, to),
                span,
                at,
                compared,
                picked: false,
            });
            if let Some(next) = reserved {
                at = next;
            }
        }
    }
    for (shadow, from, len) in looked {
        let twin = shadow.card_has_before();
        let Some(to) = from.checked_add(*len) else {
            continue;
        };
        if let Some(span) = shadow.card_span(*from, to)
            && twin
            && let Some(next) = reserve(at, span.pieces, capacity)
        {
            out.push(CardRange {
                shadow: shadow.clone(),
                declared: (*from, to),
                span,
                at,
                compared: true,
                picked: true,
            });
            at = next;
        }
    }
    *taken = at;
}

/// Reserve dwords without overflowing the 32-bit byte-address shader ABI.
/// On failure the declared range remains a full readback, not a skipped one.
fn reserve(at: u32, pieces: u32, capacity: u64) -> Option<u32> {
    let next = at.checked_add(pieces)?;
    (u64::from(next) * 4 <= capacity && next <= u32::MAX / 4 + 1).then_some(next)
}

#[cfg(test)]
#[test]
fn compare_space_is_exact_and_overflow_falls_back() {
    assert_eq!(reserve(0, 7, 28), Some(7));
    assert_eq!(reserve(0, 7, 27), None);
    assert_eq!(reserve(7, 1, 28), None);
    assert_eq!(reserve(u32::MAX, 1, u64::MAX), None);
    assert_eq!(reserve(u32::MAX / 4, 1, u64::MAX), Some(u32::MAX / 4 + 1));
    assert_eq!(reserve(u32::MAX / 4, 2, u64::MAX), None);
}
