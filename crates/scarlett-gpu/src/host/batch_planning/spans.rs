//! Streaming refresh-range planning without intermediate step arrays.
use super::super::{ByCopy, Touch};

/// Per copy what is refreshed in front of a submission's steps, as
/// the written-only plan but of all copies, up to the copy's first write by
/// shaders in each part of the submission (`Touch::Part`: another begins).
/// What a part refreshes of a copy it has given to its shaders stays where it
/// stands: around what they write. What a later part refreshes is the
/// title's bytes of before either.

pub(in crate::host) struct FrontPlan {
    at: ByCopy<usize>,
    spans: Vec<(usize, usize, usize)>,
    given: Vec<u32>,
    // Zero is reserved for copies not given to shaders.
    part: u32,
    last: Option<usize>,
}

impl FrontPlan {
    pub(in crate::host) fn new() -> Self {
        Self {
            at: ByCopy::default(),
            spans: Vec::new(),
            given: Vec::new(),
            part: 1,
            last: None,
        }
    }

    fn index(&mut self, copy: usize) -> usize {
        if let Some(i) = self.last
            && self.spans[i].0 == copy
        {
            return i;
        }
        let i = *self.at.entry(copy).or_insert_with(|| {
            self.spans.push((copy, usize::MAX, 0));
            self.given.push(0);
            self.spans.len() - 1
        });
        self.last = Some(i);
        i
    }

    pub(in crate::host) fn push(&mut self, touch: Touch) {
        match touch {
            Touch::Refresh(copy, from, to) => self.add(copy, from, to, false),
            Touch::Write(copy) => self.add(copy, usize::MAX, 0, true),
            Touch::Part => self.part += 1,
            Touch::Title | Touch::Nothing => {}
        }
    }

    fn add(&mut self, copy: usize, from: usize, to: usize, written: bool) {
        let i = self.index(copy);
        if self.given[i] != self.part {
            let span = &mut self.spans[i];
            (span.1, span.2) = (span.1.min(from), span.2.max(to));
        }
        if written {
            self.given[i] = self.part;
        }
    }

    pub(in crate::host) fn finish(mut self) -> Vec<(usize, usize, usize)> {
        self.spans.retain(|s| s.1 < s.2);
        self.spans
    }
}

#[cfg(test)]
pub(in crate::host) fn front_spans(
    steps: impl Iterator<Item = Touch>,
) -> Vec<(usize, usize, usize)> {
    let mut plan = FrontPlan::new();
    for step in steps {
        plan.push(step);
    }
    plan.finish()
}

/// Touches of one list, per copy in the order of their first touch: the span
/// of its refreshes before its first write, and whether it is written.
pub(in crate::host) fn fold_touches(
    touches: impl Iterator<Item = Touch>,
) -> Vec<(usize, usize, usize, bool)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut copies: Vec<(usize, usize, usize, bool)> = Vec::new();
    let mut last = usize::MAX;
    for touch in touches {
        let (key, range) = match touch {
            Touch::Refresh(key, from, to) => (key, Some((from, to))),
            Touch::Write(key) => (key, None),
            _ => continue,
        };
        // (Most come several times on end.)
        let i = if copies.get(last).is_some_and(|c| c.0 == key) {
            last
        } else {
            *at.entry(key).or_insert_with(|| {
                copies.push((key, usize::MAX, 0, false));
                copies.len() - 1
            })
        };
        last = i;
        let c = &mut copies[i];
        match range {
            Some((from, to)) if !c.3 => (c.1, c.2) = (c.1.min(from), c.2.max(to)),
            Some(_) => {}
            None => c.3 = true,
        }
    }
    copies
}

/// Combine per-list plans, preserving part boundaries and first-touch order.
pub(in crate::host) fn join_keys<'a>(
    lists: impl Iterator<Item = &'a [(usize, usize, usize, bool)]>,
    parts: &[usize],
) -> Vec<(usize, usize, usize)> {
    let mut plan = FrontPlan::new();
    for (n, copies) in lists.enumerate() {
        if parts.contains(&n) {
            plan.push(Touch::Part);
        }
        for &(key, from, to, written) in copies {
            // Empty folded ranges denote a write without a preceding refresh.
            // Normalize them exactly as the original join did.
            let (from, to) = if from < to {
                (from, to)
            } else {
                (usize::MAX, 0)
            };
            plan.add(key, from, to, written);
        }
    }
    plan.finish()
}

/// The refreshes before each copy's first shader write, stopped by a title write.
#[derive(Default)]
pub(in crate::host) struct WrittenPlan {
    spans: ByCopy<(usize, usize, bool)>,
}
impl WrittenPlan {
    pub(in crate::host) fn push(&mut self, touch: Touch) -> bool {
        match touch {
            Touch::Refresh(copy, from, to) => {
                let span = self.spans.entry(copy).or_insert((from, to, false));
                if !span.2 {
                    (span.0, span.1) = (span.0.min(from), span.1.max(to));
                }
            }
            Touch::Write(copy) => {
                if let Some(span) = self.spans.get_mut(&copy) {
                    span.2 = true;
                }
            }
            Touch::Title => return false,
            Touch::Nothing | Touch::Part => {}
        }
        true
    }
    pub(in crate::host) fn finish(self) -> Vec<(usize, usize, usize)> {
        self.spans
            .into_iter()
            .filter(|(_, s)| s.2)
            .map(|(copy, (from, to, _))| (copy, from, to))
            .collect()
    }
}
#[cfg(test)]
pub(in crate::host) fn written_spans(
    steps: impl Iterator<Item = Touch>,
) -> Vec<(usize, usize, usize)> {
    let mut plan = WrittenPlan::default();
    for step in steps {
        if !plan.push(step) {
            break;
        }
    }
    plan.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn previous_front(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
        let mut at: ByCopy<usize> = ByCopy::default();
        // (Copy, from, to), in the order they come, and the part that gave it to
        // shaders last.
        let mut spans: Vec<(usize, usize, usize)> = Vec::new();
        let mut given: Vec<u32> = Vec::new();
        let (mut part, mut last) = (1, usize::MAX);
        for step in steps {
            match step {
                Touch::Refresh(copy, from, to) => {
                    // (Most come several times on end.)
                    let i = if spans.get(last).is_some_and(|s| s.0 == copy) {
                        last
                    } else {
                        *at.entry(copy).or_insert_with(|| {
                            spans.push((copy, usize::MAX, 0));
                            given.push(0);
                            spans.len() - 1
                        })
                    };
                    last = i;
                    if given[i] != part {
                        let span = &mut spans[i];
                        (span.1, span.2) = (span.1.min(from), span.2.max(to));
                    }
                }
                Touch::Write(copy) => {
                    let i = *at.entry(copy).or_insert_with(|| {
                        spans.push((copy, usize::MAX, 0));
                        given.push(0);
                        spans.len() - 1
                    });
                    given[i] = part;
                }
                Touch::Part => part += 1,
                Touch::Title | Touch::Nothing => {}
            }
        }
        spans.retain(|s| s.1 < s.2);
        spans
    }

    fn previous_written(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
        // (From, to, given to shaders.)
        let mut spans: ByCopy<(usize, usize, bool)> = ByCopy::default();
        for step in steps {
            match step {
                Touch::Refresh(copy, from, to) => {
                    let span = spans.entry(copy).or_insert((from, to, false));
                    if !span.2 {
                        (span.0, span.1) = (span.0.min(from), span.1.max(to));
                    }
                }
                // (Not refreshed before: nothing of it is due.)
                Touch::Write(copy) => {
                    if let Some(span) = spans.get_mut(&copy) {
                        span.2 = true;
                    }
                }
                Touch::Title => break,
                Touch::Nothing | Touch::Part => {}
            }
        }
        spans
            .into_iter()
            .filter(|(_, s)| s.2)
            .map(|(copy, (from, to, _))| (copy, from, to))
            .collect()
    }

    #[test]
    fn streaming_plans_match_previous_implementations() {
        let mut seed = 0x9e3779b9u64;
        for n in [0, 1, 16, 128, 4096, 65536] {
            for _ in 0..12 {
                let mut touches = Vec::new();
                for i in 0..n {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let key = 1 + ((seed >> 32) as usize % 128);
                    let from = i % 8192;
                    let touch = match seed % 17 {
                        0 => Touch::Part,
                        1 => Touch::Title,
                        2..=5 => Touch::Write(key),
                        6 => Touch::Nothing,
                        _ => Touch::Refresh(key, from, from + 1 + (seed as usize % 64)),
                    };
                    touches.push(touch);
                }
                assert_eq!(
                    front_spans(touches.iter().copied()),
                    previous_front(touches.iter().copied())
                );
                let mut a = written_spans(touches.iter().copied());
                let mut b = previous_written(touches.iter().copied());
                a.sort_unstable();
                b.sort_unstable();
                assert_eq!(a, b);
            }
        }
    }
}
