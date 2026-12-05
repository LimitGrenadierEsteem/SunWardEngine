//! What the indirect executions of a list ran, for the report of a removed
//! device: with `SCARLETT_D3D12_DRED=light` the lists carry no markers, and
//! the two device losses of 2026-11-25 (sessions play-1125-0203 and n02)
//! said only that a list of 814 (954) commands stopped at an indirect
//! execution. The pipeline of each was found hours later by finding the
//! same run of commands in a capture.
//!
//! Per list, in the order recorded: the pipeline (by its host object, whose
//! name is kept once) and the first root constants (user data) it had. The
//! report finds an indirect execution by how many the breadcrumbs' history
//! has before it. Nothing is kept without device-removed data.
//! `SCARLETT_D3D12_DRED=faults` and no data at all: nothing is noted.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// The kind of a direct mesh dispatch.
pub(crate) const DIRECT: u32 = u32::MAX;

/// Words of user data kept of each execution.
pub(crate) const WORDS: usize = 16;

/// Immutable locations recorded for an indirect execution. These identify the
/// arguments passed to ExecuteIndirect, not the GPU-consumed record contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Location {
    pub buffer_va: u64,
    pub offset: u64,
}

impl Location {
    /// Diagnostic arithmetic must not wrap a malformed address into a
    /// plausible one. The caller checks resource spans with execution_fits.
    fn address(self) -> Option<u64> {
        self.buffer_va.checked_add(self.offset)
    }
}

impl std::fmt::Display for Location {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "buffer {:#x} + {:#x}", self.buffer_va, self.offset)?;
        match self.address() {
            Some(address) => write!(f, " = {address:#x}"),
            None => f.write_str(" = overflow"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Arguments {
    pub guest: u64,
    pub count_guest: Option<u64>,
    pub stride: u32,
    pub source_shadow: u64,
    pub source: Location,
    pub execution: Location,
    pub count_native: Option<Location>,
}

/// One indirect execution.
#[derive(Clone, Copy)]
pub(crate) struct Ran {
    pipeline: usize,
    kind: u32,
    count: u32,
    words: [u32; WORDS],
    used: u8,
    arguments: Option<Arguments>,
}

#[derive(Default)]
pub(crate) struct Indirects {
    names: HashMap<usize, String>,
    ran: Vec<Ran>,
    /// The direct mesh dispatches, likewise.
    meshes: Vec<Ran>,
}

/// A list's, shared with the report's table of lists.
pub(crate) type Shared = Arc<Mutex<Indirects>>;

impl Indirects {
    /// An indirect execution of `kind` (the argument's type) of at most
    /// `count` records with `pipeline` (a host object) and user data.
    /// A direct mesh dispatch of `count` groups is of kind [`DIRECT`].
    pub(crate) fn note(
        &mut self,
        pipeline: usize,
        name: &str,
        kind: u32,
        count: u32,
        user: &[u32],
        arguments: Option<Arguments>,
    ) {
        self.names
            .entry(pipeline)
            .or_insert_with(|| name.to_owned());
        let used = user.len().min(WORDS);
        let mut words = [0; WORDS];
        words[..used].copy_from_slice(&user[..used]);
        let ran = Ran {
            pipeline,
            kind,
            count,
            words,
            used: used as u8,
            arguments,
        };
        if kind == DIRECT {
            self.meshes.push(ran);
        } else {
            self.ran.push(ran);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.ran.clear();
        self.meshes.clear();
        if self.names.len() > 512 {
            self.names.clear();
        }
    }

    /// The `nth` execution (from 0), or direct mesh dispatch: its text and
    /// its user data.
    pub(crate) fn nth(&self, nth: usize, direct: bool) -> Option<(String, &[u32])> {
        let ran = if direct { &self.meshes } else { &self.ran }.get(nth)?;
        let name = self
            .names
            .get(&ran.pipeline)
            .map_or("a pipeline", String::as_str);
        let words = &ran.words[..usize::from(ran.used)];
        Some((
            if direct {
                format!(
                    "{name} (a mesh dispatch of {} groups, the list's {nth}, user data {words:x?})",
                    ran.count
                )
            } else {
                let mut text = format!(
                    "{name} (indirect kind {} max {}, the list's indirect execution {nth}, user data {words:x?})",
                    ran.kind, ran.count
                );
                if let Some(args) = ran.arguments {
                    use std::fmt::Write;
                    let count_guest = args
                        .count_guest
                        .map_or_else(|| "none".to_owned(), |at| format!("{at:#x}"));
                    let count_native = args
                        .count_native
                        .map_or_else(|| "none".to_owned(), |at| at.to_string());
                    let _ = write!(
                        text,
                        "; recorded argument locations: guest {:#x}, stride {}, source shadow {} ({}), execution ({}), count guest {count_guest}, count native ({count_native})",
                        args.guest, args.stride, args.source_shadow, args.source, args.execution,
                    );
                }
                text
            },
            words,
        ))
    }
}

/// How many indirect executions come before command `at` of a history of
/// breadcrumb operations (`is` tells them): which of a list's it is.
pub(crate) fn before<T>(history: &[T], at: usize, is: impl Fn(&T) -> bool) -> usize {
    history[..at.min(history.len())]
        .iter()
        .filter(|op| is(op))
        .count()
}

/// The heap slots the user data may name, for the report to describe: the
/// words that are slots as they are, and the slots from where a word is a
/// table's byte offset (32 bytes a descriptor), `table` of them.
pub(crate) fn slots(words: &[u32], count: u32, table: u32) -> Vec<(usize, u32)> {
    let mut out = Vec::new();
    for (i, &word) in words.iter().enumerate() {
        if word > 0 && word < count && word % 32 != 0 {
            out.push((i, word));
        }
        if word % 32 == 0 && word / 32 > 16 && word / 32 < count {
            out.extend(
                (0..table)
                    .map(|k| (i, word / 32 + k))
                    .filter(|s| s.1 < count),
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The execution a breadcrumb history stops at is found by the ones
    /// before it, and its pipeline and user data are told.
    #[test]
    fn an_indirect_execution_is_found_by_its_place_in_the_history() {
        let mut all = Indirects::default();
        all.note(1, "[compute a]", 2, 1, &[0x2549f40, 0x20, 0x11], None);
        all.note(2, "[compute b]", 2, 1, &[7; 20], None);
        all.note(1, "another name of the same is not taken", 10, 4, &[], None);
        // dispatch, indirect, barrier, indirect, indirect
        let history = [6, 5, 15, 5, 5];
        let nth = before(&history, 3, |op| *op == 5);
        assert_eq!(nth, 1);
        let (text, words) = all.nth(nth, false).unwrap();
        assert!(
            text.starts_with("[compute b] (indirect kind 2 max 1"),
            "{text}"
        );
        assert_eq!(words, [7; WORDS]);
        all.note(2, "[mesh b]", DIRECT, 9, &[1], None);
        let (text, _) = all.nth(0, true).unwrap();
        assert!(
            text.starts_with("[compute b] (a mesh dispatch of 9 groups"),
            "{text}"
        );
        assert!(all.nth(1, true).is_none());
        let (text, words) = all.nth(2, false).unwrap();
        assert!(
            text.starts_with("[compute a] (indirect kind 10 max 4"),
            "{text}"
        );
        assert!(words.is_empty());
        assert!(all.nth(3, false).is_none());
        assert_eq!(before(&history, 99, |op| *op == 5), 3);
        all.clear();
        assert!(all.nth(0, false).is_none() && all.nth(0, true).is_none());
    }

    #[test]
    fn native_argument_address_does_not_wrap() {
        let mut at = Location {
            buffer_va: u64::MAX - 15,
            offset: 15,
        };
        assert_eq!(at.address(), Some(u64::MAX));
        at.offset = 16;
        assert_eq!(at.address(), None);
    }

    /// The same pipeline can use different original and rewritten buffers
    /// in one list. Breadcrumb lookup must retain each execution's own
    /// locations, including a missing count rather than a fabricated zero.
    #[test]
    fn breadcrumb_lookup_keeps_each_execution_argument_locations() {
        let first = Arguments {
            guest: 0x200040,
            count_guest: None,
            stride: 12,
            source_shadow: 3,
            source: Location {
                buffer_va: 0x400_0000,
                offset: 0x40,
            },
            execution: Location {
                buffer_va: 0x1_0000_0000,
                offset: 0x80,
            },
            count_native: None,
        };
        let second = Arguments {
            guest: 0x300060,
            count_guest: Some(0),
            source_shadow: 4,
            source: Location {
                buffer_va: 0x500_0000,
                offset: 0x60,
            },
            execution: Location {
                buffer_va: 0x2_0000_0000,
                offset: 0x100,
            },
            count_native: Some(Location {
                buffer_va: 0x600_0000,
                offset: 0,
            }),
            ..first
        };
        let mut all = Indirects::default();
        all.note(1, "[compute a]", 2, 1, &[], Some(first));
        all.note(1, "[compute a]", 2, 1, &[], Some(second));
        let history = [6, 5, 15, 5];
        let nth = before(&history, 3, |op| *op == 5);
        assert_eq!(nth, 1);
        assert_eq!(all.ran[nth].arguments, Some(second));
        assert_eq!(all.ran[0].arguments, Some(first));
        assert_eq!(
            all.ran[0].arguments.unwrap().source.address(),
            Some(0x400_0040)
        );
        assert_eq!(
            all.ran[nth].arguments.unwrap().source.address(),
            Some(0x500_0060)
        );
        assert_eq!(
            all.ran[0].arguments.unwrap().execution.address(),
            Some(0x1_0000_0080)
        );
        assert_eq!(
            all.ran[nth].arguments.unwrap().execution.address(),
            Some(0x2_0000_0100)
        );
        assert_eq!(all.ran[0].arguments.unwrap().count_guest, None);
        assert_eq!(all.ran[nth].arguments.unwrap().count_guest, Some(0));
        assert_eq!(all.ran[0].arguments.unwrap().count_native, None);
        assert_eq!(
            all.ran[nth]
                .arguments
                .unwrap()
                .count_native
                .unwrap()
                .address(),
            Some(0x600_0000)
        );
        all.clear();
        assert!(all.ran.is_empty());
    }

    /// A table's byte offset names the slots from it on; a small word that
    /// is no multiple of a descriptor's bytes names its own slot.
    #[test]
    fn user_data_names_slots() {
        let words = [0, 0x2549f40, 0x20, 0x11, 0x26f1, 0xffff_ffff];
        let slots = slots(&words, 1_245_184, 2);
        assert_eq!(
            slots,
            [
                (1, 0x2549f40 / 32),
                (1, 0x2549f40 / 32 + 1),
                (3, 0x11),
                (4, 0x26f1)
            ]
        );
    }
}
