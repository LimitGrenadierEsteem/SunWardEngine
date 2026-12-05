//! DRED markers. Shader identity is borrowed, not allocated per dispatch.
use super::*;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DISPATCH_TRACE_ID: AtomicU64 = AtomicU64::new(1);

fn prefix_matches(hash: &str, prefix: &str) -> bool {
    hash.as_bytes()
        .get(..prefix.len())
        .is_some_and(|s| s.eq_ignore_ascii_case(prefix.as_bytes()))
}

fn dispatch_trace_selected(hash: &str) -> bool {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES
        .get_or_init(|| {
            std::env::var("SCARLETT_DRED_DISPATCH_TRACE_HASH")
                .unwrap_or_default()
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .iter()
        .any(|prefix| prefix_matches(hash, prefix))
}

pub(super) struct Trace<'a> {
    id: u64,
    hash: &'a str,
    selected: bool,
}
pub(super) fn begin<'a>(
    state: &State,
    list: &HostList,
    p: &'a HostPipeline,
    [x, y, z]: [u32; 3],
    flags: u32,
) -> Trace<'a> {
    let id = NEXT_DISPATCH_TRACE_ID.fetch_add(1, Ordering::Relaxed);
    let hash = p.stages.first().map_or("", |s| s.shader.hash.as_str());
    let selected = dispatch_trace_selected(hash);
    list.note_op(|| {
        state.op_text(
            format!("dispatch-begin id={id} groups={x}x{y}x{z} flags={flags:#x}"),
            true,
        )
    });
    Trace { id, hash, selected }
}
impl Trace<'_> {
    pub(super) fn end(self, list: &HostList, [x, y, z]: [u32; 3], flags: u32) {
        if self.selected {
            let Self { id, hash, .. } = self;
            list.note_op(|| {
                format!(
                    "dispatch-complete id={id} shader={hash} groups={x}x{y}x{z} flags={flags:#x}"
                )
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefix_matching_preserves_ascii_fold_without_allocations() {
        for hash in ["", "AaBb1234", "abCD", "aZ", "x\u{00e9}", "\u{00c4}BC"] {
            for prefix in [
                "",
                "a",
                "aa",
                "AAbb",
                "abcd",
                "aZZ",
                "x\u{00e9}",
                "\u{00c4}",
                "\u{00e4}",
                "0123456789",
            ] {
                assert_eq!(
                    prefix_matches(hash, prefix),
                    hash.to_ascii_lowercase()
                        .starts_with(&prefix.to_ascii_lowercase())
                );
            }
        }
    }
}
