use super::{ShaderSpans, note_span, written_since};

#[test]
fn spans_are_found_by_address_across_pieces() {
    let mut spans = ShaderSpans::default();
    spans.note((0x10_0000 - 8, 0x10_0000 + 8), 1);
    spans.note((0, 64 << 20), 2);
    assert!(spans.since((0x10_0000, 0x10_0004), 0));
    assert!(spans.since((0xff_fff8, 0xff_fffc), 0));
    assert!(!spans.since((0x10_0000, 0x10_0004), 2));
    assert!(spans.since((5 << 20, (5 << 20) + 4), 1), "the wide span");
    assert!(!spans.since((65 << 20, (65 << 20) + 4), 0));
}

#[test]
fn writes_after_a_mark_are_told_from_those_before() {
    let mut spans = Vec::new();
    note_span(&mut spans, (0x100, 0x200), 1);
    note_span(&mut spans, (0x400, 0x500), 2);
    assert!(
        !written_since(&spans, (0x100, 0x110), 1),
        "written at the mark, not after"
    );
    assert!(written_since(&spans, (0x100, 0x110), 0));
    assert!(written_since(&spans, (0x4f0, 0x600), 1));
    assert!(
        !written_since(&spans, (0x200, 0x400), 0),
        "between the ranges"
    );
    // The same range declared again is written again.
    note_span(&mut spans, (0x100, 0x200), 3);
    assert_eq!(spans.len(), 2);
    assert!(written_since(&spans, (0x1f0, 0x1f4), 2));
}
