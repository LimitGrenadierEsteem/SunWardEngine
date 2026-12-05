use super::*;

#[test]
fn the_parts_of_a_page_written_since_it_was_taken() {
    let mut j = Journal {
        written: BTreeMap::new(),
        sharded_pages: None,
        parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
        ahead: Ahead::new(),
        ahead_asked: 0,
        kept: false,
    };
    assert_eq!(j.parts_since(7, 0), WHOLE);
    assert_eq!(j.note(7, WHOLE, 3), 0);
    // Parts 0 and 5 at 4, part 5 again at 6: at 2 the whole page is due.
    assert_eq!(j.note(7, 0b10_0001, 4), 3);
    assert_eq!(j.note(7, 0b10_0000, 6), 4);
    assert_eq!(j.parts_since(7, 2), WHOLE);
    assert_eq!(j.parts_since(7, 3), 0b10_0001);
    assert_eq!(j.parts_since(7, 4), 0b10_0000);
    assert_eq!(j.parts_since(7, 5), 0b10_0000);
    assert_eq!(j.parts_since(7, 6), 0);
    // Written whole: all of it, whoever took it before.
    assert_eq!(j.note(7, WHOLE, 8), 6);
    assert_eq!(j.parts_since(7, 7), WHOLE);
    // A page never written before: what was not named was never written.
    assert_eq!(j.note(9, 0b100, 9), 0);
    assert_eq!(j.parts_since(9, 5), 0b100);
}
