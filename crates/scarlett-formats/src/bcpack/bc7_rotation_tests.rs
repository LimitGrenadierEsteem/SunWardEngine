use super::{bc7_precision, rotation};

#[test]
fn rotation_is_read_only_in_modes_4_and_5() {
    for mode in 0u16..8 {
        let ctrl = mode | 2 << 3;
        assert_eq!(
            rotation(ctrl),
            if matches!(mode, 4 | 5) { 2 } else { 0 },
            "mode {mode}"
        );
    }
    // A mode without a rotation field keeps its precisions whatever bits 3-4 hold.
    for mode in [0u16, 1, 2, 3, 6, 7] {
        assert_eq!(
            bc7_precision(mode | 3 << 3),
            bc7_precision(mode),
            "mode {mode}"
        );
    }
}
