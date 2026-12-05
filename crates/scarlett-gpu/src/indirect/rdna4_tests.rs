#[test]
fn rdna4_is_amds_0x7550_to_0x75ff() {
    assert!(super::rdna4_id(0x1002, 0x7550));
    assert!(super::rdna4_id(0x1002, 0x7590)); // RX 9060 XT
    assert!(super::rdna4_id(0x1002, 0x75ff));
    assert!(!super::rdna4_id(0x1002, 0x744c)); // RX 7900 XTX
    assert!(!super::rdna4_id(0x10de, 0x7550));
}
