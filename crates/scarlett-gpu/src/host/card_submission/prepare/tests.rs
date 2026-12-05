use super::*;

/// A fresh process with device-local shadows. Verify the complete
/// submission path, not merely the comparison shader in isolation.
#[test]
#[ignore = "fresh native D3D12 process: CARD_BUFFERS_MIN_MB=1, SEND_OWN=1, RELAY=0"]
fn native_card_upload_hash_and_readback_are_byte_exact() {
    transfer_rounds(false);
}

#[test]
#[ignore = "fresh discrete D3D12 process: CARD_BUFFERS_MIN_MB=1, SEND_OWN=1, RELAY=2, RELAY_COPY=1"]
fn native_ordered_relay_copy_preserves_every_declared_fragment() {
    transfer_rounds(true);
}

fn transfer_rounds(ordered: bool) {
    let _turn = crate::indirect::tests::warp_turn();
    assert!(made_host().is_none());
    let host = host().expect("native D3D12 host");
    pc_compute_upload::transfer_rounds(host,ordered,false).expect("native transfer regression");
}
