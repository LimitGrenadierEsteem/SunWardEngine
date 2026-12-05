//! Native indirect-command signatures and per-thread cache.
use super::*;

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
pub(super) fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    use std::sync::{Arc, LazyLock, Mutex, OnceLock};
    type Key = (u32, u32);
    type Entry = Arc<OnceLock<Option<ID3D12CommandSignature>>>;
    static MADE: LazyLock<Mutex<std::collections::HashMap<Key, Entry>>> =
        LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));
    thread_local! {
        static LOCAL: std::cell::RefCell<[Option<(Key,ID3D12CommandSignature)>;4]> =
            const { std::cell::RefCell::new([None,None,None,None]) };
    }
    let slot = match kind {
        0 => 0,
        1 => 1,
        2 => 2,
        10 => 3,
        _ => return None,
    };
    let key = (kind, stride);
    if let Some(signature) = LOCAL
        .try_with(|local| {
            local.borrow()[slot]
                .as_ref()
                .filter(|(k, _)| *k == key)
                .map(|(_, s)| s.clone())
        })
        .ok()
        .flatten()
    {
        return Some(signature);
    }
    let cell = {
        let _phase = crate::prep_profile::span(PrepScope::IndirectSignatureRegistry);
        MADE.lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(key)
            .or_insert_with(|| Arc::new(OnceLock::new()))
            .clone()
    };
    let value = cell.get_or_init(|| create_host_signature(kind, stride));
    let Some(signature) = value.as_ref() else {
        // Preserve retry-on-failure, without removing a newer attempt.
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        if made
            .get(&key)
            .is_some_and(|other| Arc::ptr_eq(other, &cell))
        {
            made.remove(&key);
        }
        return None;
    };
    let _ = LOCAL.try_with(|local| {
        local.borrow_mut()[slot] = Some((key, signature.clone()));
    });
    Some(signature.clone())
}

fn create_host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    let _phase = crate::prep_profile::span(PrepScope::IndirectSignatureCreate);
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let signature = signature?;
    Some(signature)
}
