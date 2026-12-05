//! Native submission ownership, optional diagnostics, and staging retention.
use super::*;

/// Capture known operands and immutable descriptor mappings before submission.
/// Native retention does not depend on diagnostic settings.
pub(in crate::host) fn audit_main_submission(
    host: &Host,
    runs: &[&HostList],
    value: u64,
    preludes: &texture_prelude::Uploads,
) -> crate::fence_ownership::Audit {
    let mut resources = Vec::<ID3D12Resource>::new();
    let native = crate::resource::pc_native_profile::enabled();
    let diagnostics = crate::allocation_registry::enabled();
    let mut buffers = std::collections::BTreeMap::new();
    let mut textures = std::collections::BTreeMap::new();
    let mut mappings = std::collections::BTreeMap::new();
    let mut heaps = std::collections::BTreeMap::new();
    if native || diagnostics {
        preludes.append_resources(&mut resources);
        for list in runs {
            {
                let d = list.deferred();
                if diagnostics {
                    for record in d.descriptor_generations.values() {
                        let before = resources.len();
                        let truncated = record.allocation_operands(&mut resources);
                        crate::fence_ownership::note_descriptor_snapshot(resources.len() - before, truncated);
                    }
                }
                if native {
                    // Deduplicate only identities of live Arc owners. Do not
                    // enumerate every leaf of an immutable bindless tree.
                    for s in d.native_buffer_owners.values() { pin_once(&mut buffers, s); }
                    for t in d.texture_copies.values() { pin_once(&mut textures, t); }
                    for m in d.guest_mappings.values() { pin_once(&mut mappings, m); }
                    for h in d.descriptor_owners.values() { pin_once(&mut heaps, h); }
                }
                resources.extend(d.native_buffer_owners.values().map(|s| s.buffer.clone()));
                resources.extend(d.uploads.iter().cloned());
                resources.extend(d.retired_indirect.iter().map(|(r, _)| r.clone()));
                resources.extend(d.plane_uploads.iter().map(|(c, _)| c.buffer.clone()));
                resources.extend(d.backs.iter().map(|(r, ..)| r.clone()));
                resources.extend(d.texture_copies.values().map(|c| c.texture.clone()));
                resources.extend(
                    d.kept
                        .iter()
                        .filter_map(|o| o.cast::<ID3D12Resource>().ok()),
                );
                for step in &d.copies {
                    match step {
                        Step::Refresh(s, ..) | Step::GpuWrite(s, ..) => {
                            resources.push(s.buffer.clone());
                            if native { pin_once(&mut buffers, s); }
                        }
                        Step::Texture(s, copy) => {
                            resources.push(s.audit_buffer().clone());
                            resources.extend(copy.iter().map(|c| c.texture.clone()));
                            if native {
                                for c in copy.iter() { pin_once(&mut textures, c); }
                            }
                        }
                        _ => {}
                    }
                }
            }
            {
                let states = list.states.lock().unwrap_or_else(|e| e.into_inner());
                resources.extend(states.values().map(|(_, _, c)| c.texture.clone()));
                if native {
                    for (_, _, c) in states.values() { pin_once(&mut textures, c); }
                }
            }
            list.scratch.append_resources(&mut resources);
            if let Some(Some((r, _))) = list.budget.get() {
                resources.push(r.clone());
            }
            if let Some(Some(r)) = list.card_budget.get() {
                resources.push(r.clone());
            }
            if let Some((r, _)) = list
                .indirect_args
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
            {
                resources.push(r.clone());
            }
            resources.extend(list.mesh_scratch.lock().unwrap_or_else(|e|e.into_inner())
                .iter().flatten().map(|(r,_)|r.clone()));
            resources.extend(
                list.batch_args
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .0
                    .iter()
                    .cloned(),
            );
        }
    }
    let mut audit = crate::fence_ownership::Audit::begin(&host.fence, value, 0, resources.iter());
    audit.retain_recordings(&host.fence, crate::fence_ownership::RecordingOwners {
        buffers: buffers.into_values().collect(),
        textures: textures.into_values().collect(),
        mappings: mappings.into_values().collect(),
        heaps: heaps.into_values().collect(),
    });
    let mut epochs = std::collections::BTreeMap::new();
    for list in runs {
        if let Some(pin) = &list.deferred().memory_epoch {
            epochs
                .entry(std::sync::Arc::as_ptr(pin) as usize)
                .or_insert_with(|| pin.clone());
        }
    }
    audit.retain_memory_epochs(&host.fence, epochs.into_values().collect());
    if crate::pool::exact_staging_reuse_enabled() {
        let mut records = Vec::new();
        let mut keys: ByCopy<()> = ByCopy::default();
        for list in runs {
            let d = list.deferred();
            for record in d.staging_recordings.values() {
                push_staging_once(&mut keys, &mut records, record);
            }
        }
        // Keep the existing trace/retention order, sorting only unique
        // recording identities. No intermediate Vec per command list.
        records.sort_unstable_by_key(|r| std::sync::Arc::as_ptr(r) as usize);
        audit.retain_staging(&host.fence, records);
    }
    audit
}


// Retention is an Arc reference to existing game allocations, not a copy.
fn pin_once<T>(owners: &mut std::collections::BTreeMap<usize, std::sync::Arc<T>>, owner: &std::sync::Arc<T>) {
    owners.entry(std::sync::Arc::as_ptr(owner) as usize).or_insert_with(|| owner.clone());
}

#[test]
fn recording_owner_identity_is_deduplicated_without_copying_payload() {
    let a = std::sync::Arc::new(vec![1u8; 64]);
    let b = std::sync::Arc::new(vec![1u8; 64]);
    let mut owners = std::collections::BTreeMap::new();
    pin_once(&mut owners, &a);
    pin_once(&mut owners, &a);
    pin_once(&mut owners, &b);
    assert_eq!(owners.len(), 2);
    assert_eq!(std::sync::Arc::strong_count(&a), 2);
    assert_eq!(std::sync::Arc::strong_count(&b), 2);
    let weak = std::sync::Arc::downgrade(&a);
    drop(a);
    assert!(weak.upgrade().is_some());
    drop(owners);
    assert!(weak.upgrade().is_none());
}
