//! texture refresh for State.
use super::*;
mod budget;
mod completion;
mod mapping;
mod recheck;
mod record;
mod reuse;

impl State {
    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `SCARLETT_HEAP_TEXTURES=0` turns it off.
    pub(super) fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
    ) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("SCARLETT_HEAP_TEXTURES").is_none_or(|v| v != "0"))
        {
            return true;
        }
        let _texture_pass = crate::texture::tex_span(10, 0);
        let memory = {
            let _phase = crate::slow_profile::scope("texture_heap", "residency_query", 0, "none");
            crate::host::host().and_then(|h| h.video_memory())
        };
        let (per_frame, explicit) = budget::frame_budget(memory.map(|[budget, ..]| budget));
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room(memory);
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        let baking = crate::texture::BAKING.get();
        let required = PASS_BUDGET.get().is_some_and(|(_, _, bake)| bake);
        let super::texture_pass_plan::TexturePassPlan {
            due,
            census,
            on_time,
        } = {
            let _phase = crate::slow_profile::scope("texture_heap", "due_plan", 0, "none");
            super::texture_pass_plan::prepare(host, frame, room, baking)
        };
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`SCARLETT_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now
            .saturating_sub(PASSED.swap(now, Ordering::Relaxed))
            .max(1);
        let most = (4000 / took).clamp(16, 256);
        let budget::PassLimits {
            span,
            bytes_at_most,
            growth_byte_budget,
            reuse_byte_budget,
            reuse_only,
            spent_before_pass,
            protect,
            optional,
        } = budget::PassLimits::new(
            per_frame,
            explicit,
            on_time,
            required,
            baking,
            sync.is_some(),
            &SPENT,
        );
        // Keep fresh growth forbidden even if a later budget sample clears pressure.
        let _reuse_scope = crate::residency::staging_reuse_scope(reuse_byte_budget);

        // Bound speculative catch-up latency without changing texture quality.
        let span = if (protect || (optional && crate::residency::texture_ram_guard_enabled()))
            && crate::residency::limited_host_ram()
        {
            span.min(std::time::Duration::from_millis(25))
        } else {
            span
        };
        let flushes_before_pass = sync
            .as_deref()
            .map_or(std::time::Duration::ZERO, |sync| sync.flush_time);
        let began = std::time::Instant::now();
        if sync.is_none() {
            host.bake_served.store(0, Ordering::Relaxed);
        }
        let mut served = true;
        let mut considered = 0u64;
        let mut reuse_deferred = 0u64;
        let mut mapping_deferred = 0u64;
        let mut staging_skipped = 0u64;
        let mut stop_reason = "complete";
        static SKIP_DEFERRED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let skip_deferred = *SKIP_DEFERRED.get_or_init(|| {
            std::env::var_os("SCARLETT_TEXTURE_SKIP_DEFERRED").is_some_and(|v| v == "1")
        });
        let due_count = due.len();
        for (index, write) in due {
            if reuse_only && crate::residency::staging_reuse_exhausted() {
                stop_reason = "reuse_credit";
                served = false;
                break;
            }
            let budget_spent =
                staging_pass_spent(SPENT.load(Ordering::Relaxed), spent_before_pass, reuse_only);
            let flushes = sync
                .as_deref()
                .map_or(std::time::Duration::ZERO, |sync| sync.flush_time)
                .saturating_sub(flushes_before_pass);
            // The old pass waited for its GPU work only after preparation.
            // Intermediate fences must not consume that preparation allowance.
            let preparation = bake_preparation_elapsed(began.elapsed(), flushes);
            if budget_spent >= bytes_at_most || preparation > span {
                stop_reason = if budget_spent >= bytes_at_most {
                    "byte_budget"
                } else {
                    "time_budget"
                };
                served = false;
                break;
            }
            considered += 1;
            let _slot = crate::slow_profile::scope(
                "texture_heap",
                "slot_prepare_record",
                index as u64,
                "descriptor_slot",
            );
            // The heap geometry is immutable. Re-read descriptor records as
            // needed (a title may rewrite them), but not their fixed handle.
            let handle = heap.handle(index);
            let reuse_texture = if reuse_only {
                let existing = reuse::resolve(host, index, handle);
                if existing.is_none() {
                    reuse_deferred += 1;
                    served = false;
                    continue;
                }
                existing
            } else {
                None
            };
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB;
            // only a changed texture is uploaded again.
            // `SCARLETT_HEAP_RECHECK=0`: uploaded once, as before.
            // One found changed by such a look is looked at in the next frame
            // again: the textures left that change unnoticed are ones the
            // title paints all the time through another view of their pages
            // (all their blocks are shown at other addresses too), and each
            // was shown four frames late, over and over.
            let Some((again_in, last_mapped)) = recheck::pending(host, index, handle, write, frame)
            else {
                continue;
            };
            let (partly, there) = match mapping::probe(
                handle,
                host,
                index,
                write,
                frame,
                most,
                last_mapped,
                optional,
            ) {
                mapping::Mapping::Ready { partly, there } => (partly, there),
                mapping::Mapping::Deferred => {
                    served = false;
                    mapping_deferred += 1;
                    continue;
                }
                mapping::Mapping::Skipped => continue,
            };
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(View::Shader(object, _)) = handle.and_then(crate::descriptor::view)
                && crate::resource::buffer_bytes(object as This).is_none()
                && !crate::resource::title_fills(object as This)
            {
                host.texture_slot_done(index, write, None);
                continue;
            }
            // From here on a host texture is made: not without room. The
            // slot stays due.
            // Not so a slot already made from this very view: its host
            // texture exists, and uploading it again takes none of the
            // card's memory. It was refused all the same, so a texture the
            // title filled after its first upload kept its empty host copy
            // from the moment the card reached the line, which is the first
            // world frame in eight launches of nine: the same slots were
            // found changed again at every pass and never uploaded (run
            // 179: 33,000 such findings), and the main character's face
            // had its colour only in the launches that entered the world
            // under the line. `SCARLETT_REUPLOAD_WHEN_FULL=0`: refused, as
            // before.
            if !room {
                let has_its_texture = reupload_when_full()
                    && handle.is_some_and(|handle| host.texture_slot_made_from(index, handle));
                if !has_its_texture {
                    refused += 1;
                    if full_card_pass() {
                        // Held back for the frames of about four seconds
                        // (`most`), or until the card has room; the pass
                        // goes on, within a count that bounds one pass.
                        host.texture_slot_held(index, write, frame + most);
                        if refused > 1024 {
                            stop_reason = "vram_refusal_limit";
                            break;
                        }
                    } else if refused > 256 {
                        stop_reason = "vram_refusal_limit";
                        break;
                    }
                    continue;
                }
                let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_multiple_of(500) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            // Gate new host texture creation / staging on commit reserve after
            // `mapped == 0` reclamation (`texture_slot_gone`) has run, and
            // before mirroring a slot to an unuploaded texture.
            // Recheck the cached OS sample before admitting another optional
            // candidate, not just at pass entry. The sampler is rate limited.
            if optional && crate::residency::texture_ram_guard_ceiling(512) < 512 {
                stop_reason = "physical_ram_reserve";
                served = false;
                break;
            }
            if !crate::residency::admit_texture_pass_for_queue(required, protect, reuse_only) {
                stop_reason = "residency_pressure";
                served = false;
                break;
            }
            // A slot that shows the texture by an earlier view of it (one
            // from another level) goes on doing so until the upload of what
            // the new one shows has run.
            let sync_bake = sync.is_some();
            let shows_other = !reuse_only
                && !baking
                && !sync_bake
                && crate::resource::held_only()
                && handle.is_some_and(|handle| host.texture_slot_shows_other(index, handle));
            // A slot that shows nothing of it yet, or something else, shows it
            // when the upload has run too.
            let late = !reuse_only
                && !shows_other
                && !baking
                && !sync_bake
                && crate::descriptor::host::show_after()
                && handle.is_some_and(|handle| !host.texture_slot_made_from(index, handle));
            let mirror_span = crate::texture::tex_span(14, 0);
            let (view, bake_key, reused) = if let Some((view, resource, copy)) = reuse_texture {
                (Some(view), None, Some((resource, copy)))
            } else if sync_bake {
                match handle.and_then(|handle| host.prepare_bake_slot(index, handle)) {
                    Some((view, key)) => (Some(view), Some(key), None),
                    None => (None, None, None),
                }
            } else {
                let view = handle.and_then(|handle| {
                    if shows_other || late {
                        crate::descriptor::view(handle)
                    } else {
                        host.mirror(index, handle, true)
                    }
                });
                (view, None, None)
            };
            drop(mirror_span);
            let at_once = || {
                if (late || bake_key.is_some())
                    && let Some(handle) = handle
                {
                    let _ = host.mirror(index, handle, true);
                }
            };
            let placed =
                if let (Some(View::Placed(_, _, desc)), Some((resource, _))) = (&view, &reused) {
                    Some(View::Shader(*resource as usize, desc[..10].try_into().ok()))
                } else {
                    view.as_ref()
                        .and_then(crate::descriptor::host::placed_texture)
                };
            if crate::residency::upload_refused() {
                stop_reason = "upload_refused";
                served = false;
                break;
            }
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    at_once();
                    host.texture_slot_done(index, write, None);
                    continue;
                }
            };
            let texture = match reused {
                Some((_, copy)) => Some(copy),
                None => crate::resource::host_resource(resource),
            };
            if crate::residency::upload_refused() {
                stop_reason = "upload_refused";
                served = false;
                break;
            }
            if texture.is_none()
                && crate::resource::pc_native_profile::enabled()
                && !resource.is_null()
                && crate::resource::buffer_bytes(resource).is_none()
            {
                // Allocation/residency failure is not a GPU-written target,
                // and must never complete this texture's upload request.
                stop_reason = "native_texture_unavailable";
                served = false;
                break;
            }
            let title_fills = texture
                .as_ref()
                .is_some_and(|copy| crate::texture::title_written(&copy.texture));
            if !title_fills {
                at_once();
                // a render target, a depth or unordered access texture: the host's own
                host.texture_slot_done(index, write, None);
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = crate::texture::is_staged(resource);
            // The host copy holds these very bytes: nothing to upload.
            let first = match (&placed, &view) {
                (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                _ => 0,
            };
            let same = !tabled && {
                let _phase = crate::slow_profile::scope(
                    "texture_heap",
                    "unchanged_check",
                    index as u64,
                    "descriptor_slot",
                );
                crate::texture::unchanged(resource, first)
            };
            if same {
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                if !completion::publish_bake(sync.as_deref_mut(), bake_key, handle, index, resource)
                {
                    if shows_other && let Some(handle) = handle {
                        let _ = host.mirror(index, handle, true);
                    }
                    // Its bytes are in, or on the way there in a list before.
                    if late
                        && texture
                            .as_ref()
                            .is_some_and(|copy| crate::pool::fresh(&copy.texture))
                        && !crate::texture::ahead::there(resource)
                    {
                        if let Some(handle) = handle {
                            host.texture_slot_show_after(list, index, handle);
                        }
                    } else {
                        at_once();
                    }
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = if again.is_none() && heap_recheck() {
                    crate::texture::title_span(resource, first)
                } else {
                    None
                };
                completion::finish_slot(host, index, write, frame, again_in, again, memory);
                continue;
            }
            // The first upload of a texture no list has used: on a queue of
            // its own, and the slot shows it as soon as that has run.
            let ahead = if late
                && !tabled
                && texture
                    .as_ref()
                    .is_some_and(|copy| crate::pool::fresh(&copy.texture))
            {
                crate::texture::ahead::take(
                    resource,
                    first,
                    there.filter(|_| partly.is_none()).unwrap_or(u64::MAX),
                )
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                if let Some(handle) = handle {
                    host.texture_slot_show_ahead(job, index, handle);
                }
                if let Taken::New(job) = ahead {
                    crate::texture::ahead::send(job);
                }
            }
            if ahead.is_none() && crate::residency::upload_refused() {
                stop_reason = "upload_refused";
                served = false;
                break;
            }
            let late = late && ahead.is_none();
            let recorded_upload = record::upload(
                list,
                view.as_ref(),
                placed.as_ref(),
                reuse_only,
                ahead.is_some(),
                there,
                partly,
            );
            // A failed or deferred staging allocation leaves this slot due.
            // Publishing it or marking it served would lose the only retry for
            // some materials.
            let staging_deferred = ahead.is_none() && crate::residency::take_staging_deferred();
            if ahead.is_none() && (staging_deferred || crate::residency::upload_refused()) {
                stop_reason = "staging_deferred_or_refused";
                served = false;
                // Optional one-frame retry coalescing for speculative work.
                // Keep the exact descriptor write and all upload metadata.
                // A new descriptor write/remap can make it due immediately.
                static RETRY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if staging_deferred
                    && !required
                    && !baking
                    && sync.is_none()
                    && !crate::residency::upload_refused()
                    && *RETRY.get_or_init(|| {
                        std::env::var_os("SCARLETT_STAGING_RETRY_COALESCE")
                            .is_some_and(|v| v == "1")
                    })
                {
                    host.texture_slot_probe_pending(index, write, frame);
                }
                // Speculative independent slots may still fit the staging pool.
                // Do not publish this deferred slot; its write remains due.
                if super::texture_pass_plan::skip_deferred(
                    skip_deferred,
                    required,
                    baking,
                    sync.is_some(),
                    staging_deferred,
                    crate::residency::upload_refused(),
                    staging_skipped,
                ) {
                    staging_skipped += 1;
                    continue;
                }
                if reuse_only && !crate::residency::upload_refused() {
                    // A large/fragmented request stays due; smaller existing
                    // textures may still fit the remaining committed ranges.
                    reuse_deferred += 1;
                    continue;
                }
                break;
            }
            completion::publish_bake(sync.as_deref_mut(), bake_key, handle, index, resource);
            if shows_other && let Some(handle) = handle {
                host.texture_slot_flip(list, index, handle);
            }
            if late && let Some(handle) = handle {
                host.texture_slot_show_after(list, index, handle);
            }
            #[cfg(feature = "diagnostics")]
            if crate::book::on()
                && let Some(texture) = texture.as_ref().filter(|t| crate::pool::fresh(&t.texture))
            {
                use windows::core::Interface;
                let raw = texture.texture.as_raw() as usize;
                let asked = crate::host::submissions();
                list.defer_host(move || {
                    let (started, finished) = crate::host::submissions();
                    crate::book::note(raw, || {
                        format!(
                            "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                            crate::host::now_ms() as f64 / 1e3
                        )
                    });
                });
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(
                    why,
                    slot = index,
                    "the host device went while textures picked by index were made ready; last: {text}"
                );
                crate::host::log_removal_context();
                return false;
            }
            let (bytes, whole) =
                crate::texture::staged(resource, there.is_none()).unwrap_or((0, true));
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                host.texture_slot_done(index, write, again);
                if recorded_upload && let Some(sync) = sync.as_deref_mut() {
                    sync.uploaded(bytes, list, host);
                }
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            let memory = if again.is_none() && heap_recheck() {
                crate::texture::staged_memory(resource)
            } else {
                None
            };
            crate::texture::unstage(resource);
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = crate::resource::room(crate::host::host().and_then(|h| h.video_memory()));
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            completion::finish_slot(host, index, write, frame, again_in, again, memory);
            if recorded_upload && let Some(sync) = sync.as_deref_mut() {
                sync.uploaded(bytes, list, host);
            }
        }
        if crate::texture::texture_profile() {
            let flushes = sync
                .as_deref()
                .map_or(std::time::Duration::ZERO, |sync| sync.flush_time)
                .saturating_sub(flushes_before_pass);
            tracing::info!(target: "scarlett_gpu::texture_profile", frame, due_count, considered, refused, room,
                served, stop_reason, elapsed_us = began.elapsed().as_micros() as u64,
                preparation_us = bake_preparation_elapsed(began.elapsed(), flushes).as_micros() as u64,
                sync_flush_us = flushes.as_micros() as u64,
                spent_bytes = SPENT.load(Ordering::Relaxed),
                pass_spent_bytes = SPENT.load(Ordering::Relaxed).saturating_sub(spent_before_pass),
                byte_budget = bytes_at_most,
                growth_byte_budget, reuse_byte_budget, reuse_only, reuse_deferred, mapping_deferred, staging_skipped,
                time_budget_ms = span.as_millis() as u64, queued = census[0], due_slots = census[1],
                oldest_frames = census[4], waiting_memory = census[2], partial = census[3], "texture_pass");
        }
        if sync.is_none() && baking && served {
            host.bake_served
                .store(host.texture_news().0 + 1, Ordering::Relaxed);
        }
        served
    }
}
