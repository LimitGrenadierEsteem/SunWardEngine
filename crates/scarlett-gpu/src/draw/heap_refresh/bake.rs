//! Early texture preparation and synchronous bake publication.
use super::*;
impl State {
    /// Ensures textures claimed by background copy-queue uploads
    /// (`SCARLETT_UPLOAD_AHEAD=1`) or deferred behind the `neutral()` gray
    /// stand-in (`SCARLETT_SHOW_AFTER=1` / `shows_other`) have finished
    /// uploading and flipped to their real descriptors before a one-shot
    /// decoration bake draw samples them.
    pub(in crate::draw) fn flush_for_bake(
        &self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
    ) {
        scarlett_core::profile_scope!("flush_for_bake", 0);
        static RESCUED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
        let drained = crate::texture::ahead::drain();
        let mut settled = false;
        let mut flipped = 0usize;
        for _ in 0..4 {
            let need_settle = host.needs_gpu_settle_for_bake();
            if need_settle {
                settled = true;
                crate::host::settle_for_fence();
            }
            flipped += host.texture_views_remade();
            flipped += host.texture_slots_flip();
            if !need_settle || !host.needs_gpu_settle_for_bake() {
                break;
            }
        }
        let pending = host.take_pending_list_flips();
        let mut promoted = 0usize;
        if !pending.is_empty() {
            let this_list = (std::ptr::from_ref(list) as usize, list.epoch());
            let sampled = UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            };
            for item in pending {
                let mut uploaded_bytes = None;
                let (origin, index, handle, key) =
                    (item.origin, item.index(), item.handle(), item.key());
                if !host.slot_still_at(handle, key) {
                    continue;
                }
                let Some(view) = crate::descriptor::view(handle) else {
                    continue;
                };
                if let View::Placed(_, resource, desc) = &view {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                    if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                        host.restore_pending_list_flip(item);
                        continue;
                    }
                }
                if sync.is_some() || origin != this_list {
                    let placed = crate::descriptor::host::placed_texture(&view);
                    if let Some(&View::Shader(resource, _)) = placed.as_ref().or(Some(&view)) {
                        let resource = resource as This;
                        let texture = crate::resource::host_resource(resource);
                        let title_fills = texture
                            .as_ref()
                            .is_some_and(|copy| crate::texture::title_written(&copy.texture));
                        let first = match (&placed, &view) {
                            (Some(_), View::Placed(_, _, desc)) => crate::resource::first_mip(desc),
                            _ => 0,
                        };
                        if let (Some(sync), Some(copy)) =
                            (sync.as_deref_mut(), crate::resource::host_copy(resource))
                        {
                            sync.retain_texture(copy);
                        }
                        if title_fills
                            && !crate::texture::ahead::there(resource)
                            && (sync.is_some() || !crate::texture::unchanged(resource, first))
                        {
                            let was_staged = crate::texture::is_staged(resource);
                            let _ = crate::residency::take_staging_deferred();
                            let before_upload = list.epoch();
                            readable(list, sampled.kind, &view);
                            let failed = crate::residency::take_staging_deferred()
                                || crate::residency::upload_refused();
                            if !failed && list.epoch() != before_upload {
                                uploaded_bytes = Some(
                                    crate::texture::staged(resource, false)
                                        .map_or(0, |(bytes, _)| bytes),
                                );
                            }
                            if !was_staged {
                                crate::texture::unstage(resource);
                            }
                            if failed {
                                host.restore_pending_list_flip(item);
                                continue;
                            }
                        }
                    }
                }
                if let Some(sync) = sync.as_deref_mut() {
                    if queue_bake_promotion(
                        &mut sync.publish,
                        &mut sync.batch,
                        (index, handle, key),
                        uploaded_bytes,
                    ) && let Some(gpu) = crate::host::host()
                    {
                        sync.flush(gpu, list, host);
                    }
                } else {
                    let _ = host.mirror(index, handle, true);
                }
                promoted += 1;
            }
        }
        if drained > 0 || settled || flipped > 0 || promoted > 0 {
            let n = RESCUED[0].fetch_add(1, Ordering::Relaxed) + 1;
            let all_drained =
                RESCUED[1].fetch_add(drained as u64, Ordering::Relaxed) + drained as u64;
            let all_flipped =
                RESCUED[2].fetch_add(flipped as u64, Ordering::Relaxed) + flipped as u64;
            let all_promoted =
                RESCUED[3].fetch_add(promoted as u64, Ordering::Relaxed) + promoted as u64;
            if n.is_power_of_two() {
                tracing::info!(
                    frame = crate::frame::current(),
                    flushes = n,
                    drained_ahead = all_drained,
                    flipped = all_flipped,
                    promoted_from_lists = all_promoted,
                    settled,
                    "flushed deferred texture stand-ins before decoration bake"
                );
            }
        }
    }

    /// Whether a graphics draw is a one-shot texture compositor / decoration
    /// bake whose bindless texture inputs must be flushed and up to date
    /// before recording the draw. Matches known bake pixel/geometry shaders
    /// and structurally detects depth-less 4+ MRT square atlas bakes
    /// (`>= 512x512`) so unseen NPC/head/clothing shader permutations never
    /// bake `neutral()` or `null` stand-ins into permanent ped textures.
    pub(in crate::draw) fn is_bake_draw(&self, p: &HostPipeline) -> bool {
        if p.stages.iter().any(|s| {
            let h = s.shader.hash.as_str();
            BAKE_PIXEL_SHADERS.contains(&h) || BAKE_GEOMETRY_SHADERS.contains(&h)
        }) {
            return true;
        }
        self.depth == 0
            && self.targets.len() >= 4
            && self
                .targets
                .first()
                .and_then(|&t| crate::resource::texture_kind(t as This))
                .is_some_and(|(w, h, _)| w >= 512 && w == u64::from(h))
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. For decoration bakes, uploads run synchronously
    /// on a dedicated internal command list and descriptors are published only
    /// after the GPU copy finishes so concurrent `SCARLETT_THIN=1` lists can
    /// never submit a bake draw ahead of its texture uploads.
    pub(in crate::draw) fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        scarlett_core::profile_scope!("early_textures", 0);
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0) {
            return;
        }
        let is_bake = bake_ms > 0 && self.is_bake_draw(p);
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        // The common case is a draw in the already observed frame. Avoid a
        // cache-line bouncing atomic RMW on every recording thread.
        let first =
            FRAME.load(Ordering::Relaxed) != frame && FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        if !is_bake && !(first && early_ms > 0) {
            return;
        }
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        if is_bake {
            {
                scarlett_core::profile_scope!("early_bake", 0);
                self.prepare_bake_textures(list, heap, host, first, frame, bake_ms, &BAKED_MS);
            }
            return;
        }
        let budget = if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        {
            scarlett_core::profile_scope!("early_speculative", 0);
            self.prepare_speculative_textures(list, heap, host, budget);
        }
    }

    /// Optional early upload pass. Pending slots stay in the heap queue.
    fn prepare_speculative_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        budget: (u64, u64),
    ) {
        static DEFER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *DEFER.get_or_init(|| {
            std::env::var_os("SCARLETT_EARLY_TEXTURE_PRESSURE_DEFER").is_some_and(|v| v == "1")
        }) && crate::residency::pressured()
        {
            crate::prep_profile::counters().add(
                crate::prep_profile::Counter::EarlyTexturePressureDeferred,
                1,
            );
            return;
        }
        EARLY_TEXTURE_PASSES[0].fetch_add(1, Ordering::Relaxed);
        PASS_BUDGET.set(Some((budget.0, budget.1, false)));
        let _ = self.heap_textures(list, heap, host, None);
        PASS_BUDGET.set(None);
    }

    /// Required bakes retain their synchronous publication contract.
    fn prepare_bake_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        first: bool,
        frame: u64,
        bake_ms: u64,
        baked_ms: &AtomicU64,
    ) {
        let began = std::time::Instant::now();
        // Speculative private detiling only, outside BAKE_UPLOAD ownership.
        // No descriptor publication, allocation, or fence wait here.
        static PREFETCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *PREFETCH.get_or_init(|| {
            std::env::var_os("SCARLETT_BAKE_PRIVATE_PREFETCH").is_some_and(|v| v == "1")
        }) && crate::texture::prepared::enabled()
            && !crate::residency::pressured()
        {
            let _phase = crate::slow_profile::scope("bake_upload", "private_prefetch", 0, "none");
            for (handle, key) in host.peek_bake_inputs().into_iter().flatten() {
                if host.slot_still_at(handle, key)
                    && let Some(View::Shader(resource, _)) = crate::descriptor::view(handle)
                {
                    crate::texture::prefetch_existing_staging(resource as This);
                }
            }
        }
        let mut bake_slot = {
            let _wait = crate::slow_profile::scope("lock_wait", "BAKE_UPLOAD::lock", 0, "none");
            BAKE_UPLOAD.lock().unwrap_or_else(|e| e.into_inner())
        };
        let _hold = crate::slow_profile::scope("lock_hold", "BAKE_UPLOAD::lock", 0, "none");
        let gpu = crate::host::host();
        if bake_slot.is_none()
            && let Some(gpu) = gpu
        {
            match gpu.new_list() {
                Ok(upload_list) => *bake_slot = Some(BakeList::new(upload_list)),
                Err(e) => tracing::warn!(error = %e, "no host list for synchronous bake uploads"),
            }
        }
        let exact = bake_exact();
        if let (
            Some(gpu),
            Some(BakeList {
                list: bake_list,
                scratch,
            }),
        ) = (gpu, bake_slot.as_mut())
        {
            let mut sync = std::mem::take(scratch);
            crate::texture::BAKING.set(exact);
            {
                let _phase =
                    crate::slow_profile::scope("binding", "bake::flush_for_bake", 0, "none");
                self.flush_for_bake(bake_list, host, Some(&mut sync));
            }
            let left = bake_ms.saturating_sub(baked_ms.load(Ordering::Relaxed));
            let run_pass = left > 0
                && (first || !exact || {
                    let (writes, noted) = host.texture_news();
                    noted || host.bake_served.load(Ordering::Relaxed) != writes + 1
                });
            let mut served = false;
            if run_pass {
                let n = EARLY_TEXTURE_PASSES[1].fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    let [slots, due, ..] = HEAP_TEXTURES_QUEUE
                        .each_ref()
                        .map(|c| c.load(Ordering::Relaxed));
                    tracing::info!(
                        frame,
                        bakes = n,
                        queued_at_the_last_pass = slots,
                        due_at_the_last_pass = due,
                        uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                        "a draw of the title's decoration bake: textures picked by index are uploaded synchronously first (SCARLETT_BAKE_TEXTURES_MS=0: not)"
                    );
                }
                host.bake_served.store(0, Ordering::Relaxed);
                PASS_BUDGET.set(Some((left, 2 << 30, true)));
                served = self.heap_textures(bake_list, heap, host, Some(&mut sync));
                PASS_BUDGET.set(None);
            }
            crate::texture::BAKING.set(false);
            {
                let _phase = crate::slow_profile::scope("binding", "bake::gpu_flush", 0, "none");
                sync.flush(gpu, bake_list, host);
            }
            if run_pass && served && exact {
                host.bake_served
                    .store(host.texture_news().0 + 1, Ordering::Relaxed);
            }
            *scratch = sync.recycle();
            baked_ms.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
            return;
        }
        // Fallback when no host GPU list can be created (e.g. headless tests).
        crate::texture::BAKING.set(exact);
        self.flush_for_bake(list, host, None);
        crate::texture::BAKING.set(false);
        let left = bake_ms.saturating_sub(baked_ms.load(Ordering::Relaxed));
        if left == 0 {
            return;
        }
        if !first && exact {
            let (writes, noted) = host.texture_news();
            if !noted && host.bake_served.load(Ordering::Relaxed) == writes + 1 {
                return;
            }
        }
        EARLY_TEXTURE_PASSES[1].fetch_add(1, Ordering::Relaxed);
        PASS_BUDGET.set(Some((left, 2 << 30, true)));
        crate::texture::BAKING.set(exact);
        let _ = self.heap_textures(list, heap, host, None);
        crate::texture::BAKING.set(false);
        PASS_BUDGET.set(None);
        baked_ms.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
        return;
    }
}
