//! Optional dispatch, skinning and slot diagnostics.
use super::*;

fn buffer_range(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Constant(address, size) => Some((*address, u64::from(*size))),
        other => crate::descriptor::host::buffer_range(other),
    }
}

impl State {
    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    pub(in crate::draw) fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    #[cfg(feature = "diagnostics")]
    /// `crate::skinlog::named` for every buffer a draw or dispatch names.
    pub(in crate::draw) fn skin_readers(&self, p: &HostPipeline, compute: bool) {
        let name = || crate::gpuprof::name(p);
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                if let (RootType::Table, Some(Root::Table(table))) =
                    (u.root, self.roots_ref(compute).get(usize::from(u.slot)))
                {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    let range = crate::descriptor::view(handle)
                        .as_ref()
                        .and_then(buffer_range);
                    if let Some((a, n)) = range {
                        crate::skinlog::named(&name, a, n, &format!("{:?}", u.kind));
                    }
                }
            }
            for (k, set) in [
                ("root cbv", &stage.root_cbvs),
                ("root srv", &stage.root_srvs),
                ("root uav", &stage.root_uavs),
            ] {
                for &(slot, _) in set.iter() {
                    if let Some(Root::View(a)) = self.roots_ref(compute).get(usize::from(slot)) {
                        crate::skinlog::named(&name, *a, 1, k);
                    }
                }
            }
        }
        if !compute {
            for v in &self.vertex {
                if v.address != 0 {
                    crate::skinlog::named(&name, v.address, u64::from(v.size), "vertices");
                }
            }
        }
    }

    #[cfg(feature = "diagnostics")]
    /// `crate::skinlog`: the dispatch's line, if its program is logged.
    pub(in crate::draw) fn skin_note(&self, list: &HostList, p: &HostPipeline, groups: [u32; 3]) {
        use std::fmt::Write;
        let Some(stage) = p.stages.first() else {
            return;
        };
        let hash = &stage.shader.hash;
        if !crate::skinlog::wants(hash) {
            return;
        }
        let t = stage.translated();
        let mut line = format!(
            "{:#x}	{hash}	{}x{}x{}",
            list as *const _ as usize, groups[0], groups[1], groups[2]
        );
        // Root constants and user data words, as the program reads them.
        let mut words: Vec<u32> = Vec::new();
        for r in self.roots_ref(true) {
            if let Root::Constants(c) = r {
                words.extend_from_slice(c);
            }
        }
        for u in &t.host.user_data {
            words.push(self.user_value(true, u.slot, u.root, u.dword));
        }
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let h = blake3::hash(&bytes);
        let _ = write!(
            line,
            "	c{:016x}",
            u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap_or_default())
        );
        let _ = write!(line, "	w");
        for w in words.iter().take(48) {
            let _ = write!(line, "{w:x},");
        }
        for u in &t.used {
            let kind = match u.kind {
                ResourceType::Srv => 'S',
                ResourceType::Uav => 'U',
                ResourceType::Cbv => 'C',
                _ => continue,
            };
            let range = match (u.root, self.roots_ref(true).get(usize::from(u.slot))) {
                (RootType::Table, Some(Root::Table(table))) => {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    crate::descriptor::view(handle)
                        .as_ref()
                        .and_then(buffer_range)
                }
                _ => None,
            };
            match range {
                Some((a, n)) => {
                    let c = if kind == 'U' {
                        "-".to_string()
                    } else {
                        crate::skinlog::content(a, n)
                    };
                    let _ = write!(
                        line,
                        "	{kind}{}+{}:{a:x}/{n:x}#{c}",
                        u.slot, u.table_offset_dwords
                    );
                }
                None => {
                    let _ = write!(line, "	{kind}{}+{}:tex", u.slot, u.table_offset_dwords);
                }
            }
        }
        for (k, set) in [
            ('c', &stage.root_cbvs),
            ('s', &stage.root_srvs),
            ('u', &stage.root_uavs),
        ] {
            for &(slot, _) in set.iter() {
                if let Some(Root::View(a)) = self.roots_ref(true).get(usize::from(slot)) {
                    let c = if k == 'u' {
                        "-".to_string()
                    } else {
                        crate::skinlog::content(*a, 4096)
                    };
                    let _ = write!(line, "	R{k}{slot}:{a:x}#{c}");
                }
            }
        }
        crate::skinlog::write(&line);
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    pub(in crate::draw) fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.texture.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(
                text,
                " targets {targets:?} depth {:?} state [{}]",
                described(self.depth),
                p.state
            );
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(
                    text,
                    " scissor [{} {} {} {}]",
                    r.left, r.top, r.right, r.bottom
                );
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage
                .root_cbvs
                .iter()
                .chain(&stage.root_srvs)
                .chain(&stage.root_uavs)
            {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find_root(*address).and_then(|(s, len)| {
                        Some((s.checked_gpu_range(*address, len)?, len))
                    });
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `SCARLETT_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    pub(in crate::draw) fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p
            .stages
            .iter()
            .find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t
            .used
            .iter()
            .filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler)
        {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = buffer_range(&view);
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot))
                    else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(
                            heap,
                            &format!("table:{label}"),
                            0,
                            index,
                        )),
                        None => {
                            let _ = write!(
                                text,
                                "\n    ~table {label} title=[{}]",
                                view_state(Some(&view))
                            );
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| {
                u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords
            })
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS)
                .as_ref()
                .and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(
                text,
                "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}"
            );
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t
                .used
                .iter()
                .find(|u| u.root == RootType::Constants)
                .map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL)
                .as_ref()
                .and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(
                text,
                "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}"
            );
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    pub(in crate::draw) fn slot_words(
        text: &mut String,
        heap: &crate::descriptor::Heap,
        label: &str,
        address: u64,
        len: usize,
    ) {
        use std::fmt::Write;
        let mut storage = [0u8; 512];
        let bytes = &mut storage[..len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, bytes) {
            let _ = write!(
                text,
                "\n    ~raw {label} at {address:#x} bytes {len}: unreadable"
            );
            return;
        }
        let words = || {
            bytes
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        };
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in words() {
            let _ = write!(text, " {w:08x}");
        }
        for (i, index) in words().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    pub(in crate::draw) fn slot_line(
        heap: &crate::descriptor::Heap,
        from: &str,
        at: usize,
        index: u32,
    ) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }
}
