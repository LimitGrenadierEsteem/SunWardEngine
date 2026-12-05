//! Optional diagnostic subscription to the retained native input consumer.
//!
//! SCARLETT_PC_NATIVE_SUBSCRIBE=on or cursor-test is separate from the normal bridge.
//! No selected player device or eight-slot subscription registry is changed.
//! A process-lifetime listener is initialized with a cursor-only callback before
//! the native attach helper can enumerate held keys. Only deliveries explicitly
//! scoped by native_input are forwarded to the title's normal event queue.
//!
//! A queued button phase is acknowledged only after the title's input-frame
//! counter advances, so listener consumers get separate down and up frames.

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
struct Event {
    packed_code: u32,
    flags: u32,
    reserved: u32,
    value: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Acknowledgement {
    pub generation: u64,
    pub code: u32,
    pub value: f32,
}

#[derive(Clone, Copy, Debug)]
struct Delivery {
    thread: u32,
    generation: u64,
    code: u32,
    value: f32,
}

fn matches_delivery(event: Event, index: u8, thread: u32, delivery: Delivery) -> bool {
    event.packed_code & 0xff == u32::from(index)
        && event.packed_code >> 8 == delivery.code
        && thread == delivery.thread
        && event.value.to_bits() == delivery.value.to_bits()
        && event.value.is_finite()
        && event.reserved == 0
        && matches!(event.flags, 3 | 7 | 11)
        && super::CODES.contains(&delivery.code)
}

#[derive(Default)]
struct Consumption {
    pending: Vec<(u8, Acknowledgement)>,
}

impl Consumption {
    fn queued(&mut self, native_frame: u8, ack: Acknowledgement) -> bool {
        if !matches!(ack.code, 0x1000..=0x1002 | 0x2002) {
            return true;
        }
        if self.pending.iter().any(|(_, old)| *old == ack) {
            return true;
        }
        if self.pending.len() == 16 {
            return false;
        }
        self.pending.push((native_frame, ack));
        true
    }

    fn consumed(&mut self, native_frame: u8) -> Vec<Acknowledgement> {
        let mut ready = Vec::new();
        self.pending.retain(|(queued_frame, ack)| {
            if *queued_frame != native_frame {
                ready.push(*ack);
                false
            } else {
                true
            }
        });
        ready
    }
}

// Only successful nonzero enqueues create a release obligation. A rejected
// release is retried; rejected presses never are. The fixed array also covers
// CURSOR_VALID, whose stale value would leave the native cursor present.
const RELEASE_CODES: [u32; 5] = [0x2003, 0x1000, 0x1001, 0x1002, 0x2002];

#[derive(Clone, Copy, Debug, Default)]
struct ReleaseControl {
    active: bool,
    needs_neutral: bool,
    queued_neutral: Option<u8>,
}

#[derive(Default)]
struct Releases {
    desired: super::Frame,
    controls: [ReleaseControl; RELEASE_CODES.len()],
}

impl Releases {
    fn buttons_neutral(&self) -> bool {
        self.controls[1..].iter().all(|control| {
            !control.active && !control.needs_neutral && control.queued_neutral.is_none()
        })
    }

    fn desire(&mut self, frame: super::Frame) {
        self.desired = frame;
        for (index, code) in RELEASE_CODES.iter().enumerate() {
            if self.controls[index].active && frame.control(*code).unwrap().0 == 0.0 {
                self.controls[index].needs_neutral = true;
            }
        }
    }

    fn barrier(&self) -> bool {
        self.controls.iter().any(|control| control.needs_neutral)
    }

    fn permit(&mut self, code: u32, value: f32) -> bool {
        let Some(index) = RELEASE_CODES
            .iter()
            .position(|candidate| *candidate == code)
        else {
            return true;
        };
        if value == 0.0 {
            // A reset can send valid0 followed by a fresh valid1 in one plan.
            // Preserve this obligation even when the final desired frame is1.
            self.controls[index].needs_neutral |= self.controls[index].active;
            return self.controls[index].queued_neutral.is_none();
        }
        !self.barrier()
    }

    fn accepted(&mut self, code: u32, value: f32, native_frame: u8) {
        let Some(index) = RELEASE_CODES
            .iter()
            .position(|candidate| *candidate == code)
        else {
            return;
        };
        let control = &mut self.controls[index];
        if value != 0.0 {
            control.active = true;
        } else if control.active || control.needs_neutral {
            control.needs_neutral = true;
            control.queued_neutral.get_or_insert(native_frame);
        }
    }

    fn consumed(&mut self, native_frame: u8) {
        for control in &mut self.controls {
            if control
                .queued_neutral
                .is_some_and(|queued| queued != native_frame)
            {
                *control = ReleaseControl::default();
            }
        }
    }

    fn retries(&self) -> Vec<Acknowledgement> {
        let mut result = Vec::new();
        for (index, code) in RELEASE_CODES.iter().enumerate() {
            let control = self.controls[index];
            if control.needs_neutral && control.queued_neutral.is_none() {
                result.push(Acknowledgement {
                    generation: self.desired.generation,
                    code: *code,
                    value: 0.0,
                });
            }
        }
        // Cursor presence may return after a completed neutral frame. This
        // reads the current post-focus-check plan and never resurrects a press.
        if !self.barrier()
            && !self.controls[0].active
            && self.desired.control(0x2003).unwrap().0 != 0.0
        {
            result.push(Acknowledgement {
                generation: self.desired.generation,
                code: 0x2003,
                value: 1.0,
            });
        }
        result
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::ffi::c_void;
    use std::mem::{MaybeUninit, size_of};
    use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
    use std::sync::{Mutex, OnceLock};
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThreadId};

    const DEVICE: usize = 0x09ab_1bc0;
    const DEVICE_TABLE: usize = 0x09ab_14c8;
    const DEVICE_VTABLE: usize = 0x065f_2100;
    const PAD_VTABLE: usize = 0x065f_1cc0;
    const SUBSCRIPTIONS: usize = 0x0ab7_a0c0;
    const CURRENT_PLAYER: usize = 0x0ab7_b0dc;
    const CURRENT_DEVICE: usize = 0x0ab7_b0e0;
    const CONSUMER: usize = 0x0ab7_7b90;
    const CONSUMER_MUTEX: usize = CONSUMER + 8;
    const QUEUE: usize = 0x0ab7_a240;
    const INPUT_FRAME: usize = 0x0ab7_a314;
    const ATTACH: usize = 0x05bd_9c70;
    const FORWARD: usize = 0x041c_94d0;
    const LOCK: usize = 0x0000_4b40;
    const UNLOCK: usize = 0x04d9_dab0;

    type NativeLock = unsafe extern "win64" fn(usize);
    type Attach = unsafe extern "win64" fn(usize, usize);
    type Forward = unsafe extern "win64" fn(usize, *const Event);

    /// The title owns only next/previous/list fields. Allocation is intentionally
    /// retained until process exit because native device shutdown may unlink it.
    #[repr(C)]
    struct Listener {
        context: usize,
        callback: usize,
        next: usize,
        previous: usize,
        list: usize,
    }

    struct Bridge {
        base: usize,
        listener: usize,
        attached: AtomicBool,
        stopped: AtomicBool,
        owner_thread: AtomicU32,
        device_index: AtomicU8,
        forward_logs: AtomicU32,
        consumed_logs: AtomicU32,
        delivery: Mutex<Option<Delivery>>,
        consumption: Mutex<Consumption>,
        releases: Mutex<Releases>,
    }

    static BRIDGE: OnceLock<Bridge> = OnceLock::new();

    fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
        mutex.lock().unwrap_or_else(|error| error.into_inner())
    }

    /// Configuration occurs before guest execution. The caller has already
    /// required PC profile and native_input=on. This optional route fails closed.
    pub(in super::super) fn configure(
        base: usize,
        size: usize,
        identity: &mut Option<super::super::LoaderTlsIdentity>,
    ) -> Result<(), ()> {
        match std::env::var("SCARLETT_PC_NATIVE_SUBSCRIBE")
            .unwrap_or_default()
            .as_str()
        {
            "" | "off" | "0" => return Ok(()),
            "on" | "cursor-test" => {}
            _ => {
                tracing::warn!("native cursor subscription skipped: unknown diagnostic mode");
                return Err(());
            }
        }
        let signatures: [(usize, usize, u64, &[(usize, u8)]); 6] = [
            (LOCK, 0xc9, 0x6435_c8d5_0012_83b4, &[(0x12, 0)]),
            (UNLOCK, 0x33, 0x7925_2be3_7cd4_a042, &[]),
            (
                ATTACH,
                0x1ab,
                0x5f7a_0f15_0c04_f1be,
                &[(0xad, 1), (0xc8, 0), (0x11b, 1), (0x17f, 1)],
            ),
            (FORWARD, 0x12a, 0x09b5_d30e_8c33_9f2b, &[]),
            (0x041c_b8e0, 0x8d, 0xee14_bc5b_087a_e79a, &[]),
            (0x041c_b9e0, 0x2d1, 0x2d3b_ca71_3647_012d, &[(0x271, 1)]),
        ];
        for (rva, length, expected, sites) in signatures {
            let actual = rva
                .checked_add(length)
                .filter(|end| *end <= size)
                .and_then(|_| read_bytes(base.checked_add(rva)?, length))
                .and_then(|bytes| {
                    super::super::guarded_code_hash(
                        base, size, rva, &bytes, sites, identity, read_bytes,
                    )
                });
            if actual != Some(expected) {
                tracing::warn!(rva, "native cursor subscription skipped: code mismatch");
                return Err(());
            }
        }
        if INPUT_FRAME >= size || base.checked_add(size).is_none() {
            return Err(());
        }
        let listener = Box::leak(Box::new(Listener {
            context: base + CONSUMER,
            callback: filtered_callback as *const () as usize,
            next: 0,
            previous: 0,
            list: 0,
        })) as *mut Listener as usize;
        BRIDGE
            .set(Bridge {
                base,
                listener,
                attached: AtomicBool::new(false),
                stopped: AtomicBool::new(false),
                owner_thread: AtomicU32::new(0),
                device_index: AtomicU8::new(0xff),
                forward_logs: AtomicU32::new(0),
                consumed_logs: AtomicU32::new(0),
                delivery: Mutex::new(None),
                consumption: Mutex::new(Consumption::default()),
                releases: Mutex::new(Releases::default()),
            })
            .map_err(|_| ())?;
        tracing::warn!("native cursor-only consumer subscription diagnostic configured");
        Ok(())
    }

    struct GuestLock<'a>(&'a Bridge);
    impl GuestLock<'_> {
        fn acquire(bridge: &Bridge) -> GuestLock<'_> {
            // This exact native mutex is recursive: LOCK+3b increments its
            // recursion count for the same guest TLS thread owner; UNLOCK
            // decrements it. No Rust mutex is held while entering guest code.
            let enter: NativeLock = unsafe { std::mem::transmute(bridge.base + LOCK) };
            unsafe { enter(bridge.base + CONSUMER_MUTEX) };
            GuestLock(bridge)
        }
    }
    impl Drop for GuestLock<'_> {
        fn drop(&mut self) {
            let leave: NativeLock = unsafe { std::mem::transmute(self.0.base + UNLOCK) };
            unsafe { leave(self.0.base + CONSUMER_MUTEX) };
        }
    }

    fn initialized_player(bridge: &Bridge) -> Option<u8> {
        let selected = read_copy::<u8>(bridge.base + CURRENT_DEVICE)?;
        if selected >= 32 || read_copy::<i32>(bridge.base + CURRENT_PLAYER)? < 0 {
            return None;
        }
        let devices = read_copy::<[usize; 32]>(bridge.base + DEVICE_TABLE)?;
        let pad = devices[usize::from(selected)];
        if read_copy::<usize>(pad)? != bridge.base + PAD_VTABLE {
            return None;
        }
        let mut valid = false;
        let mut spare = false;
        for index in 0..8 {
            let slot = bridge.base + SUBSCRIPTIONS + index * 0x30;
            let fields = read_copy::<[usize; 5]>(slot)?;
            let device_index = read_copy::<u8>(slot + 0x28)?;
            spare |= device_index == 0xff;
            valid |= device_index == selected
                && fields[0] == bridge.base + CONSUMER
                && fields[1] == bridge.base + FORWARD
                && fields[4] == pad + 8;
        }
        if !valid || !spare {
            return None;
        }
        let mut indices = devices
            .iter()
            .enumerate()
            .filter(|(_, device)| **device == bridge.base + DEVICE);
        let index = indices.next()?.0;
        if indices.next().is_some() {
            return None;
        }
        Some(index as u8)
    }

    /// Called only from the retained device's existing update callback, after
    /// its original keyboard update has finished. Never called from a host UI
    /// or timer thread. The title may schedule later serialized updates on a
    /// different guest worker; each delivery records its actual current thread.
    pub(in super::super) fn update(device: usize) -> Vec<Acknowledgement> {
        let Some(bridge) = BRIDGE.get() else {
            return Vec::new();
        };
        if device != bridge.base + DEVICE || bridge.stopped.load(Ordering::Acquire) {
            return Vec::new();
        }
        let thread = unsafe { GetCurrentThreadId() };
        if bridge.attached.load(Ordering::Acquire) {
            if read_copy::<usize>(bridge.listener + 0x20) != Some(device + 8) {
                bridge.stopped.store(true, Ordering::Release);
                super::super::cursor_bindings::stop();
                lock(&bridge.consumption).pending.clear();
                tracing::warn!("native cursor subscription removed by title; diagnostic stopped");
                return Vec::new();
            }
        } else {
            // Delay until normal native player initialization is complete.
            // The title's native input mutex serializes the registry/queue;
            // the node is attached on the same device-update thread that
            // already traverses this device's listeners.
            // Do not touch the native mutex before its subsystem has
            // completed normal player/subscription initialization.
            if initialized_player(bridge).is_none() {
                return Vec::new();
            }
            let _guest = GuestLock::acquire(bridge);
            let Some(index) = initialized_player(bridge) else {
                return Vec::new();
            };
            if read_copy::<usize>(device) != Some(bridge.base + DEVICE_VTABLE)
                || read_copy::<[usize; 4]>(device + 8) != Some([0; 4])
            {
                // Leave preexisting listeners and active iterator state alone.
                return Vec::new();
            }
            bridge.device_index.store(index, Ordering::Release);
            bridge.owner_thread.store(thread, Ordering::Release);
            let attach: Attach = unsafe { std::mem::transmute(bridge.base + ATTACH) };
            unsafe { attach(device, bridge.listener) };
            if read_copy::<usize>(bridge.listener + 0x20) != Some(device + 8)
                || read_copy::<[usize; 3]>(device + 8)
                    != Some([bridge.listener, bridge.listener, 1])
            {
                bridge.stopped.store(true, Ordering::Release);
                tracing::warn!("native cursor subscription attachment was not confirmed");
                return Vec::new();
            }
            bridge.attached.store(true, Ordering::Release);
            tracing::info!(
                thread,
                index,
                "native cursor-only consumer subscription attached"
            );
        }
        // The counter increments before logical processing finishes, while the
        // same native mutex remains held. Wait for that entire frame to finish,
        // then release the native lock before touching any Rust state or parent.
        let buttons_neutral = lock(&bridge.releases).buttons_neutral();
        let frame = {
            let _guest = GuestLock::acquire(bridge);
            super::super::cursor_bindings::update_under_lock(bridge.base, buttons_neutral);
            read_copy::<u8>(bridge.base + INPUT_FRAME)
        };
        let Some(frame) = frame else {
            return Vec::new();
        };
        lock(&bridge.releases).consumed(frame);
        let observed = lock(&bridge.consumption).consumed(frame);
        if !observed.is_empty() && bridge.consumed_logs.fetch_add(1, Ordering::Relaxed) < 32 {
            let current_selected = read_copy::<u8>(bridge.base + CURRENT_DEVICE);
            tracing::info!(input_frame = frame, ?current_selected, phases = ?observed,
                "native PC cursor phases consumed by title input frame");
        }
        observed
    }

    /// Read-only attachment proof for activity notification. No native or Rust
    /// lock is acquired or retained by this accessor.
    pub(in super::super) fn attached_mouse_index(device: usize) -> Option<u8> {
        let bridge = BRIDGE.get()?;
        if device != bridge.base + DEVICE
            || !bridge.attached.load(Ordering::Acquire)
            || bridge.stopped.load(Ordering::Acquire)
            || read_copy::<usize>(device) != Some(bridge.base + DEVICE_VTABLE)
        {
            return None;
        }
        let fields = read_copy::<[usize; 5]>(bridge.listener)?;
        let index = bridge.device_index.load(Ordering::Acquire);
        if fields[0] != bridge.base + CONSUMER
            || fields[1] != filtered_callback as *const () as usize
            || fields[4] != device + 8
            || index >= 32
            || read_copy::<usize>(bridge.base + DEVICE_TABLE + usize::from(index) * 8)
                != Some(device)
        {
            return None;
        }
        Some(index)
    }

    /// Set only after this update's focus/capture/expiry checks and plan.
    pub(in super::super) fn set_desired(frame: super::super::Frame) {
        if let Some(bridge) = BRIDGE.get() {
            lock(&bridge.releases).desire(frame);
        }
    }

    /// Called after normal pointer dispatch and final-frame publication. At
    /// most five neutral events, or one current cursor-presence event, are sent.
    /// No press is replayed; pending neutrals block newer positive controls.
    pub(in super::super) fn retry_releases() {
        let Some(bridge) = BRIDGE.get() else { return };
        if !bridge.attached.load(Ordering::Acquire) || bridge.stopped.load(Ordering::Acquire) {
            return;
        }
        let retries = lock(&bridge.releases).retries();
        for retry in retries {
            let delivery = scope(retry.generation, retry.code, retry.value);
            if !delivery.active {
                continue;
            }
            let event = Event {
                packed_code: retry.code << 8
                    | u32::from(bridge.device_index.load(Ordering::Acquire)),
                flags: if retry.code == 0x2003 { 3 } else { 11 },
                reserved: 0,
                value: retry.value,
            };
            forward(bridge.base + CONSUMER, &event);
        }
    }

    /// A repeated coordinate event still dirties its logical dependencies in
    /// 41cb9e0. Queue both current values after attachment even if stationary;
    /// readiness waits for a complete native frame after both acceptances.
    pub(in super::super) fn replay_coordinates(frame: super::super::Frame) {
        let Some(bridge) = BRIDGE.get() else { return };
        if frame.values[2] == 0.0
            || !bridge.attached.load(Ordering::Acquire)
            || bridge.stopped.load(Ordering::Acquire)
        {
            return;
        }
        for (index, code) in [0x2000, 0x2001].into_iter().enumerate() {
            if !super::super::cursor_bindings::replay_needed(code) {
                continue;
            }
            let value = frame.values[index];
            let delivery = scope(frame.generation, code, value);
            if !delivery.active {
                continue;
            }
            let event = Event {
                packed_code: code << 8 | u32::from(bridge.device_index.load(Ordering::Acquire)),
                flags: 3,
                reserved: 0,
                value,
            };
            forward(bridge.base + CONSUMER, &event);
        }
    }

    pub(in super::super) struct DeliveryScope {
        active: bool,
    }
    impl Drop for DeliveryScope {
        fn drop(&mut self) {
            if self.active {
                if let Some(bridge) = BRIDGE.get() {
                    *lock(&bridge.delivery) = None;
                }
            }
        }
    }

    pub(in super::super) fn scope(generation: u64, code: u32, value: f32) -> DeliveryScope {
        let Some(bridge) = BRIDGE.get() else {
            return DeliveryScope { active: false };
        };
        if !bridge.attached.load(Ordering::Acquire) || bridge.stopped.load(Ordering::Acquire) {
            return DeliveryScope { active: false };
        }
        let thread = unsafe { GetCurrentThreadId() };
        if thread != bridge.owner_thread.load(Ordering::Acquire) {
            // The parent serializes updates across guest workers. Each scope
            // still accepts only callbacks on this actual delivery thread;
            // worker migration does not change focus or pointer continuity.
            bridge.owner_thread.store(thread, Ordering::Release);
        }
        let mut delivery = lock(&bridge.delivery);
        if delivery.is_some() {
            return DeliveryScope { active: false };
        }
        *delivery = Some(Delivery {
            thread,
            generation,
            code,
            value,
        });
        DeliveryScope { active: true }
    }

    unsafe extern "win64" fn filtered_callback(context: usize, event: *const Event) {
        let _ = std::panic::catch_unwind(|| forward(context, event));
    }

    fn forward(context: usize, event_pointer: *const Event) {
        let Some(bridge) = BRIDGE.get() else { return };
        if context != bridge.base + CONSUMER || bridge.stopped.load(Ordering::Acquire) {
            return;
        }
        let Some(delivery) = *lock(&bridge.delivery) else {
            return;
        };
        let Some(event) = read_copy::<Event>(event_pointer as usize) else {
            return;
        };
        if !matches_delivery(
            event,
            bridge.device_index.load(Ordering::Acquire),
            unsafe { GetCurrentThreadId() },
            delivery,
        ) {
            return;
        }
        if !super::super::cursor_bindings::allow_value(delivery.code, delivery.value)
            || !lock(&bridge.releases).permit(delivery.code, delivery.value)
        {
            return;
        }
        // This native lock prevents an unrelated enqueue/dequeue from making
        // our acceptance observation ambiguous. Its original callback takes
        // the same recursive lock. No Rust mutex spans either guest call.
        let _guest = GuestLock::acquire(bridge);
        let Some(before) = read_copy::<u16>(bridge.base + QUEUE + 8) else {
            return;
        };
        let Some(frame) = read_copy::<u8>(bridge.base + INPUT_FRAME) else {
            return;
        };
        if before >= 4096 {
            return;
        }
        let forward: Forward = unsafe { std::mem::transmute(bridge.base + FORWARD) };
        unsafe { forward(context, event_pointer) };
        let Some(after) = read_copy::<u16>(bridge.base + QUEUE + 8) else {
            return;
        };
        let Some(queue) = read_copy::<usize>(bridge.base + QUEUE) else {
            return;
        };
        if after != before + 1
            || read_copy::<Event>(queue.saturating_add(usize::from(before) * 16)) != Some(event)
        {
            // The title may intentionally exclude a control family this frame.
            drop(_guest);
            if bridge.forward_logs.fetch_add(1, Ordering::Relaxed) < 32 {
                let current_selected = read_copy::<u8>(bridge.base + CURRENT_DEVICE);
                tracing::info!(
                    code = delivery.code,
                    input_frame = frame,
                    ?current_selected,
                    before,
                    after,
                    "native PC cursor event excluded by title consumer"
                );
            }
            return;
        }
        drop(_guest);
        if bridge.forward_logs.fetch_add(1, Ordering::Relaxed) < 32 {
            let current_selected = read_copy::<u8>(bridge.base + CURRENT_DEVICE);
            tracing::info!(
                code = delivery.code,
                value = delivery.value,
                generation = delivery.generation,
                input_frame = frame,
                ?current_selected,
                before,
                after,
                "native PC cursor event queued"
            );
        }
        super::super::cursor_bindings::coordinate_accepted(delivery.code, frame);
        lock(&bridge.releases).accepted(delivery.code, delivery.value, frame);
        let accepted = lock(&bridge.consumption).queued(
            frame,
            Acknowledgement {
                generation: delivery.generation,
                code: delivery.code,
                value: delivery.value,
            },
        );
        if !accepted {
            tracing::warn!("native cursor subscription acknowledgement bound reached");
        }
    }

    fn read_bytes(address: usize, length: usize) -> Option<Vec<u8>> {
        if address < 0x10000 || address.checked_add(length).is_none() {
            return None;
        }
        let mut bytes = vec![0; length];
        let mut count = 0;
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                address as *const c_void,
                bytes.as_mut_ptr().cast(),
                length,
                &mut count,
            )
        };
        (ok != 0 && count == length).then_some(bytes)
    }

    fn read_copy<T: Copy>(address: usize) -> Option<T> {
        if address < 0x10000 || address.checked_add(size_of::<T>()).is_none() {
            return None;
        }
        let mut value = MaybeUninit::<T>::uninit();
        let mut count = 0;
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                address as *const c_void,
                value.as_mut_ptr().cast(),
                size_of::<T>(),
                &mut count,
            )
        };
        (ok != 0 && count == size_of::<T>()).then(|| unsafe { value.assume_init() })
    }
}

#[cfg(windows)]
pub(super) use platform::{
    attached_mouse_index, configure, replay_coordinates, retry_releases, scope, set_desired, update,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn delivery(code: u32) -> Delivery {
        Delivery {
            thread: 42,
            generation: 7,
            code,
            value: 1.0,
        }
    }
    fn event(code: u32) -> Event {
        Event {
            packed_code: code << 8 | 2,
            flags: 7,
            reserved: 0,
            value: 1.0,
        }
    }
    fn ack(generation: u64) -> Acknowledgement {
        Acknowledgement {
            generation,
            code: 0x2002,
            value: 1.0,
        }
    }

    #[test]
    fn native_event_layout_matches_the_guest_callback() {
        assert_eq!(std::mem::size_of::<Event>(), 16);
        assert_eq!(std::mem::offset_of!(Event, value), 12);
    }

    #[test]
    fn only_scoped_proven_pointer_controls_are_forwarded() {
        assert!(matches_delivery(event(0x2002), 2, 42, delivery(0x2002)));
        for code in [0x41, 0x1003, 0x1008, 0x100a, 0x3006] {
            assert!(!matches_delivery(event(code), 2, 42, delivery(code)));
        }
        assert!(!matches_delivery(event(0x2002), 3, 42, delivery(0x2002)));
        assert!(!matches_delivery(event(0x2002), 2, 43, delivery(0x2002)));
        assert!(!matches_delivery(event(0x2002), 2, 42, delivery(0x1000)));
        let mut wrong = event(0x2002);
        wrong.value = 0.0;
        assert!(!matches_delivery(wrong, 2, 42, delivery(0x2002)));
    }

    #[test]
    fn queued_press_waits_for_a_native_input_frame_to_consume_it() {
        let mut state = Consumption::default();
        assert!(state.queued(5, ack(7)));
        assert!(state.consumed(5).is_empty());
        assert_eq!(state.consumed(6), vec![ack(7)]);
        assert!(state.consumed(7).is_empty());
    }

    #[test]
    fn native_counter_wrap_and_duplicate_aliases_are_bounded() {
        let mut state = Consumption::default();
        assert!(state.queued(255, ack(7)));
        assert!(state.queued(255, ack(7)));
        assert_eq!(state.pending.len(), 1);
        assert_eq!(state.consumed(0), vec![ack(7)]);
        for generation in 0..16 {
            assert!(state.queued(0, ack(generation)));
        }
        assert!(!state.queued(0, ack(16)));
        assert_eq!(state.pending.len(), 16);
    }

    fn desired(valid: bool, left: bool, generation: u64) -> super::super::Frame {
        let mut frame = super::super::Frame::default();
        frame.values[2] = if valid { 1.0 } else { 0.0 };
        frame.values[3] = if left { 1.0 } else { 0.0 };
        frame.values[6] = frame.values[3];
        frame.generation = generation;
        frame
    }

    #[test]
    fn rejected_release_retries_only_actually_accepted_controls() {
        let mut state = Releases::default();
        state.desire(desired(true, true, 1));
        assert!(state.permit(0x1000, 1.0));
        state.accepted(0x1000, 1.0, 10);
        state.desire(desired(false, false, 2));
        assert!(state.permit(0x1000, 0.0));
        // A rejected enqueue never calls accepted().
        let retry = Acknowledgement {
            generation: 2,
            code: 0x1000,
            value: 0.0,
        };
        assert_eq!(state.retries(), vec![retry]);
        state.consumed(11);
        assert_eq!(state.retries(), vec![retry]);
        assert!(!state.permit(0x2002, 1.0));
        assert!(state.permit(0x2000, 0.5));
    }

    #[test]
    fn release_barrier_waits_for_complete_native_frame() {
        let mut state = Releases::default();
        state.accepted(0x1000, 1.0, 10);
        state.desire(desired(false, false, 2));
        assert!(state.permit(0x1000, 0.0));
        state.accepted(0x1000, 0.0, 11);
        assert!(state.retries().is_empty());
        assert!(!state.permit(0x1000, 1.0));
        state.consumed(11);
        assert!(!state.permit(0x2003, 1.0));
        state.consumed(12);
        assert!(state.permit(0x1000, 1.0));
        assert!(!state.barrier());
    }

    #[test]
    fn cursor_presence_returns_only_from_current_post_focus_plan() {
        let mut state = Releases::default();
        state.desire(desired(true, false, 1));
        state.accepted(0x2003, 1.0, 1);
        // One plan can reset and immediately baseline a new surface.
        state.desire(desired(true, false, 3));
        assert!(state.permit(0x2003, 0.0));
        assert!(!state.permit(0x2003, 1.0));
        assert_eq!(state.retries()[0].value, 0.0);
        state.accepted(0x2003, 0.0, 2);
        state.consumed(3);
        assert_eq!(
            state.retries(),
            vec![Acknowledgement {
                generation: 3,
                code: 0x2003,
                value: 1.0,
            }]
        );
        // Focus loss after update() and before dispatch suppresses restoration.
        state.desire(desired(false, false, 4));
        assert!(state.retries().is_empty());
    }

    #[test]
    fn suppressed_press_is_never_replayed_after_neutralization() {
        let mut state = Releases::default();
        state.accepted(0x1000, 1.0, 1);
        state.desire(desired(false, false, 2));
        assert!(state.permit(0x1000, 0.0)); // failed native enqueue
        state.desire(desired(true, true, 3));
        assert!(!state.permit(0x1000, 1.0));
        state.accepted(0x1000, 0.0, 2);
        state.consumed(3);
        let retry = state.retries();
        assert_eq!(retry.len(), 1);
        assert_eq!(retry[0].code, 0x2003);
        assert_eq!(retry[0].value, 1.0);
        assert!(
            retry
                .iter()
                .all(|event| event.code == 0x2003 || event.value == 0.0)
        );
    }

    #[test]
    fn binding_attachment_waits_for_accepted_button_release_consumption() {
        let mut state = Releases::default();
        state.accepted(0x2003, 1.0, 1);
        assert!(state.buttons_neutral()); // cursor presence is not a held button
        state.accepted(0x1000, 1.0, 1);
        assert!(!state.buttons_neutral());
        state.accepted(0x1000, 0.0, 2);
        assert!(!state.buttons_neutral());
        state.consumed(2);
        assert!(!state.buttons_neutral());
        state.consumed(3);
        assert!(state.buttons_neutral());
    }

    #[test]
    fn neutral_obligations_are_fixed_size_and_handle_frame_wrap() {
        let mut state = Releases::default();
        for code in RELEASE_CODES {
            state.accepted(code, 1.0, 254);
        }
        state.desire(desired(false, false, 2));
        assert_eq!(state.retries().len(), 5);
        for retry in state.retries() {
            state.accepted(retry.code, retry.value, 255);
        }
        state.consumed(255);
        assert!(state.barrier());
        assert!(state.retries().is_empty());
        state.consumed(0);
        assert!(!state.barrier());
        assert!(state.retries().is_empty());
    }
}
