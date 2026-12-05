//! Isolated v2: guarded pane activation plus native focus and current Accept dispatch after a true hit.
//! No hook installation. Call only within a current native map invocation and
//! after releasing every Rust lock and native input-consumer lock.
//!
//! Ownership: screen router619e180 is embedded in view61a1ac0 at+1f8, with
//! backpointer+10 (5869570/58696b0). Native input583f9b0->22beda0 takes the LAST
//! state from ROUTER +60/count+5c, then two16-byte action-handler arrays and a THIRD navigation array.
//! Third+30/count+2c holds pointers to16-byte tagged records (22bf170).
//! Tag1 is a navigation component (22bf340 ->2a27fb0). Only exact6314eb0
//! current navigation roots and reciprocal owned children are accepted.
//! All controller views must lie in the current screen-view subtree.
//!
//! Native selector2a2d630(view,out24,childIndex) derives indices via+2d0/+350.
//! It is the original base+2f8 fallback. Native2a28820 mode0 applies full focus.
//! Selection-path postcondition must match before reusing the current enum396
//! processor's eight-byte Accept event6318160 and original filter/dispatch.
//! No emulated A press, no broadcast, no object reads after Accept returns.
#![cfg(windows)]
use std::{ffi::c_void, marker::PhantomData, rc::Rc};
const MAP_TABLES: [usize; 3] = [0x6195f80, 0x6196030, 0x6195ed0];
const NAVIGATION_TABLE: usize = 0x6314eb0;
const STACK_TABLE: usize = 0x630d9d0;
const SCREEN_TABLE: usize = 0x619e180;
const SCREEN_VIEW_TABLE: usize = 0x61a1ac0;
const ROOT_TABLE: usize = 0x6310bd0;
const BUTTON_TABLE: usize = 0x6196500;
const COMPOSITE_TABLE: usize = 0x61962c0;
const ACCEPT_EVENT_TABLE: usize = 0x6318160;
const ACCEPT_TYPE: u32 = 0x4557a5df;
const MAX_CHILDREN: usize = 512;
const MAX_PARENTS: usize = 32;
const MAX_PROCESSORS: usize = 96;
const MAX_STACK: usize = 64;
const MAX_HANDLERS: usize = 64;
const MAX_CONTROLLERS: usize = 64;
// Nested wrapper selectors deliberately excluded.
const VIEW_CONTRACTS: [(usize, usize, usize); 8] = [
    (0x631c680, 0x2a2d1a0, 0x4380),
    (0x63141d0, 0x2a2d1a0, 0x4380),
    (0x63149a0, 0x2a2d1a0, 0x4380),
    (0x6317ad0, 0x2a376c0, 0x4380),
    (0x6310bd0, 0x2a44040, 0x4380),
    (0x61a1ac0, 0x2a2d1a0, 0x4380),
    (0x6310470, 0x2a2d1a0, 0x4380),
    (0x631ad00, 0x2a3d5c0, 0x2a3b570),
];
const CODE: &[(usize, usize, u64)] = &[
    (0x2a28a30, 0x154, 0x794f27f43f06cd91),
    (0x2a27f20, 0xd, 0xe777e39b4a29ac7f),
    (0x23179f0, 0x7, 0xa54cc6cbda946cd6),
    (0x2a27d00, 0x4d, 0xe5b8028233caaac3),
    (0x2a27fb0, 0x176, 0x6e60dd7d53243f3d),
    (0x230b8c0, 0x50, 0x1f05a1ab59cee4a7),
    (0x2a28b90, 0x38, 0x41e57e89fa679149),
    (0x2a28fc0, 0xa9, 0x3ee83518ae5bd6f1),
    (0x232c8e0, 0x14a, 0x253a89e51b4f9e98),
    (0x2331a60, 0x141, 0xa7121440f4c309bc),
    (0x232c680, 0x253, 0x288e355444d7c68c),
    (0x2331730, 0x322, 0xea97a4cc82c71664),
    (0x2a506a0, 0x30, 0xe19ed3ea96cc64c6),
    (0x2a4f080, 0x2f, 0xf21321f19e3c87bb),
    (0x1b15260, 0x9, 0x8e158a7731195d99),
    (0x2a25460, 0x2f, 0x5268411f72d61ca8),
    (0x2a25490, 0x9, 0x3655ddd1d15ba537),
    (0x22f3860, 0x21, 0xa5b8b9007cb71f2c),
    (0x22f3890, 0x7, 0x715f4accfab54b9c),
    (0x2a3d5c0, 0x5a, 0x960cc0f6ee6d7b32),
    (0x2a3b570, 0x89, 0xe04cf8a91401de15),
    (0x2a27e70, 0x59, 0x9338c74907e1eb68),
    (0x230b810, 0xa2, 0xf5d827253cf7865a),
    (0x22bf170, 0x59, 0xf8db49f6017a5ed1),
    (0x22bf340, 0x51, 0xab595f45f29d6e9c),
    (0x22bdf20, 0xb, 0x43006fc6ad1af193),
    (0x22be0e0, 0xb, 0xa1d3c7aa62cc9c1a),
    (0x2a297a0, 0xf9, 0x92a1b9c57e2d679d),
    (0x230a660, 0x7b, 0x3b18eba5a2c69377),
    (0x2a2d630, 0xd7, 0x85ed94a1d9050be5),
    (0x2a28820, 0x150, 0x746be8042c16ea20),
    (0x2a289d0, 0x5f, 0xea35bfc264c0d3a1),
    (0x1a3f1e0, 0x29, 0xee7406d110a03d91),
    (0xc80b90, 0x34, 0xd8571d499e3f01ee),
    (0xc80be0, 0x3d, 0x06cc99b5d3229248),
    (0x2a2d1a0, 0x44, 0x54dbda281944d12e),
    (0x2a376c0, 0x55, 0x4f15bc0690e843ca),
    (0x2a44040, 0x46, 0xbb0faa9cb26851f6),
    (0x2252230, 0xb2, 0x5930a65084590dd1),
    (0x2a24770, 0x16, 0xff61f6b24de13009),
    (0x2a249d0, 0x70, 0xa86ba74fd2d371a0),
    (0x2a534a0, 0x19, 0x77b91057fc649318),
    (0x2a53c00, 0x39, 0x8cdd8743f98e6715),
    (0x583f240, 0x11, 0xd34ea41e61ede066),
    (0x2a506d0, 0x19, 0xa2cd3fe41e168c7e),
    (0x2a506f0, 0x9, 0xfc43a09fa9563ad2),
    (0xa7ef90, 0x6, 0xa3dbcb2d9d6ef034),
    (0x4380, 0x1, 0xaf647e4c8602ffd2),
    (0x22beda0, 0x8b, 0x0607a3cd8c16c695),
    (0x22bee30, 0x70, 0xb8363541ffa7891f),
    (0x22bf000, 0xe5, 0x9f9628427c9dc256),
    (0x22bf0f0, 0x58, 0x71173c256bf87d57),
    (0x235b8e0, 0x15, 0x10dc0da0252c7a16),
    (0x2a84130, 0x16, 0x0542e66c8c073edb),
    (0x58696b0, 0x5a, 0x5062efc20049f9a1),
    (0x5869570, 0xce, 0x7ce3fba2e37e8da2),
    (0x583f9b0, 0x3ea, 0x1759ed44e9ad3386),
    (0x76bfb0, 0x8, 0xc7154cd6625e15dd),
];
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> isize;
    fn GetCurrentThreadId() -> u32;
    fn GetLastError() -> u32;
    fn SetLastError(error: u32);
    fn ReadProcessMemory(
        process: isize,
        address: *const c_void,
        buffer: *mut c_void,
        size: usize,
        read: *mut usize,
    ) -> i32;
}
struct LastError(u32);
impl LastError {
    fn save() -> Self {
        Self(unsafe { GetLastError() })
    }
}
impl Drop for LastError {
    fn drop(&mut self) {
        unsafe { SetLastError(self.0) };
    }
}
#[derive(Clone, Copy)]
struct Image {
    base: usize,
    size: usize,
}
impl Image {
    fn at(self, rva: usize, len: usize) -> Option<usize> {
        (rva.checked_add(len)? <= self.size)
            .then(|| self.base.checked_add(rva))
            .flatten()
    }
    fn rva(self, address: usize) -> Option<usize> {
        let rva = address.checked_sub(self.base)?;
        (rva < self.size).then_some(rva)
    }
}
fn read(address: usize, len: usize) -> Option<Vec<u8>> {
    if address < 0x10000 || len > 0x10000 || address.checked_add(len).is_none() {
        return None;
    }
    let mut bytes = vec![0; len];
    let mut count = 0;
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const c_void,
            bytes.as_mut_ptr().cast(),
            len,
            &mut count,
        )
    };
    (ok != 0 && count == len).then_some(bytes)
}
fn word(b: &[u8], o: usize) -> Option<usize> {
    Some(usize::from_le_bytes(
        b.get(o..o.checked_add(8)?)?.try_into().ok()?,
    ))
}
fn dword(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        b.get(o..o.checked_add(4)?)?.try_into().ok()?,
    ))
}
fn short(b: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        b.get(o..o.checked_add(2)?)?.try_into().ok()?,
    ))
}
fn pointer(a: usize) -> Option<usize> {
    word(&read(a, 8)?, 0)
}
fn member(a: usize, o: usize) -> Option<usize> {
    pointer(a.checked_add(o)?)
}
fn byte(a: usize, o: usize) -> Option<u8> {
    Some(read(a.checked_add(o)?, 1)?[0])
}
fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325, |h, v| {
        (h ^ u64::from(*v)).wrapping_mul(0x100000001b3)
    })
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Delegate {
    address: usize,
    context: usize,
    function: usize,
}
fn delegate(address: usize) -> Option<Delegate> {
    let b = read(address, 16)?;
    Some(Delegate {
        address,
        context: word(&b, 0)?,
        function: word(&b, 8)?,
    })
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Handler {
    component: usize,
    kind: u8,
}
fn handlers(array: usize, count: u32) -> Option<Vec<Handler>> {
    if count as usize > MAX_HANDLERS {
        return None;
    }
    if count == 0 {
        return Some(Vec::new());
    }
    Some(
        read(array, count as usize * 16)?
            .chunks_exact(16)
            .map(|b| Handler {
                component: word(b, 0).unwrap(),
                kind: b[8],
            })
            .collect(),
    )
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RouteIdentity {
    pub owner: usize,
    pub screen: usize,
    pub screen_view: usize,
    pub state: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct Route {
    map: usize,
    map_table: usize,
    dispatch: Delegate,
    filter: Delegate,
    owner: usize,
    final_context: usize,
    final_function: usize,
    stack_array: usize,
    stack_count: u16,
    screen: usize,
    screen_view: usize,
    state_array: usize,
    state_count: u32,
    state: usize,
    first_array: usize,
    first_count: u32,
    second_array: usize,
    second_count: u32,
    first: Vec<Handler>,
    second: Vec<Handler>,
    navigation_array: usize,
    navigation_count: u32,
    navigation: Vec<Handler>,
}
fn capture_route(
    image: Image,
    map: usize,
    dispatch_address: usize,
    filter_address: usize,
) -> Option<Route> {
    let map_table = pointer(map)?;
    if !MAP_TABLES.contains(&image.rva(map_table)?) {
        return None;
    }
    let dispatch = delegate(dispatch_address)?;
    let filter = delegate(filter_address)?;
    if image.rva(dispatch.function) != Some(0x2a534a0)
        || image.rva(filter.function) != Some(0x2a24770)
    {
        return None;
    }
    let owner = pointer(dispatch.context)?;
    if pointer(filter.context) != Some(owner) {
        return None;
    }
    let b = read(owner, 0xb8)?;
    if b[0] & 2 == 0 {
        return None;
    }
    let final_context = word(&b, 0xa8)?;
    let final_function = word(&b, 0xb0)?;
    if image.rva(final_function) != Some(0x2a53c00)
        || pointer(final_context) != image.at(STACK_TABLE, 1)
    {
        return None;
    }
    let b = read(final_context, 0x18)?;
    let stack_array = word(&b, 8)?;
    let stack_count = short(&b, 0x10)?;
    let n = usize::from(stack_count);
    if n == 0 || n > MAX_STACK {
        return None;
    }
    let screen = pointer(stack_array.checked_add((n - 1) * 8)?)?;
    let screen_view = screen.checked_sub(0x1f8)?;
    if pointer(screen) != image.at(SCREEN_TABLE, 1)
        || pointer(screen_view) != image.at(SCREEN_VIEW_TABLE, 1)
        || member(screen, 0x10) != Some(screen_view)
        || image.at(SCREEN_TABLE + 0x20, 8).and_then(pointer) != image.at(0x583f9b0, 1)
    {
        return None;
    }
    let b = read(screen, 0x68)?;
    let state_count = dword(&b, 0x5c)?;
    let state_array = word(&b, 0x60)?;
    if state_count == 0 || state_count as usize > MAX_STACK {
        return None;
    }
    let state = pointer(state_array.checked_add((state_count as usize - 1) * 8)?)?;
    let b = read(state, 0x38)?;
    let first_array = word(&b, 0x20)?;
    let first_count = dword(&b, 0x1c)?;
    let second_array = word(&b, 0x10)?;
    let second_count = dword(&b, 0x0c)?;
    let navigation_array = word(&b, 0x30)?;
    let navigation_count = dword(&b, 0x2c)?;
    let navigation = navigation_handlers(navigation_array, navigation_count)?;
    Some(Route {
        map,
        map_table,
        dispatch,
        filter,
        owner,
        final_context,
        final_function,
        stack_array,
        stack_count,
        screen,
        screen_view,
        state_array,
        state_count,
        state,
        first_array,
        first_count,
        second_array,
        second_count,
        first: handlers(first_array, first_count)?,
        second: handlers(second_array, second_count)?,
        navigation_array,
        navigation_count,
        navigation,
    })
}

fn navigation_handlers(array: usize, count: u32) -> Option<Vec<Handler>> {
    if count as usize > MAX_HANDLERS {
        return None;
    }
    if count == 0 {
        return Some(Vec::new());
    }
    let b = read(array, count as usize * 8)?;
    let mut entries = Vec::new();
    for slot in b.chunks_exact(8) {
        let entry = pointer(word(slot, 0)?)?;
        // The slot points to a full tagged record; the first word is its component.
        let record = read(word(slot, 0)?, 16)?;
        if word(&record, 0) != Some(entry) {
            return None;
        }
        entries.push(Handler {
            component: entry,
            kind: record[8],
        });
    }
    Some(entries)
}
fn same_scope(a: &Route, b: &Route) -> bool {
    // Selected-row action handlers legitimately change during a focus callback.
    // The active screen, state and navigation roots must remain identical.
    a.map == b.map
        && a.map_table == b.map_table
        && a.dispatch == b.dispatch
        && a.filter == b.filter
        && a.owner == b.owner
        && a.final_context == b.final_context
        && a.final_function == b.final_function
        && a.stack_array == b.stack_array
        && a.stack_count == b.stack_count
        && a.screen == b.screen
        && a.screen_view == b.screen_view
        && a.state_array == b.state_array
        && a.state_count == b.state_count
        && a.state == b.state
        && a.navigation_array == b.navigation_array
        && a.navigation_count == b.navigation_count
        && a.navigation == b.navigation
}
fn navigation_roots(route: &Route) -> Vec<usize> {
    route
        .navigation
        .iter()
        .filter(|h| h.kind == 1)
        .map(|h| h.component)
        .collect()
}
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SelectionResult {
    pub target: usize,
    pub child_index: i32,
    pub item_index: i32,
    pub row: i32,
    pub column: i32,
}
impl SelectionResult {
    fn empty() -> Self {
        Self {
            target: 0,
            child_index: -1,
            item_index: -1,
            row: -1,
            column: -1,
        }
    }
    fn matches(self, t: usize) -> bool {
        self.target == t
            && t != 0
            && self.child_index >= 0
            && self.item_index >= -1
            && self.row >= -1
            && self.column >= -1
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FocusError {
    StaleRoute,
    UnverifiedOwnership,
    UnsupportedView,
    InvalidChild,
    InactiveController,
    NotSelectable,
    NativeResultMismatch,
    FocusNotRetained,
    NoAcceptProcessor,
    FilterRejected,
    AcceptTargetNotReady,
    PaneActivationUnverified,
    HitChanged,
    InputChanged,
}
pub(super) struct FocusApi {
    image: Image,
}
impl FocusApi {
    /// No hooks/object writes. Call before guest threads start.
    pub(super) fn validate(base: usize, size: usize) -> Result<Self, &'static str> {
        let _last = LastError::save();
        let image = Image { base, size };
        if base & 0xfff != 0 {
            return Err("frontend focus image alignment");
        }
        for &(rva, len, expected) in CODE {
            let b = image
                .at(rva, len)
                .and_then(|a| read(a, len))
                .ok_or("frontend focus unreadable code")?;
            if fnv(&b) != expected {
                return Err("frontend focus code mismatch");
            }
        }
        for &(table, indices, normalize) in &VIEW_CONTRACTS {
            if image.at(table + 0x2d0, 8).and_then(pointer) != image.at(indices, 1)
                || image.at(table + 0x350, 8).and_then(pointer) != image.at(normalize, 1)
            {
                return Err("frontend focus view mismatch");
            }
        }
        if image.at(ACCEPT_EVENT_TABLE, 8).and_then(pointer) != image.at(0x2a506a0, 1)
            || image.at(ACCEPT_EVENT_TABLE + 8, 8).and_then(pointer) != image.at(0x2a506d0, 1)
            || image.at(ACCEPT_EVENT_TABLE + 0x18, 8).and_then(pointer) != image.at(0xa7ef90, 1)
            || image
                .at(0x69697a0, 4)
                .and_then(|a| read(a, 4))
                .and_then(|b| dword(&b, 0))
                != Some(ACCEPT_TYPE)
        {
            return Err("frontend focus Accept mismatch");
        }
        Ok(Self { image })
    }
    /// Shallow identity for gesture invalidation only. An unverified map from
    /// another owner must not disarm the active UI's pointer state.
    pub(super) fn dispatch_owner(&self, dispatch_address: usize) -> Option<usize> {
        let _last = LastError::save();
        let dispatch = delegate(dispatch_address)?;
        if self.image.rva(dispatch.function) != Some(0x2a534a0) {
            return None;
        }
        let owner = pointer(dispatch.context)?;
        read(owner, 0xb8)?;
        Some(owner)
    }
    /// Safety: the delegates/objects are borrowed from the current map callback.
    /// Never retain this scope beyond it. No Rust/input-consumer locks held.
    pub(super) unsafe fn capture(
        &self,
        map: usize,
        dispatch: usize,
        filter: usize,
    ) -> Option<DispatchScope<'_>> {
        let _last = LastError::save();
        let route = capture_route(self.image, map, dispatch, filter)?;
        if capture_route(self.image, map, dispatch, filter).as_ref() != Some(&route) {
            return None;
        }
        Some(DispatchScope {
            api: self,
            route,
            thread: unsafe { GetCurrentThreadId() },
            _not_send: PhantomData,
        })
    }
}
pub(super) struct DispatchScope<'a> {
    api: &'a FocusApi,
    route: Route,
    thread: u32,
    _not_send: PhantomData<Rc<()>>,
}

impl<'a> DispatchScope<'a> {
    pub(super) fn identity(&self) -> RouteIdentity {
        RouteIdentity {
            owner: self.route.owner,
            screen: self.route.screen,
            screen_view: self.route.screen_view,
            state: self.route.state,
        }
    }
    fn refreshed(&self) -> Option<Route> {
        if unsafe { GetCurrentThreadId() } != self.thread {
            return None;
        }
        let route = capture_route(
            self.api.image,
            self.route.map,
            self.route.dispatch.address,
            self.route.filter.address,
        )?;
        same_scope(&self.route, &route).then_some(route)
    }
    pub(super) fn current(&self) -> bool {
        self.refreshed().is_some()
    }
    /// A mapped click must be consumed only by a map with this exact current
    /// activation source; several maps can share the same native screen.
    pub(super) fn has_accept_processor(&self) -> bool {
        let _last = LastError::save();
        self.current()
            && accept_processors(self.api.image, self.route.map).is_some_and(|p| p.len() == 1)
    }
    /// Bounded diagnostics; these are current navigation records, not an
    /// ownership inference for unknown component classes.
    pub(super) fn navigation_diagnostics(&self) -> Vec<(usize, usize, u8)> {
        let _last = LastError::save();
        self.refreshed()
            .map(|route| {
                route
                    .navigation
                    .into_iter()
                    .map(|h| {
                        (
                            h.component,
                            pointer(h.component)
                                .and_then(|p| self.api.image.rva(p))
                                .unwrap_or(usize::MAX),
                            h.kind,
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
    /// Safety: same no-lock native UI dispatch as focus(). The native helper
    /// can refresh its selection-path registry cache.
    pub(super) unsafe fn controller_is_active(&self, controller: usize) -> bool {
        let _last = LastError::save();
        let Some(route) = self.refreshed() else {
            return false;
        };
        if !controllers(self.api.image, &route).is_some_and(|cs| cs.contains(&controller))
            || !controller_parent_chain(self.api.image, &route, controller)
        {
            return false;
        }
        type Active = unsafe extern "win64" fn(usize, usize) -> u8;
        let active: Active =
            unsafe { std::mem::transmute(self.api.image.at(0x2a289d0, 1).unwrap()) };
        let result = unsafe { active(controller, controller) } == 1;
        result && self.current()
    }
    pub(super) fn root(&self) -> Option<usize> {
        let _last = LastError::save();
        if !self.current() {
            return None;
        }
        ancestor_chain(self.api.image, self.route.screen_view)?
            .last()
            .copied()
    }
    /// Exact current navigation roots, then reciprocal controller children.
    pub(super) fn controllers(&self) -> Vec<usize> {
        let _last = LastError::save();
        let Some(route) = self.refreshed() else {
            return Vec::new();
        };
        controllers(self.api.image, &route).unwrap_or_default()
    }
    pub(super) fn controller_view(&self, controller: usize) -> Option<usize> {
        let _last = LastError::save();
        let route = self.refreshed()?;
        if !controllers(self.api.image, &route)?.contains(&controller) {
            return None;
        }
        controller_view(self.api.image, &route, controller)
    }
    pub(super) fn direct_children(&self, controller: usize) -> Option<Vec<usize>> {
        let _last = LastError::save();
        let view = self.controller_view(controller)?;
        let (_, _, children) = children(view)?;
        self.current().then_some(children)
    }

    /// Safety: same current native UI dispatch, no Rust/input-consumer locks.
    /// The caller must prove an actual hit before calling and must recompute
    /// that same target's geometry in hit_current. Merely comparing coordinates
    /// is insufficient: native pane activation can restore/scroll its content.
    ///
    /// Activation precedes child focus. Native2a28a30 recursively selects the
    /// parent chain and then2a27fb0 restores a descendant's history/pending
    /// selection. Calling it after focus could overwrite the hovered target.
    pub(super) unsafe fn focus_in_pane<'s>(
        &'s self,
        controller: usize,
        root: usize,
        target: usize,
        input_current: impl Fn() -> bool,
        hit_current: impl Fn() -> bool,
    ) -> Result<FocusedTarget<'s, 'a>, FocusError> {
        let _last = LastError::save();
        let route = self.refreshed().ok_or(FocusError::StaleRoute)?;
        if !input_current() {
            return Err(FocusError::InputChanged);
        }
        let identity = inspect_target(self.api.image, &route, controller, root, target)
            .ok_or(FocusError::UnverifiedOwnership)?;
        if !hit_current() {
            return Err(FocusError::HitChanged);
        }
        self.recheck_target(identity, &input_current)?;
        if !unsafe { self.controller_is_active(controller) } {
            let links = pane_links(self.api.image, &route, controller)
                .ok_or(FocusError::PaneActivationUnverified)?;
            let first = *links.first().ok_or(FocusError::PaneActivationUnverified)?;
            // All ancestry and geometric proof is refreshed before the only
            // new guest endpoint. This method writes no guest fields itself.
            self.recheck_target(identity, &input_current)?;
            let before = self.refreshed().ok_or(FocusError::StaleRoute)?;
            if pane_links(self.api.image, &before, controller).as_deref() != Some(links.as_slice())
            {
                return Err(FocusError::PaneActivationUnverified);
            }
            if !input_current() {
                return Err(FocusError::InputChanged);
            }
            type Activate = unsafe extern "win64" fn(usize, usize);
            let activate: Activate =
                unsafe { std::mem::transmute(self.api.image.at(0x2a28a30, 1).unwrap()) };
            unsafe { activate(first.parent, first.child) };
            // Native callbacks can replace the screen. Never dereference the
            // old controller/target until scope identity is recaptured.
            self.recheck_target(identity, &input_current)?;
            let after = self.refreshed().ok_or(FocusError::StaleRoute)?;
            if pane_links(self.api.image, &after, controller).as_deref() != Some(links.as_slice())
                || !unsafe { self.controller_is_active(controller) }
            {
                return Err(FocusError::PaneActivationUnverified);
            }
            self.recheck_target(identity, &input_current)?;
            if !hit_current() {
                return Err(FocusError::HitChanged);
            }
            self.recheck_target(identity, &input_current)?;
        }
        unsafe { self.focus(controller, root, target, input_current) }
    }

    /// Safety: same native UI invocation; no locks held. The caller must have
    /// independently proved a current visible geometric hit on this exact child.
    pub(super) unsafe fn focus<'s>(
        &'s self,
        controller: usize,
        root: usize,
        target: usize,
        input_current: impl Fn() -> bool,
    ) -> Result<FocusedTarget<'s, 'a>, FocusError> {
        let _last = LastError::save();
        let route = self.refreshed().ok_or(FocusError::StaleRoute)?;
        if !input_current() {
            return Err(FocusError::InputChanged);
        }
        let identity = inspect_target(self.api.image, &route, controller, root, target)
            .ok_or(FocusError::UnverifiedOwnership)?;
        type Active = unsafe extern "win64" fn(usize, usize) -> u8;
        let active: Active =
            unsafe { std::mem::transmute(self.api.image.at(0x2a289d0, 1).unwrap()) };
        if unsafe { active(controller, controller) } != 1 {
            return Err(FocusError::InactiveController);
        }
        self.recheck_target(identity, &input_current)?;
        type Selectable = unsafe extern "win64" fn(usize) -> u8;
        let selectable: Selectable =
            unsafe { std::mem::transmute(self.api.image.at(0xc80b90, 1).unwrap()) };
        if unsafe { selectable(target) } != 1 {
            return Err(FocusError::NotSelectable);
        }
        self.recheck_target(identity, &input_current)?;
        let mut result = SelectionResult::empty();
        type Select =
            unsafe extern "win64" fn(usize, *mut SelectionResult, i32) -> *mut SelectionResult;
        let select: Select =
            unsafe { std::mem::transmute(self.api.image.at(0x2a2d630, 1).unwrap()) };
        let returned = unsafe { select(identity.view, &mut result, identity.child_index as i32) };
        if returned != &mut result as *mut SelectionResult || !result.matches(target) {
            return Err(FocusError::NativeResultMismatch);
        }
        self.recheck_target(identity, &input_current)?;
        type Focus = unsafe extern "win64" fn(usize, *const SelectionResult, u32);
        let focus: Focus = unsafe { std::mem::transmute(self.api.image.at(0x2a28820, 1).unwrap()) };
        unsafe { focus(controller, &result, 0) };
        // Focus emits native selection callbacks; the screen can disappear here.
        self.recheck_target(identity, &input_current)?;
        if !unsafe { selected_target(self.api.image, identity, result) } {
            return Err(FocusError::FocusNotRetained);
        }
        self.recheck_target(identity, &input_current)?;
        Ok(FocusedTarget {
            scope: self,
            identity,
            selection: result,
        })
    }
    fn recheck_target(
        &self,
        identity: TargetIdentity,
        input_current: &impl Fn() -> bool,
    ) -> Result<(), FocusError> {
        let route = self.refreshed().ok_or(FocusError::StaleRoute)?;
        if !input_current() {
            return Err(FocusError::InputChanged);
        }
        if inspect_target(
            self.api.image,
            &route,
            identity.controller,
            identity.root,
            identity.target,
        ) != Some(identity)
        {
            return Err(FocusError::UnverifiedOwnership);
        }
        Ok(())
    }
}
fn ancestor_chain(image: Image, mut view: usize) -> Option<Vec<usize>> {
    let mut result = Vec::new();
    for _ in 0..MAX_PARENTS {
        if result.contains(&view) {
            return None;
        }
        let b = read(view, 0x178)?;
        image.rva(word(&b, 0)?)?;
        if dword(&b, 0x148)? & 0xc00 != 0 {
            return None;
        }
        result.push(view);
        let parent = word(&b, 0x70)?;
        if parent == 0 {
            return (word(&b, 0) == image.at(ROOT_TABLE, 1)).then_some(result);
        }
        view = parent;
    }
    None
}
fn behavior_contains(collection: usize, component: usize) -> Option<bool> {
    let b = read(collection, 0x18)?;
    let count = usize::from(short(&b, 8)?);
    if count > 256 {
        return None;
    }
    if count == 0 {
        return Some(false);
    }
    let data = read(word(&b, 0)?, count * 8)?;
    Some(
        data.chunks_exact(8)
            .filter(|p| word(p, 0) == Some(component))
            .count()
            == 1,
    )
}
fn controller_view(image: Image, route: &Route, controller: usize) -> Option<usize> {
    if pointer(controller) != image.at(NAVIGATION_TABLE, 1) || byte(controller, 0x3c) != Some(1) {
        return None;
    }
    let owner = member(controller, 0x30)?;
    let view = member(owner, 0x10)?;
    if member(view, 0x78) != Some(owner) || !behavior_contains(owner, controller)? {
        return None;
    }
    let chain = ancestor_chain(image, view)?;
    chain.contains(&route.screen_view).then_some(view)
}
fn controller_children(image: Image, controller: usize) -> Option<Vec<usize>> {
    let b = read(controller, 0x70)?;
    if word(&b, 0) != image.at(NAVIGATION_TABLE, 1) {
        return None;
    }
    let count = usize::from(short(&b, 0x60)?);
    if count > MAX_CONTROLLERS {
        return None;
    }
    if count == 0 {
        return Some(Vec::new());
    }
    let data = read(word(&b, 0x58)?, count * 8)?;
    let result: Vec<_> = data.chunks_exact(8).map(|b| word(b, 0).unwrap()).collect();
    if result
        .iter()
        .enumerate()
        .any(|(i, p)| *p == 0 || result[..i].contains(p))
    {
        return None;
    }
    Some(result)
}
fn controllers(image: Image, route: &Route) -> Option<Vec<usize>> {
    let roots = navigation_roots(route);
    let mut pending: Vec<_> = roots.iter().map(|p| (*p, None, 0usize)).collect();
    let mut seen = Vec::new();
    let mut result = Vec::new();
    while let Some((c, parent, depth)) = pending.pop() {
        if seen.len() >= MAX_CONTROLLERS || depth >= MAX_PARENTS {
            return None;
        }
        if seen.contains(&c) {
            continue;
        }
        seen.push(c);
        if pointer(c) != image.at(NAVIGATION_TABLE, 1) {
            continue;
        }
        if let Some(p) = parent {
            if member(c, 0x68) != Some(p) {
                return None;
            }
        }
        if controller_view(image, route, c).is_none() {
            continue;
        }
        result.push(c);
        for child in controller_children(image, c)?.into_iter().rev() {
            pending.push((child, Some(c), depth + 1));
        }
    }
    Some(result)
}
fn children(view: usize) -> Option<(usize, u32, Vec<usize>)> {
    let b = read(view, 0x178)?;
    let count = dword(&b, 0x16c)?;
    if count == 0 || count as usize > MAX_CHILDREN {
        return None;
    }
    let array = word(&b, 0x170)?;
    let data = read(array, count as usize * 8)?;
    let result = data.chunks_exact(8).map(|p| word(p, 0).unwrap()).collect();
    Some((array, count, result))
}
fn view_contract(image: Image, view: usize) -> Option<usize> {
    let table = pointer(view)?;
    let rva = image.rva(table)?;
    let (_, indices, normalize) = VIEW_CONTRACTS.iter().find(|(t, _, _)| *t == rva)?;
    if member(table, 0x2d0) != image.at(*indices, 1)
        || member(table, 0x350) != image.at(*normalize, 1)
    {
        return None;
    }
    Some(table)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TargetIdentity {
    controller: usize,
    controller_owner: usize,
    view: usize,
    view_table: usize,
    root: usize,
    registry: usize,
    target: usize,
    target_table: usize,
    child_array: usize,
    child_count: u32,
    child_index: usize,
}
fn controller_parent_chain(image: Image, route: &Route, controller: usize) -> bool {
    let mut c = controller;
    let mut parents = Vec::new();
    for _ in 0..MAX_PARENTS {
        if parents.contains(&c) || controller_view(image, route, c).is_none() {
            return false;
        }
        parents.push(c);
        let Some(parent) = member(c, 0x68) else {
            return false;
        };
        if parent == 0 {
            return true;
        }
        if !controller_children(image, parent).is_some_and(|children| children.contains(&c)) {
            return false;
        }
        c = parent;
    }
    false
}
fn inspect_target(
    image: Image,
    route: &Route,
    controller: usize,
    root: usize,
    target: usize,
) -> Option<TargetIdentity> {
    if !controllers(image, route)?.contains(&controller) {
        return None;
    }
    let view = controller_view(image, route, controller)?;
    let controller_owner = member(controller, 0x30)?;
    let chain = ancestor_chain(image, view)?;
    if chain.last() != Some(&root) {
        return None;
    }
    let target_chain = ancestor_chain(image, target)?;
    if target_chain.last() != Some(&root) || member(target, 0x70) != Some(view) {
        return None;
    }
    if pointer(root) != image.at(ROOT_TABLE, 1)
        || image.at(ROOT_TABLE + 0x1b0, 8).and_then(pointer) != image.at(0x76bfb0, 1)
    {
        return None;
    }
    let registry = member(root, 0x1e8)?;
    if registry == 0 {
        return None;
    }
    let view_table = view_contract(image, view)?;
    let target_table = view_contract(image, target)?;
    if byte(view, 0x153) != Some(1)
        || byte(view, 0x155) != Some(1)
        || byte(target, 0x153) != Some(1)
        || byte(target, 0x155) != Some(1)
    {
        return None;
    }
    let (child_array, child_count, child_list) = children(view)?;
    let mut indices = child_list.iter().enumerate().filter(|(_, p)| **p == target);
    let child_index = indices.next()?.0;
    if indices.next().is_some() {
        return None;
    }
    // Native active-path traversal may follow parent controllers. Verify every
    // such link and reciprocal child membership before calling that helper.
    if !controller_parent_chain(image, route, controller) {
        return None;
    }
    Some(TargetIdentity {
        controller,
        controller_owner,
        view,
        view_table,
        root,
        registry,
        target,
        target_table,
        child_array,
        child_count,
        child_index,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PaneLink {
    parent: usize,
    child: usize,
    parent_view: usize,
    child_view: usize,
    selected_view: usize,
    parent_table: usize,
    parent_children: usize,
    parent_count: u32,
    controller_children: usize,
    controller_count: u16,
}
/// The verified +2c8 predicate is pointer equality. Native2a28a30 therefore
/// climbs from the child controller's view to the direct child of parent_view.
fn pane_selected_view(chain: &[usize], parent_view: usize) -> Option<usize> {
    let index = chain.iter().position(|v| *v == parent_view)?;
    index.checked_sub(1).and_then(|i| chain.get(i)).copied()
}
fn pane_links(image: Image, route: &Route, controller: usize) -> Option<Vec<PaneLink>> {
    let owned = controllers(image, route)?;
    let roots = navigation_roots(route);
    let mut child = controller;
    let mut seen = Vec::new();
    let mut links = Vec::new();
    for _ in 0..MAX_PARENTS {
        if seen.contains(&child) || !owned.contains(&child) {
            return None;
        }
        seen.push(child);
        let parent = member(child, 0x68)?;
        if parent == 0 {
            return roots.contains(&child).then_some(links);
        }
        if !owned.contains(&parent) || !controller_children(image, parent)?.contains(&child) {
            return None;
        }
        let parent_view = controller_view(image, route, parent)?;
        let child_view = controller_view(image, route, child)?;
        let parent_table = view_contract(image, parent_view)?;
        view_contract(image, child_view)?;
        // Both vslots are called by2a28a30/2a28b90. Supported view families
        // use the exact pointer-equality ancestor predicate and a no-op hook.
        if member(parent_table, 0x2c8) != image.at(0x23179f0, 1)
            || member(parent_table, 0x2b8) != image.at(0x4380, 1)
        {
            return None;
        }
        let chain = ancestor_chain(image, child_view)?;
        let selected_view = pane_selected_view(&chain, parent_view)?;
        view_contract(image, selected_view)?;
        let (parent_children, parent_count, children) = children(parent_view)?;
        if children.iter().filter(|p| **p == selected_view).count() != 1
            || member(selected_view, 0x70) != Some(parent_view)
        {
            return None;
        }
        let b = read(parent, 0x68)?;
        links.push(PaneLink {
            parent,
            child,
            parent_view,
            child_view,
            selected_view,
            parent_table,
            parent_children,
            parent_count,
            controller_children: word(&b, 0x58)?,
            controller_count: short(&b, 0x60)?,
        });
        child = parent;
    }
    None
}

unsafe fn selected_target(image: Image, identity: TargetIdentity, result: SelectionResult) -> bool {
    let Some(b) = read(identity.controller, 0x1a0) else {
        return false;
    };
    if b[0x19d] != 1
        || dword(&b, 0x148).map(|v| v as i32) != Some(result.child_index)
        || dword(&b, 0x14c).map(|v| v as i32) != Some(result.item_index)
        || dword(&b, 0x190).map(|v| v as i32) != Some(result.row)
        || dword(&b, 0x194).map(|v| v as i32) != Some(result.column)
    {
        return false;
    }
    let Some(path) = word(&b, 0x70) else {
        return false;
    };
    let Some(count) = word(&b, 0x78) else {
        return false;
    };
    if count == 0 || count > MAX_PARENTS || read(path, count * 4).is_none() {
        return false;
    }
    type Resolve = unsafe extern "win64" fn(usize, usize, usize) -> usize;
    let resolve: Resolve = unsafe { std::mem::transmute(image.at(0x1a3f1e0, 1).unwrap()) };
    // Existing resolver may populate its own registry cache; same UI thread only.
    unsafe { resolve(path, count, identity.registry) == identity.target }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AcceptProcessor {
    processor: usize,
    event: usize,
    filter_mode: u8,
}
fn accept_processors(image: Image, map: usize) -> Option<Vec<AcceptProcessor>> {
    let b = read(map, 0x98)?;
    if !MAP_TABLES.contains(&image.rva(word(&b, 0)?)?) {
        return None;
    }
    let count = usize::from(short(&b, 0x90)?);
    if count > 32 {
        return None;
    }
    let priorities = if count == 0 {
        Vec::new()
    } else {
        read(word(&b, 0x88)?, count * 8)?
    };
    let mut pending = Vec::new();
    for p in priorities.chunks_exact(8) {
        let b = read(word(p, 0)?, 16)?;
        let n = dword(&b, 4)? as usize;
        if n > MAX_PROCESSORS {
            return None;
        }
        if n == 0 {
            continue;
        }
        let entries = read(word(&b, 8)?, n * 16)?;
        for e in entries.chunks_exact(16) {
            pending.push((word(e, 0)?, 0usize));
        }
    }
    let mut seen = Vec::new();
    let mut matches = Vec::new();
    while let Some((p, depth)) = pending.pop() {
        if seen.contains(&p) {
            continue;
        }
        if seen.len() >= MAX_PROCESSORS || depth > 3 {
            return None;
        }
        seen.push(p);
        let b = read(p, 0x38)?;
        let table = image.rva(word(&b, 0)?)?;
        if table == BUTTON_TABLE
            && dword(&b, 0x20) == Some(396)
            && dword(&b, 0x18) == Some(1)
            && b[0x24] == 0
        {
            let event = word(&b, 8)?;
            if pointer(event) != image.at(ACCEPT_EVENT_TABLE, 1) {
                return None;
            }
            matches.push(AcceptProcessor {
                processor: p,
                event,
                filter_mode: b[0x24],
            });
        } else if table == COMPOSITE_TABLE {
            let n = usize::from(short(&b, 0x30)?);
            if n > MAX_PROCESSORS {
                return None;
            }
            if n == 0 {
                continue;
            }
            let entries = read(word(&b, 0x28)?, n * 8)?;
            for e in entries.chunks_exact(8) {
                pending.push((word(e, 0)?, depth + 1));
            }
        }
    }
    Some(matches)
}
fn filter_readable(owner: usize) -> bool {
    let Some(b) = read(owner, 0x18) else {
        return false;
    };
    let Some(n) = short(&b, 0x10).map(usize::from) else {
        return false;
    };
    if n == 0 || n > MAX_STACK {
        return false;
    }
    let Some(array) = word(&b, 8) else {
        return false;
    };
    let Some(entry) = array.checked_add((n - 1) * 24).and_then(|p| read(p, 24)) else {
        return false;
    };
    let Some(n) = short(&entry, 0x10).map(usize::from) else {
        return false;
    };
    if n == 0 || n > MAX_HANDLERS {
        return false;
    }
    let Some(list) = word(&entry, 8).and_then(|p| read(p, n * 8)) else {
        return false;
    };
    list.chunks_exact(8)
        .all(|p| word(p, 0).and_then(|p| read(p, 0x11)).is_some())
}

/// The title broadcasts first-list handlers before considering its fallback
/// lists (22bf000/22bee30). A selected path alone is therefore insufficient:
/// native selection notifications must already have installed handlers for the
/// new target. Unknown/common fallback handlers are not invoked speculatively.
fn accept_handlers_target(image: Image, route: &Route, target: usize) -> bool {
    let Some(input_base) = image
        .at(0x6969740, 4)
        .and_then(|p| read(p, 4))
        .and_then(|b| dword(&b, 0))
    else {
        return false;
    };
    let Some(event_base) = image
        .at(0x6969720, 4)
        .and_then(|p| read(p, 4))
        .and_then(|b| dword(&b, 0))
    else {
        return false;
    };
    let supported = [ACCEPT_TYPE, input_base, event_base, 0xcb2767c5];
    let mut target_handlers = 0;
    for handler in &route.first {
        let Some(b) = read(handler.component, 0xb0) else {
            return false;
        };
        if !matches!(b[0x3c], 0 | 1) {
            return false;
        }
        let Some(table) = word(&b, 0).and_then(|p| image.rva(p)) else {
            return false;
        };
        let (callback, disabled) = match table {
            0x61bed90 => (0x232c680, 0x232c8e0),
            0x61bea00 => (0x2331730, 0x2331a60),
            _ => return false,
        };
        if handler.kind != 0
            || image.at(table + 0xa8, 8).and_then(pointer) != image.at(callback, 1)
            || image.at(table + 0xb0, 8).and_then(pointer) != image.at(disabled, 1)
        {
            return false;
        }
        let Some(configured) = dword(&b, 0x98) else {
            return false;
        };
        if !supported.contains(&configured) {
            continue;
        }
        // Disabled variants can emit native notifications. Never broadcast a
        // matching Accept to them, even if another enabled handler is valid.
        if b[0x3c] == 0 {
            return false;
        }
        let Some(owner) = word(&b, 0x30) else {
            return false;
        };
        let Some(view) = member(owner, 0x10) else {
            return false;
        };
        if member(view, 0x78) != Some(owner)
            || behavior_contains(owner, handler.component) != Some(true)
        {
            return false;
        }
        let Some(chain) = ancestor_chain(image, view) else {
            return false;
        };
        if !chain.contains(&target) || !chain.contains(&route.screen_view) {
            return false;
        }
        target_handlers += 1;
    }
    target_handlers > 0
}

pub(super) struct FocusedTarget<'s, 'a> {
    scope: &'s DispatchScope<'a>,
    identity: TargetIdentity,
    selection: SelectionResult,
}
impl FocusedTarget<'_, '_> {
    pub(super) fn target(&self) -> usize {
        self.identity.target
    }
    /// Consumes the receipt so a caller cannot dispatch the same click twice.
    /// Safety: the same map invocation and freshly revalidated pointer hit.
    pub(super) unsafe fn activate_accept(
        self,
        input_current: impl Fn() -> bool,
    ) -> Result<(), FocusError> {
        let _last = LastError::save();
        let scope = self.scope;
        let image = scope.api.image;
        scope.recheck_target(self.identity, &input_current)?;
        if !unsafe { selected_target(image, self.identity, self.selection) } {
            return Err(FocusError::FocusNotRetained);
        }
        scope.recheck_target(self.identity, &input_current)?;
        let matches =
            accept_processors(image, scope.route.map).ok_or(FocusError::NoAcceptProcessor)?;
        if matches.len() != 1 {
            return Err(FocusError::NoAcceptProcessor);
        }
        let accept = matches[0];
        let route = scope.refreshed().ok_or(FocusError::StaleRoute)?;
        if !filter_readable(route.owner) {
            return Err(FocusError::FilterRejected);
        }
        type Filter = unsafe extern "win64" fn(usize, *const u32, u8) -> u8;
        let filter: Filter = unsafe { std::mem::transmute(route.filter.function) };
        if unsafe { filter(route.filter.context, &ACCEPT_TYPE, accept.filter_mode) } != 1 {
            return Err(FocusError::FilterRejected);
        }
        scope.recheck_target(self.identity, &input_current)?;
        if accept_processors(image, scope.route.map).as_deref() != Some(&[accept]) {
            return Err(FocusError::NoAcceptProcessor);
        }
        if !unsafe { selected_target(image, self.identity, self.selection) } {
            return Err(FocusError::FocusNotRetained);
        }
        scope.recheck_target(self.identity, &input_current)?;
        let route = scope.refreshed().ok_or(FocusError::StaleRoute)?;
        if !accept_handlers_target(image, &route, self.identity.target) {
            return Err(FocusError::AcceptTargetNotReady);
        }
        if !input_current() {
            return Err(FocusError::InputChanged);
        }
        type Dispatch = unsafe extern "win64" fn(usize, usize);
        let dispatch: Dispatch = unsafe { std::mem::transmute(route.dispatch.function) };
        unsafe { dispatch(route.dispatch.context, accept.event) };
        // No guest pointer read follows: the native action may destroy the screen.
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selection_result_matches_native_24_byte_abi() {
        assert_eq!(std::mem::size_of::<SelectionResult>(), 24);
        assert_eq!(std::mem::offset_of!(SelectionResult, target), 0);
        assert_eq!(std::mem::offset_of!(SelectionResult, child_index), 8);
        assert_eq!(std::mem::offset_of!(SelectionResult, item_index), 12);
        assert_eq!(std::mem::offset_of!(SelectionResult, row), 16);
        assert_eq!(std::mem::offset_of!(SelectionResult, column), 20);
    }
    #[test]
    fn invalid_or_different_native_target_cannot_authorize_accept() {
        let r = SelectionResult {
            target: 0x10000,
            child_index: 4,
            item_index: 4,
            row: 4,
            column: -1,
        };
        assert!(r.matches(0x10000));
        assert!(!r.matches(0x10008));
        assert!(
            !SelectionResult {
                child_index: -1,
                ..r
            }
            .matches(0x10000)
        );
        assert!(!SelectionResult { column: -2, ..r }.matches(0x10000));
        assert!(!SelectionResult::empty().matches(0));
    }
    #[test]
    fn pointer_reads_reject_low_and_wrapping_addresses() {
        assert!(read(0, 8).is_none());
        assert!(read(usize::MAX - 1, 8).is_none());
        assert!(read(0x10000, 0x10001).is_none());
    }
    #[test]
    fn image_range_arithmetic_is_checked() {
        let image = Image {
            base: 0x140000000,
            size: 0x1000,
        };
        assert_eq!(image.at(0xff8, 8), Some(0x140000ff8));
        assert_eq!(image.at(0xff9, 8), None);
        assert_eq!(image.at(usize::MAX, 2), None);
        assert_eq!(image.rva(0x13fffffff), None);
    }
    #[test]
    fn native_pause_container_contract_is_explicit() {
        assert!(VIEW_CONTRACTS.contains(&(0x631ad00, 0x2a3d5c0, 0x2a3b570)));
        assert!(VIEW_CONTRACTS.contains(&(0x6310470, 0x2a2d1a0, 0x4380)));
        assert!(!VIEW_CONTRACTS.iter().any(|(v, _, _)| *v == 0x631c2d0));
    }
    fn route_fixture() -> Route {
        let d = Delegate {
            address: 1,
            context: 2,
            function: 3,
        };
        Route {
            map: 10,
            map_table: 11,
            dispatch: d,
            filter: d,
            owner: 12,
            final_context: 13,
            final_function: 14,
            stack_array: 15,
            stack_count: 1,
            screen: 16,
            screen_view: 17,
            state_array: 18,
            state_count: 1,
            state: 19,
            first_array: 20,
            first_count: 1,
            second_array: 21,
            second_count: 1,
            first: vec![Handler {
                component: 22,
                kind: 0,
            }],
            second: vec![Handler {
                component: 23,
                kind: 0,
            }],
            navigation_array: 24,
            navigation_count: 1,
            navigation: vec![Handler {
                component: 25,
                kind: 1,
            }],
        }
    }
    #[test]
    fn selected_row_callbacks_may_update_actions_without_changing_screen_scope() {
        let before = route_fixture();
        let mut after = before.clone();
        after.first_array = 30;
        after.first[0].component = 31;
        after.second_array = 32;
        after.second.push(Handler {
            component: 33,
            kind: 0,
        });
        after.second_count = 2;
        assert!(same_scope(&before, &after));
        after.state = 34;
        assert!(!same_scope(&before, &after));
    }
    #[test]
    fn modal_or_navigation_owner_change_invalidates_old_focus_receipt() {
        let before = route_fixture();
        for change in 0..4 {
            let mut after = before.clone();
            match change {
                0 => after.screen += 1,
                1 => after.stack_count += 1,
                2 => after.navigation[0].component += 1,
                _ => after.owner += 1,
            }
            assert!(!same_scope(&before, &after));
        }
    }
    #[test]
    fn only_navigation_tag_one_can_supply_root_controllers() {
        let mut route = route_fixture();
        route.navigation.extend([
            Handler {
                component: 40,
                kind: 0,
            },
            Handler {
                component: 41,
                kind: 2,
            },
            Handler {
                component: 42,
                kind: 1,
            },
        ]);
        assert_eq!(navigation_roots(&route), vec![25, 42]);
    }
    #[test]
    fn pane_activation_uses_direct_layout_child_without_guessing_indices() {
        assert_eq!(pane_selected_view(&[100, 200, 300, 400], 300), Some(200));
        assert_eq!(pane_selected_view(&[100, 200, 300, 400], 200), Some(100));
        assert_eq!(pane_selected_view(&[100, 200, 300, 400], 100), None);
        assert_eq!(pane_selected_view(&[100, 200, 300, 400], 999), None);
    }
    #[test]
    fn pane_link_identity_detects_reparent_or_layout_replacement() {
        let a = PaneLink {
            parent: 1,
            child: 2,
            parent_view: 3,
            child_view: 4,
            selected_view: 5,
            parent_table: 6,
            parent_children: 7,
            parent_count: 8,
            controller_children: 9,
            controller_count: 10,
        };
        assert_ne!(a, PaneLink { parent: 11, ..a });
        assert_ne!(
            a,
            PaneLink {
                selected_view: 12,
                ..a
            }
        );
        assert_ne!(
            a,
            PaneLink {
                parent_children: 13,
                ..a
            }
        );
    }
}
