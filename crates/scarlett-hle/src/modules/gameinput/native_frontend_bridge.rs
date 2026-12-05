//! Native frontend mouse routing, limited to the current verified UI dispatch.
//! The native map processor runs first. This bridge then resolves the active
//! screen's navigation controllers, hit-tests real view geometry and uses the
//! title's own selection/Accept path. It never sends a generic gamepad A press.
use super::super::native_input;
#[path = "native_frontend_focus.rs"]
mod focus;
#[path = "native_frontend_geometry.rs"]
mod geometry;
#[path = "native_frontend_pointer.rs"]
mod pointer;

use focus::FocusApi;
use geometry::{GeometryApi, Point};
use native_input::FrontendPointer;
use pointer::{Route, State};
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

struct Context {
    focus: FocusApi,
    geometry: GeometryApi,
}
static CONTEXT: OnceLock<Context> = OnceLock::new();
static POINTER: OnceLock<Mutex<State>> = OnceLock::new();
static BUSY: AtomicBool = AtomicBool::new(false);
static TRACE_COUNT: AtomicUsize = AtomicUsize::new(0);
static DECLINED_COUNT: AtomicUsize = AtomicUsize::new(0);

fn state() -> std::sync::MutexGuard<'static, State> {
    POINTER
        .get_or_init(|| Mutex::new(State::default()))
        .lock()
        .unwrap_or_else(|error| error.into_inner())
}
fn current(pointer: FrontendPointer) -> bool {
    native_input::frontend_pointer_snapshot() == Some(pointer)
}
fn trace() -> bool {
    TRACE_COUNT.fetch_add(1, Ordering::Relaxed) < 96
}
fn declined() -> bool {
    DECLINED_COUNT.fetch_add(1, Ordering::Relaxed) < 16
}

/// Validate immutable native contracts before the parent installs its hooks.
pub(super) fn configure(base: usize, size: usize) -> Result<(), &'static str> {
    let focus = FocusApi::validate(base, size)?;
    let geometry =
        GeometryApi::new(base, size).ok_or("native frontend geometry validation failed")?;
    CONTEXT
        .set(Context { focus, geometry })
        .map_err(|_| "native frontend bridge already configured")?;
    Ok(())
}

/// # Safety
/// The caller is the current native input-map dispatch hook. All three borrowed
/// pointers are valid on that native call stack. No Rust lock may span a guest
/// callback, and a reentrant callback must continue through the original map.
pub(super) unsafe fn process(map: usize, dispatch: usize, filter: usize) -> bool {
    let Some(context) = CONTEXT.get() else {
        return false;
    };
    if BUSY.swap(true, Ordering::AcqRel) {
        return false;
    }
    struct Busy;
    impl Drop for Busy {
        fn drop(&mut self) {
            BUSY.store(false, Ordering::Release);
        }
    }
    let _busy = Busy;
    let Some(input) = native_input::frontend_pointer_snapshot() else {
        state().invalidate();
        return false;
    };
    let Some(scope) = (unsafe { context.focus.capture(map, dispatch, filter) }) else {
        if let Some(owner) = context.focus.dispatch_owner(dispatch) {
            state().invalidate_owner(owner);
        }
        if declined() {
            tracing::info!(
                map = format_args!("{map:#x}"),
                "native PC frontend declined an unverified dispatch scope"
            );
        }
        return false;
    };
    let identity = scope.identity();
    let Some(root) = scope.root() else {
        state().invalidate_owner(identity.owner);
        if declined() {
            tracing::info!(
                screen = format_args!("{:#x}", identity.screen),
                "native PC frontend has no verified root"
            );
        }
        return false;
    };
    // Multiple maps can share a screen. Select the map with the verified Accept
    // processor before consuming this screen's pointer decision.
    if !scope.has_accept_processor() {
        return false;
    }
    // The state update consumes a press before any hit test. Blank, disabled or
    // clipped targets therefore cannot replay that press on a later frame.
    let decision = {
        state().advance(
            input,
            Route {
                owner: identity.owner,
                screen: identity.screen,
                state: identity.state,
                root,
            },
        )
    };
    if !decision.hover && !decision.press {
        return false;
    }
    let Some(point) = (unsafe {
        context
            .geometry
            .map_point(identity.screen_view, root, Point(input.x, input.y))
    }) else {
        if trace() {
            tracing::info!(
                x = input.x,
                y = input.y,
                press = decision.press,
                screen = format_args!("{:#x}", identity.screen),
                root = format_args!("{root:#x}"),
                "native PC frontend declined the viewport mapping"
            );
        }
        return false;
    };
    let controllers = scope.controllers();
    let mut examined = 0;
    let mut hit = None;
    // Native controller enumeration is parent before child. Prefer the deepest
    // visible hit; focus_in_pane activates its verified parent selection path.
    'controllers: for controller in controllers.iter().copied().rev() {
        let Some(children) = scope.direct_children(controller) else {
            continue;
        };
        for target in children.into_iter().rev() {
            examined += 1;
            if examined > 256 {
                break 'controllers;
            }
            if unsafe { context.geometry.hit_test_view(target, root, point) }.is_some() {
                hit = Some((controller, target));
                break 'controllers;
            }
        }
    }
    let Some((controller, target)) = hit else {
        if trace() {
            tracing::info!(x = input.x, y = input.y, press = decision.press,
                controllers = controllers.len(), examined,
                navigation = ?scope.navigation_diagnostics(),
                screen = format_args!("{:#x}", identity.screen),
                "native PC frontend point has no eligible target");
        }
        return false;
    };
    if !current(input) {
        return false;
    }
    let hit_current = || {
        if !current(input) {
            return false;
        }
        // Pane activation may scroll or relayout the UI. Recompute the viewport
        // mapping and the exact target hit instead of reusing the earlier point.
        unsafe {
            context
                .geometry
                .map_point(identity.screen_view, root, Point(input.x, input.y))
                .is_some_and(|fresh_point| {
                    context
                        .geometry
                        .hit_test_view(target, root, fresh_point)
                        .is_some()
                })
        }
    };
    let focused = match unsafe {
        scope.focus_in_pane(controller, root, target, || current(input), hit_current)
    } {
        Ok(receipt) => receipt,
        Err(error) => {
            if trace() {
                tracing::info!(
                    ?error,
                    x = input.x,
                    y = input.y,
                    controller = format_args!("{controller:#x}"),
                    target = format_args!("{target:#x}"),
                    "native PC frontend focus declined"
                );
            }
            return false;
        }
    };
    if !decision.press {
        if trace() {
            tracing::info!(
                x = input.x,
                y = input.y,
                controller = format_args!("{controller:#x}"),
                target = format_args!("{target:#x}"),
                "native PC frontend hover selected target"
            );
        }
        return false;
    }
    match unsafe { focused.activate_accept(|| current(input)) } {
        Ok(()) => {
            if trace() {
                tracing::info!(
                    x = input.x,
                    y = input.y,
                    controller = format_args!("{controller:#x}"),
                    target = format_args!("{target:#x}"),
                    "native PC frontend clicked hovered target"
                );
            }
            true
        }
        Err(error) => {
            if trace() {
                tracing::info!(
                    ?error,
                    x = input.x,
                    y = input.y,
                    controller = format_args!("{controller:#x}"),
                    target = format_args!("{target:#x}"),
                    "native PC frontend click declined"
                );
            }
            false
        }
    }
}
