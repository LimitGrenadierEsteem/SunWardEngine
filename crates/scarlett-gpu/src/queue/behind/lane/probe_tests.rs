use super::*;
#[derive(Clone, Copy)]
enum Item {
    Blocked,
    Ready,
    Show,
    Folded,
}
impl Work for Item {
    type Ask = bool;
    fn ask(&self) -> Option<bool> {
        match self {
            Self::Blocked | Self::Folded => Some(false),
            _ => None,
        }
    }
    fn met(a: &bool) -> bool {
        *a
    }
    fn shows(&self) -> bool {
        matches!(self, Self::Show)
    }
    fn runs(&self) -> bool {
        matches!(self, Self::Ready | Self::Folded)
    }
    fn folded(&self) -> bool {
        matches!(self, Self::Folded)
    }
    fn go(self, _: bool) {}
}
#[test]
fn run_waiter_is_released_by_a_completed_run() {
    let lane = std::sync::Arc::new(Lane::new());
    lane.push(1, [Item::Ready]);
    let (send, receive) = std::sync::mpsc::channel();
    let other = lane.clone();
    let waiter = std::thread::spawn(move || {
        other.wait_runs(0);
        send.send(()).unwrap();
    });
    lane.look(1);
    receive.recv_timeout(Duration::from_secs(2)).unwrap();
    waiter.join().unwrap();
    assert_eq!(lane.lock().runs, 0);
}

#[test]
fn blocked_run_waiter_is_released_by_a_completed_scan() {
    let lane: &'static Lane<Item> = Box::leak(Box::new(Lane::new()));
    lane.push(1, [Item::Blocked, Item::Ready]);
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::spawn(|| lane.serve());
    let waiter = std::thread::spawn(move || {
        lane.wait_runs(0);
        send.send(()).unwrap();
    });
    receive.recv_timeout(Duration::from_secs(2)).unwrap();
    waiter.join().unwrap();
    assert_eq!(lane.lock().runs, 1, "blocked work was not forced");
}

#[test]
fn selection_preserves_limits_and_folded_dependencies() {
    if !super::super::super::forces() {
        return;
    }
    let lane = Lane::new();
    lane.push(1, [Item::Blocked, Item::Ready]);
    lane.push(2, [Item::Folded]);
    lane.push(3, [Item::Show]);
    assert_eq!(lane.select_ready(4), None);
    lane.push(4, [Item::Ready]);
    assert_eq!(lane.select_ready(4), None);
    assert_eq!(lane.select_ready(5), Some((4, false)));
    let lane = Lane::new();
    lane.push(1, [Item::Blocked, Item::Ready]);
    lane.push(2, [Item::Show]);
    assert_eq!(lane.select_ready(2), None);
    assert_eq!(lane.select_ready(3), Some((0, true)));
}

#[derive(Clone, Copy, Debug)]
enum Stable {
    Wait(bool),
    Fold(bool),
    Run,
    Show,
}
impl Work for Stable {
    type Ask = bool;
    fn ask(&self) -> Option<bool> {
        match *self {
            Self::Wait(v) | Self::Fold(v) => Some(v),
            _ => None,
        }
    }
    fn met(v: &bool) -> bool {
        *v
    }
    fn shows(&self) -> bool {
        matches!(self, Self::Show)
    }
    fn runs(&self) -> bool {
        matches!(self, Self::Run | Self::Fold(_))
    }
    fn folded(&self) -> bool {
        matches!(self, Self::Fold(_))
    }
    fn go(self, _: bool) {}
}
fn previous_selection(lane: &Lane<Stable>, limit: u64, force: bool) -> Option<(u64, bool)> {
    let state = lane.lock();
    let first = state.items.front().filter(|e| e.number < limit)?;
    let mut heads = Vec::new();
    for e in state.items.iter().take_while(|e| e.number < limit) {
        if !heads.iter().any(|h: &&Entry<Stable>| h.queue == e.queue) {
            heads.push(e);
        }
    }
    if let Some(e) = heads.iter().find(|e| match e.what.ask() {
        Some(ask) => Stable::met(&ask),
        None => !e.what.shows() || e.number == first.number || !force,
    }) {
        return Some((e.number, false));
    }
    if heads.iter().any(|e| e.what.folded()) {
        return None;
    }
    (force
        && state
            .items
            .iter()
            .any(|e| e.number < limit && e.what.shows()))
    .then_some((first.number, true))
}
#[test]
fn selection_matches_previous_across_queue_orders() {
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for n in [0, 1, 2, 7, 31, 128, 1024] {
        for _ in 0..80 {
            let lane = Lane::new();
            for _ in 0..n {
                let queue = (random() % 9) as usize;
                let what = match random() % 6 {
                    0 => Stable::Wait(false),
                    1 => Stable::Wait(true),
                    2 => Stable::Fold(false),
                    3 => Stable::Fold(true),
                    4 => Stable::Run,
                    _ => Stable::Show,
                };
                lane.push(queue, [what]);
            }
            for limit in [0, 1, n / 2, n, n + 1] {
                for force in [false, true] {
                    assert_eq!(
                        lane.select_ready_with(limit, || force),
                        previous_selection(&lane, limit, force)
                    );
                }
            }
        }
    }
}

#[test]
fn unfolded_parts_keep_both_counters_and_ticket_order() {
    struct Part(u8);
    impl Work for Part {
        type Ask = ();
        fn ask(&self) -> Option<()> {
            None
        }
        fn met(_: &()) -> bool {
            true
        }
        fn shows(&self) -> bool {
            self.0 == 2
        }
        fn runs(&self) -> bool {
            self.0 != 2
        }
        fn folded(&self) -> bool {
            self.0 == 0
        }
        fn unfold(self) -> Vec<Self> {
            vec![Part(1), Part(2), Part(1)]
        }
        fn go(self, _: bool) {}
    }
    let lane = Lane::new();
    lane.push(1, [Part(0)]);
    let limit = lane.lock().next;
    lane.push(2, [Part(1)]);
    assert!(lane.step(limit)); // expand, but do not execute any part
    {
        let state = lane.lock();
        assert_eq!((state.runs, state.presents, state.items.len()), (3, 1, 4));
        assert_eq!(
            state
                .items
                .iter()
                .map(|e| (e.number, e.queue, e.what.0))
                .collect::<Vec<_>>(),
            [(0, 1, 1), (0, 1, 2), (0, 1, 1), (1, 2, 1)]
        );
    }
    lane.look(limit);
    assert_eq!(lane.lock().runs, 1);
    assert_eq!(lane.lock().presents, 0);
    lane.look(limit + 1);
    assert_eq!(lane.lock().runs, 0);
}
