use super::queue::{MAKING, Queue, Task};
use super::wait::done_for;
use super::workers::{classify_slow, speculative_limit, worker_count, worker_count_for};
use super::*;
use std::time::Duration;

#[test]
fn completion_bucket_publishes_without_lost_wakeup() {
    let p = Arc::new(Pending::new(Vec::new(), None));
    let other = p.clone();
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::scope(|s| {
        s.spawn(move || {
            let (lock, cond) = done_for(&other);
            let held = lock.lock().unwrap();
            send.send(()).unwrap();
            let (_held, _) = cond
                .wait_timeout_while(held, Duration::from_secs(2), |_| other.made.get().is_none())
                .unwrap();
            assert!(other.made.get().is_some());
        });
        receive.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(p.made.set(None).is_ok());
        notify_done(&p);
    });
}

#[test]
fn small_graph_pool_keeps_two_general_workers() {
    use super::workers::screen_worker_count;
    assert_eq!(screen_worker_count(1, true, true), 0);
    assert_eq!(screen_worker_count(2, true, true), 0);
    assert_eq!(screen_worker_count(3, true, true), 0);
    assert_eq!(screen_worker_count(4, true, true), 0);
    assert_eq!(screen_worker_count(5, true, true), 1);
    assert_eq!(screen_worker_count(6, true, true), 2);
    assert_eq!(screen_worker_count(8, true, false), 0);
    assert_eq!(screen_worker_count(2, false, true), 2);
}

#[test]
fn native_small_pool_reserves_demand_without_stranding_screen_workers() {
    use super::workers::{screen_worker_count, slow_limit_for, task_priority};
    let general=3-screen_worker_count(3,true,true);
    assert_eq!(general,3);
    assert_eq!(speculative_limit(general,true,true,false),2);
    assert_eq!(slow_limit_for(general,true,false),2);
    assert_eq!(slow_limit_for(general,true,true),1);
    assert_eq!(task_priority(true,false,false,false),0);
    assert_eq!(task_priority(true,false,true,true),0);
    assert_eq!(task_priority(true,true,false,false),-1);
    assert_eq!(task_priority(true,true,true,false),-2);
    let mut q=Queue::new();
    let early:Vec<_>=(0..4).map(|_|Arc::new(Pending::new(Vec::new(),None))).collect();
    for p in &early {q.push_as(p,EARLY,true);}
    for _ in 0..2 {
        assert!(matches!(q.task_with_budget(false,2,true,2,true),Some(Task::Pipeline{early:true,..})));
    }
    assert!(q.task_with_budget(false,2,true,2,true).is_none());
    let mut screen=Pending::new(Vec::new(),None);screen.screen=true;
    let screen=Arc::new(screen);q.push_as(&screen,REQUESTED,false);
    assert_eq!(q.progress_counts(),(1,0,0,2,0));
    let Some(Task::Pipeline{pipeline,early:false})=q.task_with_budget(false,2,true,2,true)
        else {panic!("demand must bypass speculative limit");};
    assert!(Arc::ptr_eq(&pipeline,&screen));
    assert_eq!(q.progress_counts(),(0,0,0,2,0));
}

#[test]
fn worker_count_follows_the_processors_and_the_switch() {
    assert_eq!(worker_count(None, 1), 2);
    assert_eq!(worker_count(None, 24), 16);
    assert_eq!(worker_count(None, 64), 16);
    assert_eq!(worker_count(Some(0), 24), 1);
    assert_eq!(worker_count(Some(20), 24), 20);
    assert_eq!(worker_count_for(None, 8, true), 6);
    assert_eq!(worker_count_for(None, 16, true), 8);
    assert_eq!(worker_count_for(None, 24, true), 8);
    assert_eq!(worker_count_for(Some(12), 8, true), 12);
}

/// A first use queues the pipeline and, within the budget, gets the
/// worker's answer (here: no host pipeline for no shaders).
#[test]
fn first_use_is_made_by_a_worker() {
    let p = Arc::new(Pending::new(Vec::new(), None));
    assert!(ready(&p).is_none());
    assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
    let started = Instant::now();
    while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
        std::thread::yield_now();
    }
    assert!(matches!(p.made.get(), Some(None)));
}

#[test]
fn pending_pipeline_is_recorded_for_the_next_launch() {
    let mut p = Pending::new(Vec::new(), None);
    p.key = "pending-pipeline-test".to_owned();
    // Simulate a worker that has taken the job but cannot finish it yet.
    p.queue_state.store(MAKING, Ordering::Relaxed);
    let p = Arc::new(p);

    assert!(!super::super::library::wanted_early(&p.key));
    assert!(ready(&p).is_none());
    assert!(p.made.get().is_none());
    assert!(super::super::library::wanted_early(&p.key));
}

#[test]
fn draws_promote_early_pipelines_without_claiming_them_twice() {
    let earlier = Arc::new(Pending::new(Vec::new(), None));
    let promoted = Arc::new(Pending::new(Vec::new(), None));
    let requested = Arc::new(Pending::new(Vec::new(), None));
    let mut queue = Queue::new();

    assert_eq!(queue.push(&earlier, EARLY), Some(true));
    assert_eq!(queue.push(&promoted, EARLY), Some(true));
    assert_eq!(queue.push(&requested, REQUESTED), Some(true));
    assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
    assert_eq!(queue.push(&promoted, REQUESTED), None);

    assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &requested));
    assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &promoted));
    assert_eq!(queue.push(&promoted, REQUESTED), None);
    assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &earlier));
    assert!(queue.pop(false, 1).is_none());
}

#[test]
fn requested_work_bypasses_slow_history_and_speculative_limit() {
    let mut pending = Pending::new(Vec::new(), None);
    pending.key = "v9911-requested-bypass-test".to_owned();
    let p = Arc::new(pending);
    super::super::library::note_time(&p.key, 2000);
    assert!(!classify_slow(&p, REQUESTED));
    let mut queue = Queue::new();
    queue.slow_now = 1;
    assert_eq!(
        queue.push_as(&p, REQUESTED, classify_slow(&p, REQUESTED)),
        Some(true)
    );
    assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &p));
    assert_eq!(queue.slow_now, 1);
}

#[test]
fn graph_fanout_exposes_two_stages_and_waits_for_both() {
    for reverse in [false, true] {
        let suffix = if reverse { "reverse" } else { "forward" };
        let vs = super::super::shader("vertex", format!("v3-fanout-vs-{suffix}").as_bytes());
        let ps = super::super::shader("pixel", format!("v3-fanout-ps-{suffix}").as_bytes());
        let p = Arc::new(Pending::new(vec![vs.clone(), ps.clone()], None));
        let mut queue = Queue::new();
        queue.push_as(&p, REQUESTED, false);
        let Some(Task::Shader { shader: a, .. }) = queue.task_with_budget(false, 1, true, 2, true)
        else {
            panic!("first shader");
        };
        let Some(Task::Shader { shader: b, .. }) = queue.task_with_budget(false, 1, true, 2, true)
        else {
            panic!("second shader");
        };
        assert!(!Arc::ptr_eq(&a, &b));
        assert!(queue.task_with_budget(false, 1, true, 2, true).is_none());
        let (first, second) = if reverse { (b, a) } else { (a, b) };
        assert!(first.translated.set(None).is_ok());
        queue.shader_done(&first);
        assert!(queue.task_with_budget(false, 1, true, 2, true).is_none());
        assert!(second.translated.set(None).is_ok());
        queue.shader_done(&second);
        let Some(Task::Pipeline { pipeline, .. }) = queue.task_with_budget(false, 1, true, 2, true)
        else {
            panic!("pipeline");
        };
        assert!(Arc::ptr_eq(&pipeline, &p));
        assert!(queue.task_with_budget(false, 1, true, 2, true).is_none());
    }
}

#[test]
fn adaptive_budget_leaves_a_slot_for_demand() {
    assert_eq!(speculative_limit(6, true, false, false), 5);
    assert_eq!(speculative_limit(6, true, false, true), 1);
    assert_eq!(speculative_limit(1, true, false, false), 1);
    assert_eq!(speculative_limit(6, false, false, false), usize::MAX);
    let mut queue = Queue::new();
    let a = Arc::new(Pending::new(Vec::new(), None));
    let b = Arc::new(Pending::new(Vec::new(), None));
    queue.push_as(&a, EARLY, false);
    queue.push_as(&b, EARLY, false);
    assert!(matches!(
        queue.task_with_budget(false, 1, false, 1, false),
        Some(Task::Pipeline { early: true, .. })
    ));
    assert!(queue.task_with_budget(false, 1, false, 1, false).is_none());
    queue.push_as(&b, REQUESTED, false);
    assert!(matches!(
        queue.task_with_budget(false, 1, false, 1, false),
        Some(Task::Pipeline { early: false, .. })
    ));
}

#[test]
fn graph_shared_shader_parks_without_consuming_second_worker() {
    let shader = super::super::shader("vertex", b"v9914-graph-shared-shader");
    let p = Arc::new(Pending::new(vec![shader.clone()], None));
    let q = Arc::new(Pending::new(vec![shader.clone()], None));
    let mut queue = Queue::new();
    queue.push_as(&p, REQUESTED, false);
    queue.push_as(&q, REQUESTED, false);
    assert!(matches!(
        queue.task(false, 1, true, false),
        Some(Task::Shader { .. })
    ));
    assert!(queue.task(false, 1, true, false).is_none());
    assert_eq!(queue.blocked_count(), 2);
    // Terminal translation failure also releases dependency edges.
    assert!(shader.translated.set(None).is_ok());
    queue.shader_done(&shader);
    for expected in [&p, &q] {
        let Some(Task::Pipeline { pipeline, .. }) = queue.task(false, 1, true, false) else {
            panic!("missing pipeline");
        };
        assert!(Arc::ptr_eq(&pipeline, expected));
    }
    assert!(queue.task(false, 1, true, false).is_none());
}

#[test]
fn graph_promotion_invalidates_early_edge_and_pressure_reserves_budget() {
    let shader = super::super::shader("vertex", b"v9914-graph-promotion-shader");
    let p = Arc::new(Pending::new(vec![shader.clone()], None));
    let unrelated = Arc::new(Pending::new(Vec::new(), None));
    let mut queue = Queue::new();
    queue.push_as(&p, EARLY, true);
    assert!(matches!(
        queue.task(false, 1, true, true),
        Some(Task::Shader { early: true, .. })
    ));
    queue.push_as(&unrelated, EARLY, false);
    assert!(queue.task(false, 1, true, true).is_none());
    assert_eq!(queue.push_as(&p, REQUESTED, false), Some(false));
    assert!(queue.task(false, 1, true, true).is_none());
    assert!(shader.translated.set(None).is_ok());
    queue.shader_done(&shader);
    queue.early_active -= 1;
    let Some(Task::Pipeline {
        pipeline,
        early: false,
    }) = queue.task(false, 1, true, true)
    else {
        panic!("promotion lost");
    };
    assert!(Arc::ptr_eq(&pipeline, &p));
    let Some(Task::Pipeline {
        pipeline,
        early: true,
    }) = queue.task(false, 1, true, true)
    else {
        panic!("early lost");
    };
    assert!(Arc::ptr_eq(&pipeline, &unrelated));
    assert!(queue.task(false, 1, true, false).is_none());
}

#[test]
fn requested_classes_alternate_without_idle_reservation() {
    let new = |compute| {
        let mut p = Pending::new(Vec::new(), None);
        p.compute = compute;
        Arc::new(p)
    };
    let (g1, g2, c1, c2) = (new(false), new(false), new(true), new(true));
    let mut q = Queue::new();
    for p in [&g1, &g2, &c1, &c2] {
        q.push_as(p, REQUESTED, false);
    }
    for p in [&g1, &c1, &g2, &c2] {
        assert!(Arc::ptr_eq(&q.pop(false, 1).unwrap(), p));
    }
    let c3 = new(true);
    q.push_as(&c3, REQUESTED, false);
    assert!(Arc::ptr_eq(&q.pop(false, 1).unwrap(), &c3));
}

#[test]
fn background_poll_does_not_join_active_pipeline() {
    let p = Arc::new(Pending::new(Vec::new(), None));
    p.queue_state.store(MAKING, Ordering::Relaxed);
    assert!(matches!(prepare_background(&p), Preparation::Pending));
    assert!(p.made.get().is_none());
    let _ = p.made.set(None);
    assert!(matches!(prepare_background(&p), Preparation::Failed));
}

#[test]
fn pipelines_known_to_take_long_leave_workers_for_the_others() {
    let new = || Arc::new(Pending::new(Vec::new(), None));
    let (long, longer, asked, quick) = (new(), new(), new(), new());
    let mut queue = Queue::new();
    for p in [&long, &longer, &asked] {
        assert_eq!(queue.push_as(p, EARLY, true), Some(true));
    }
    assert_eq!(queue.push_as(&quick, EARLY, false), Some(true));
    // The quick one first, then one long one at a time; one a draw asks
    // for waits for nobody.
    assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &quick));
    assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &long));
    assert!(queue.pop(false, 1).is_none());
    assert_eq!(queue.push_as(&asked, REQUESTED, true), Some(false));
    assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &asked));
    assert!(!asked.was_slow.load(Ordering::Relaxed));
    assert!(queue.pop(false, 1).is_none());
    queue.slow_now -= 1;
    assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &longer));
    assert!(queue.pop(false, 1).is_none());
}

/// Passes over the screen go before all others, and workers of their own
/// take nothing else.
#[test]
fn passes_over_the_screen_go_first() {
    let of = |screen| {
        let mut p = Pending::new(Vec::new(), None);
        p.screen = screen;
        Arc::new(p)
    };
    let (world, screen) = (of(false), of(true));
    let mut queue = Queue::new();
    assert_eq!(queue.push(&world, REQUESTED), Some(true));
    assert_eq!(queue.push(&screen, REQUESTED), Some(true));
    assert!(Arc::ptr_eq(&queue.pop(true, 1).unwrap(), &screen));
    assert!(queue.pop(true, 1).is_none());
    assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &world));
}
