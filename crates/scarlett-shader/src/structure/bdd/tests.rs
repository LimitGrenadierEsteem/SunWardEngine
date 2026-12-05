use super::*;

#[test]
fn variable_walk_preserves_order_on_large_shared_dags() {
    fn reference(bools: &Bools, root: Bool) -> Vec<u32> {
        let (mut seen, mut vars, mut stack) = (Vec::new(), Vec::new(), vec![root]);
        while let Some(b) = stack.pop() {
            let (v, lo, hi) = bools.nodes[b.0 as usize];
            if v == TERMINAL || seen.contains(&b) {
                continue;
            }
            seen.push(b);
            if !vars.contains(&v) {
                vars.push(v);
            }
            stack.extend([lo, hi]);
        }
        vars
    }
    let mut bools = Bools::new();
    let atoms: Vec<_> = (0..96)
        .map(|v| bools.atom(Atom::Constant(v as u64), v))
        .collect();
    let mut root = Bool::FALSE;
    for atom in atoms.iter().rev().copied() {
        root = bools.xor(atom, root);
    }
    assert_eq!(bools.vars(root).len(), 96);
    assert_eq!(bools.vars(root), reference(&bools, root));
    for atom in atoms {
        assert_eq!(bools.vars(atom), reference(&bools, atom));
    }
    assert!(bools.vars(Bool::TRUE).is_empty());
}

/// The search of [`Bools::meet`] with every case split made anew, as it
/// was before [`Meets`].
fn meet_anew(b: &Bools, mut all: Vec<(Bool, bool)>, budget: &mut usize) -> bool {
    let fails = |&(b, holds): &(Bool, bool)| b == if holds { Bool::FALSE } else { Bool::TRUE };
    if all.iter().any(fails) {
        return false;
    }
    all.retain(|&(b, _)| b != Bool::FALSE && b != Bool::TRUE);
    if all.is_empty() || *budget == 0 {
        return true;
    }
    *budget -= 1;
    let top = |x: Bool| b.nodes[x.0 as usize].0;
    let v = all.iter().map(|&(x, _)| top(x)).min().expect("not empty");
    [false, true].into_iter().any(|value| {
        let next = all
            .iter()
            .map(|&(x, holds)| {
                let (lo, hi) = b.split(x, v);
                (if value { hi } else { lo }, holds)
            })
            .collect();
        meet_anew(b, next, budget)
    })
}

#[test]
fn a_search_that_remembers_answers_as_one_made_anew() {
    // Functions of 12 variables put together at random, and conditions
    // of two to five of them (repeats and constants among them), under
    // budgets that run out early, late and never: the answer, and where
    // no lane is found the budget left, are those of the search that
    // remembers nothing; with what one `Meets` gathered over all of
    // them, and with an empty one.
    let mut b = Bools::new();
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut random = move |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    };
    let mut f: Vec<Bool> = (0..12).map(|i| b.atom(Atom::Constant(i + 2), 0)).collect();
    f.extend([Bool::FALSE, Bool::TRUE]);
    for _ in 0..120 {
        let (x, y) = (f[random(f.len())], f[random(f.len())]);
        let made = match random(4) {
            0 => b.and(x, y),
            1 => b.or(x, y),
            2 => b.xor(x, y),
            _ => b.not(x),
        };
        f.push(made);
    }
    let mut seen = Meets::default();
    let (mut none, mut some, mut gave_up) = (0, 0, 0);
    for _ in 0..1500 {
        let all: Vec<(Bool, bool)> = (0..2 + random(4))
            .map(|_| (f[random(f.len())], random(2) == 0))
            .collect();
        for budget in [0, 1, 2, 3, 5, 9, 20, 60, 250, 1000, MAX_MEET] {
            let mut left = budget;
            let anew = meet_anew(&b, all.clone(), &mut left);
            for fresh in [false, true] {
                let mut empty = Meets::default();
                let seen = if fresh { &mut empty } else { &mut seen };
                let mut work = all
                    .iter()
                    .map(|&(x, holds)| x.0 << 1 | u32::from(holds))
                    .collect();
                let mut mine = budget;
                let found = b.meet_in(0, &mut work, &mut mine, seen);
                assert_eq!(found, anew, "{all:?} within {budget}");
                assert!(work.is_empty());
                if !found {
                    assert_eq!(mine, left, "{all:?} within {budget}");
                }
            }
            assert_eq!(b.meet_within(&all, budget, &mut seen), anew);
            if !anew {
                none += 1;
            } else if meet_anew(&b, all.clone(), &mut usize::MAX.clone()) {
                some += 1;
            } else {
                gave_up += 1;
            }
        }
    }
    // All three outcomes came up, and searches were remembered.
    assert!(
        none > 100 && some > 100 && gave_up > 100,
        "{none} {some} {gave_up}"
    );
    assert!(seen.none.len() > 100);
}

#[test]
fn repeated_searches_reuse_the_work_buffer_without_changing_answers() {
    let mut b = Bools::new();
    let a = b.atom(Atom::Constant(42), 0);
    let c = b.atom(Atom::Constant(43), 0);
    let both = b.and(a, c);
    let conditions = [(both, true), (a, false)];
    let mut seen = Meets::default();
    assert!(!b.meet_seen(&conditions, &mut seen));
    assert!(seen.work.is_empty());
    let capacity = seen.work.capacity();
    assert!(capacity > 0);
    let ptr = seen.work.as_ptr();
    for _ in 0..128 {
        assert!(!b.meet_seen(&conditions, &mut seen));
        assert!(seen.work.is_empty());
        assert_eq!(seen.work.capacity(), capacity);
        assert_eq!(seen.work.as_ptr(), ptr);
        assert!(b.meet_seen(&[(a, true)], &mut seen));
    }
}

#[test]
fn diagram_reset_is_equivalent_to_a_fresh_diagram() {
    fn build(b: &mut Bools) -> Bool {
        let a = b.atom(Atom::Constant(42), 1);
        let c = b.atom(Atom::Constant(43), 2);
        let d = b.xor(a, c);
        b.not(d)
    }
    let mut b = Bools::new();
    let old = build(&mut b);
    let old_nodes = b.nodes.clone();
    let cap = b.nodes.capacity();
    b.overflow = true;
    b.reset();
    assert!(!b.overflowed());
    assert_eq!(b.nodes.len(), 2);
    assert!(b.unique.is_empty() && b.memo.is_empty() && b.ids.is_empty());
    assert!(b.atoms.is_empty() && b.born.is_empty());
    assert_eq!(b.nodes.capacity(), cap);
    assert_eq!(build(&mut b), old);
    assert_eq!(b.nodes, old_nodes);
}
