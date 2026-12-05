//! Re-entry into a per-lane controller is partial on later iterations, even
//! though the controller reflexively post-dominates itself in the CFG.
use super::*;

/// Get a real lane/uniform predicate from minimal GFX10 ISA, then supply the
/// exact CFG under test. This keeps parser loop canonicalization outside the
/// contract being tested: lane_regions consumes Structured exits and booleans.
fn graph(lane: bool, exits: impl FnOnce(Bool) -> Vec<LaneExit>) -> Structured {
    let words: Vec<u32> = if lane {
        vec![
            0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
            0xBE88_246A, // s_and_saveexec_b64 s[8:9], vcc
            0xBF89_0001, // s_cbranch_execnz second end
            0xBF81_0000,
            0xBF81_0000,
        ]
    } else {
        vec![
            0xBF06_0100, // s_cmp_eq_u32 s0, s1
            0xBF85_0001, // s_cbranch_scc1 second end
            0xBF81_0000,
            0xBF81_0000,
        ]
    };
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let p = crate::ir::build(&code, true, 16).expect("minimal branch fixture");
    let mut st = crate::structure::structure(&p).expect("minimal branch structure");
    let LaneExit::Branch { when, .. } = st.exits[0] else {
        panic!("the entry must contain the test predicate");
    };
    let uniform = st
        .bools
        .support(when)
        .iter()
        .all(|atom| matches!(atom, Atom::Uniform(_)));
    assert_eq!(
        uniform, !lane,
        "fixture must retain the intended predicate kind"
    );
    st.exits = exits(when);
    st.wave_any = vec![None; st.exits.len()];
    st.wide.clear();
    if lane {
        for (block, exit) in st.exits.iter().enumerate() {
            if matches!(exit, LaneExit::Branch { .. }) {
                st.wave_any[block] = Some(true);
            }
        }
    }
    st
}

fn self_loop(lane: bool) -> Structured {
    graph(lane, |when| {
        vec![
            LaneExit::Branch {
                when,
                taken: 0,
                not_taken: 1,
            },
            LaneExit::End,
        ]
    })
}

#[test]
fn direct_lane_reentry_is_partial_on_later_iterations() {
    let st = self_loop(true);
    assert_eq!(lane_regions(&st), Some(vec![(0, vec![true, false])]));
    assert_eq!(all_lane_blocks(&st), Some(vec![false, true]));
}

#[test]
fn a_known_self_loop_requests_widening_of_its_own_controller() {
    let mut st = self_loop(true);
    assert_eq!(branches_around(&st, &[0]), Some(vec![0]));
    assert_eq!(branches_around(&st, &[1]), Some(Vec::new()));
    st.wide.insert(0);
    assert_eq!(all_lane_blocks(&st), Some(vec![true, true]));
    assert_eq!(branches_around(&st, &[0]), Some(Vec::new()));
}

#[test]
fn an_unknown_self_loop_wave_condition_fails_closed() {
    let mut st = self_loop(true);
    st.wave_any[0] = None;
    assert_eq!(all_lane_blocks(&st), Some(vec![false, true]));
    assert_eq!(branches_around(&st, &[0]), None);
}

#[test]
fn uniform_self_reentry_does_not_make_the_controller_partial() {
    let st = self_loop(false);
    assert_eq!(lane_regions(&st), Some(Vec::new()));
    assert_eq!(all_lane_blocks(&st), Some(vec![true, true]));
    assert_eq!(branches_around(&st, &[0]), Some(Vec::new()));
}

#[test]
fn a_diamond_still_reconverges_at_its_post_dominator() {
    let st = graph(true, |when| {
        vec![
            LaneExit::Branch {
                when,
                taken: 1,
                not_taken: 2,
            },
            LaneExit::Jump(3),
            LaneExit::Jump(3),
            LaneExit::End,
        ]
    });
    assert_eq!(
        lane_regions(&st),
        Some(vec![(0, vec![false, true, true, false])])
    );
    assert_eq!(all_lane_blocks(&st), Some(vec![true, false, false, true]));
    assert_eq!(branches_around(&st, &[0, 3]), Some(Vec::new()));
    assert_eq!(branches_around(&st, &[1, 2]), Some(vec![0]));
}

#[test]
fn a_multiblock_cycle_marks_reentry_but_preserves_the_loop_exit() {
    let st = graph(true, |when| {
        vec![
            LaneExit::Branch {
                when,
                taken: 1,
                not_taken: 3,
            },
            LaneExit::Jump(2),
            LaneExit::Jump(0),
            LaneExit::End,
        ]
    });
    assert_eq!(
        lane_regions(&st),
        Some(vec![(0, vec![true, true, true, false])])
    );
    assert_eq!(all_lane_blocks(&st), Some(vec![false, false, false, true]));
    assert_eq!(branches_around(&st, &[0, 2]), Some(vec![0]));
    assert_eq!(branches_around(&st, &[3]), Some(Vec::new()));
}

/// Every per-lane branch (by its block) with its region: the blocks reachable from it that do
/// not post-dominate it, plus any re-entry into the branch itself, which only some lanes run.
/// Not the branches the wave takes together
/// ([`Structured::wide`]), nor those on scalar conditions. None with an indirect exit.
fn reference_regions(st: &Structured) -> Option<Vec<(usize, Vec<bool>)>> {
    let n = st.exits.len();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b].push(t),
            LaneExit::Branch {
                taken, not_taken, ..
            } => {
                succ[b].push(taken);
                succ[b].push(not_taken);
            }
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    // post-dominators (bitsets; a virtual exit after every End)
    let words = n.div_ceil(64);
    let full = vec![u64::MAX; words];
    let mut pdom: Vec<Vec<u64>> = (0..n)
        .map(|b| {
            if succ[b].is_empty() {
                let mut v = vec![0; words];
                v[b / 64] |= 1 << (b % 64);
                v
            } else {
                full.clone()
            }
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if succ[b].is_empty() {
                continue;
            }
            let mut v = full.clone();
            for &t in &succ[b] {
                for w in 0..words {
                    v[w] &= pdom[t][w];
                }
            }
            v[b / 64] |= 1 << (b % 64);
            if v != pdom[b] {
                pdom[b] = v;
                changed = true;
            }
        }
    }
    let mut regions = Vec::new();
    for (d, e) in st.exits.iter().enumerate() {
        let LaneExit::Branch { when, .. } = *e else {
            continue;
        };
        if st.wide.contains(&d)
            || st
                .bools
                .support(when)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(_)))
        {
            continue; // a wave-wide or uniform branch: all lanes go the same way
        }
        // Blocks reachable from the lane branch that do not post-dominate it. Re-entering
        // the branch itself is also partial: some lanes may already have left the loop.
        let mut seen = vec![false; n];
        let mut stack: Vec<usize> = succ[d].clone();
        while let Some(b) = stack.pop() {
            if seen[b] {
                continue;
            }
            if b == d {
                seen[b] = true;
                continue;
            }
            if pdom[d][b / 64] >> (b % 64) & 1 == 1 {
                continue;
            }
            seen[b] = true;
            stack.extend(succ[b].iter().copied());
        }
        regions.push((d, seen));
    }
    Some(regions)
}

#[test]
fn post_dominators_match_previous_algorithm_on_generated_cfgs() {
    let mut seed = 0x7f4a7c15u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as usize
    };
    for n in [2, 3, 7, 16, 63, 64, 65, 129] {
        for _ in 0..12 {
            let mut st = graph(true, |when| {
                (0..n)
                    .map(|b| {
                        if b + 1 == n || next() % 7 == 0 {
                            LaneExit::End
                        } else if next() % 3 == 0 {
                            LaneExit::Jump(next() % n)
                        } else {
                            LaneExit::Branch {
                                when,
                                taken: next() % n,
                                not_taken: b + 1,
                            }
                        }
                    })
                    .collect()
            });
            for b in 0..n {
                if next() % 5 == 0 {
                    st.wide.insert(b);
                }
            }
            assert_eq!(lane_regions(&st), reference_regions(&st), "n={n}");
        }
    }
}

#[test]
fn indirect_exit_is_refused_even_without_lane_branches() {
    let st = graph(false, |_| vec![LaneExit::Indirect]);
    assert_eq!(lane_regions(&st), None);
}

#[test]
fn uniform_only_large_graph_needs_no_regions() {
    let st = graph(false, |when| {
        (0..257)
            .map(|b| {
                if b == 256 {
                    LaneExit::End
                } else {
                    LaneExit::Branch {
                        when,
                        taken: b + 1,
                        not_taken: (b + 2).min(256),
                    }
                }
            })
            .collect()
    });
    assert_eq!(lane_regions(&st), Some(Vec::new()));
    assert_eq!(all_lane_blocks(&st), Some(vec![true; 257]));
}
