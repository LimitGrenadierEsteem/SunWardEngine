//! Loop-limit gates for rotated loops in the exact paired-wave backend.
//!
//! A conditional native latch can jump to an iteration prefix that falls
//! through to the RPO header. That final Jump is a backedge even when its
//! native address increases. Aborting there would skip later guest barriers.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct RotatedGate {
    pub header: usize,
    pub jump: usize,
    pub controller: usize,
    pub again: usize,
}

#[derive(Default)]
pub(super) struct RotatedGuards {
    pub jumps: HashMap<usize, RotatedGate>,
    pub gates: HashMap<usize, RotatedGate>,
    /// Eligible structural patterns whose logical-wave convergence still
    /// needs proof. Widen their enclosing branches before emitting a gate.
    pub needs: Vec<usize>,
}

/// A prefix may update ordinary registers, EXEC/SCC, or read immutable
/// shader constants through a scalar buffer load. The iteration guard takes
/// the controller's existing normal exit *before* entering this prefix,
/// so no continuing iteration is altered. Stores, atomics, LDS accesses,
/// guest barriers and special register writes remain excluded.
///
/// A first-lane read may itself require the paired-wave rendezvous. The
/// structural proof below must therefore still establish a convergent
/// controller and a unique, unbranched path from it through the prefix.
fn harmless_prefix(block: &crate::ir::Block) -> bool {
    block.insts.iter().all(|i| {
        // Operand codes 0..105 are ordinary SGPRs. Exclude VCC, EXEC, M0,
        // trap temporaries and parked scalars, and require exactly one
        // scalar destination (no implicit condition/mask side effects).
        if matches!(i.name(), "s_mov_b32" | "v_readfirstlane_b32")
            && i.writes.len() == 1
            && i.writes
                .iter()
                .all(|&(r, _)| matches!(r, Reg::S(c) if c < 106))
        {
            return true;
        }
        // Some rotated loop prefixes increment an ordinary SGPR before
        // jumping back to the header. The loop-limit gate exits at the
        // controller, so this update (including its SCC result) is skipped
        // on the same normal-exit path as the original program.
        if i.name() == "s_add_i32"
            && i.writes
                .iter()
                .any(|&(r, _)| matches!(r, Reg::S(c) if c < 106))
            && i.writes
                .iter()
                .all(|&(r, _)| matches!(r, Reg::S(c) if c < 106) || r == Reg::Scc)
        {
            return true;
        }
        // A rotated constant-table search advances its per-lane index,
        // elects the scalar address, reads the next constant record and
        // copies it to ordinary VGPRs. The read-only prefix is never
        // entered on the original exit edge; it has no externally visible
        // write to lose when that same edge is selected by the loop limit.
        if matches!(i.name(), "v_add_nc_u32" | "v_lshlrev_b32" | "v_mov_b32")
            && i.writes.len() == 1
            && i.writes.iter().all(|&(r,_)| matches!(r,Reg::V(_)))
        {
            return true;
        }
        if i.name() == "s_buffer_load_dwordx4"
            && matches!(i.fields, Fields::Smem { .. })
            && i.writes.len() == 4
            && i.writes.iter().all(|&(r,_)| matches!(r,Reg::S(c) if c < 106))
        {
            return true;
        }
        match i.name() {
            "s_and_b32" | "s_and_b64" | "s_andn2_b32" | "s_andn2_b64" | "s_or_b32" | "s_or_b64"
            | "s_xor_b32" | "s_xor_b64" | "s_mov_b32" | "s_mov_b64" => {
                i.writes.iter().all(|&(r, _)| {
                    matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || r == Reg::Scc
                })
            }
            "s_nop" | "s_waitcnt" | "s_waitcnt_vscnt" | "s_branch" => true,
            _ => false,
        }
    })
}

/// Find only the narrowly proved rotated form: h dominates the controller
/// and its side-effect-free, unique-predecessor Jump chain to the latch; one
/// controller edge enters that chain and the other leaves the union of all
/// natural loops having header h. Every unmatched backedge keeps its refusal.
pub(super) fn rotated_guards(p: &Program, st: &Structured) -> RotatedGuards {
    let mut result = RotatedGuards::default();
    let order = crate::ir::reverse_postorder(&p.blocks);
    if order.is_empty() {
        return result;
    }
    let mut place = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        place[b] = n;
    }
    let idom = crate::ir::idoms(&p.blocks, &order, &place);
    let dominates = |header: usize, mut block: usize| {
        while block != usize::MAX {
            if block == header {
                return true;
            }
            let parent = idom[block];
            if parent == block {
                return false;
            }
            block = parent;
        }
        false
    };
    let back = |from: usize, to: usize| {
        place[from] != usize::MAX && place[to] <= place[from] && dominates(to, from)
    };
    let successors = |b: usize| match st.exits[b] {
        LaneExit::Jump(t) => vec![t],
        LaneExit::Branch {
            taken, not_taken, ..
        } => vec![taken, not_taken],
        LaneExit::End | LaneExit::Indirect => Vec::new(),
    };
    let mut headers: HashMap<usize, Vec<usize>> = HashMap::new();
    for &from in &order {
        for to in successors(from) {
            if back(from, to) {
                headers.entry(to).or_default().push(from);
            }
        }
    }
    let all = all_lane_blocks(st);
    for (header, latches) in headers {
        // Union all latches, including conditional ones. An alternative
        // latch is not a normal loop exit and must never be treated as one.
        let mut inside = vec![false; p.blocks.len()];
        inside[header] = true;
        let mut stack = latches.clone();
        while let Some(b) = stack.pop() {
            if inside[b] {
                continue;
            }
            inside[b] = true;
            stack.extend(
                p.blocks[b]
                    .preds
                    .iter()
                    .copied()
                    .filter(|&q| place[q] != usize::MAX),
            );
        }
        if std::env::var_os("SCARLETT_WAVE_WHY").is_some() {
            let exit = match st.exits[header] {
                LaneExit::Branch { taken, not_taken, .. } => {
                    format!("branch {taken}->{not_taken}")
                }
                LaneExit::Jump(to) => format!("jump {to}"),
                LaneExit::End => "end".to_owned(),
                LaneExit::Indirect => "indirect".to_owned(),
            };
            let latch_shape: Vec<String> = latches
                .iter()
                .map(|&latch| {
                    format!(
                        "B{latch}@{:#x} preds={:?} exit={:?}",
                        p.blocks[latch].offset,
                        p.blocks[latch].preds,
                        match st.exits[latch] {
                            LaneExit::Jump(to) => format!("jump {to}"),
                            LaneExit::Branch { taken, not_taken, .. } => {
                                format!("branch {taken}->{not_taken}")
                            }
                            LaneExit::End => "end".to_owned(),
                            LaneExit::Indirect => "indirect".to_owned(),
                        }
                    )
                })
                .collect();
            eprintln!(
                "WAVE64-LOOP-SHAPE header=B{header}@{:#x} exit={exit} latches=[{}]",
                p.blocks[header].offset,
                latch_shape.join("; ")
            );
        }
        for &jump in &latches {
            if !matches!(st.exits[jump], LaneExit::Jump(t) if t == header) {
                continue;
            }
            let mut node = jump;
            let mut seen = HashSet::new();
            loop {
                if node == header
                    || !seen.insert(node)
                    || !dominates(header, node)
                    || !harmless_prefix(&p.blocks[node])
                {
                    break;
                }
                let preds: Vec<usize> = p.blocks[node]
                    .preds
                    .iter()
                    .copied()
                    .filter(|&q| place[q] != usize::MAX)
                    .collect();
                let [previous] = preds.as_slice() else {
                    break;
                };
                let previous = *previous;
                if !dominates(header, previous) {
                    break;
                }
                match st.exits[previous] {
                    LaneExit::Jump(t) if t == node => {
                        node = previous;
                    }
                    LaneExit::Branch {
                        when,
                        taken,
                        not_taken,
                    } => {
                        let other = if taken == node && not_taken != node {
                            not_taken
                        } else if not_taken == node && taken != node {
                            taken
                        } else {
                            break;
                        };
                        // A direct backedge of an enclosing loop needs its own
                        // counter PHI and limit. This narrow form handles only
                        // an ordinary exit, never two loop gates in one branch.
                        if inside[other] || place[other] <= place[previous] {
                            break;
                        }
                        let convergent = all
                            .as_ref()
                            .is_some_and(|all| all.get(previous).copied().unwrap_or(false))
                            && (st.wide.contains(&previous)
                                || st
                                    .bools
                                    .support(when)
                                    .iter()
                                    .all(|a| matches!(a, Atom::Uniform(_))));
                        if !convergent {
                            result.needs.push(jump);
                            break;
                        }
                        let gate = RotatedGate {
                            header,
                            jump,
                            controller: previous,
                            again: node,
                        };
                        // A controller has one continuing edge and one actual
                        // exit; it cannot safely control two different headers.
                        if result.gates.contains_key(&previous) {
                            break;
                        }
                        result.jumps.insert(jump, gate);
                        result.gates.insert(previous, gate);
                        break;
                    }
                    _ => break,
                }
            }
        }

        // A conventional while-loop may place its convergent exit branch in
        // the header itself, while the latch is an unconditional jump back to
        // that header. Its prefix can be a join/diamond (and therefore has
        // multiple predecessors), so the rotated-prefix walk above cannot
        // prove it. Admit only a single latch, a header branch with one edge
        // inside the natural loop and one forward edge outside, and no guest
        // group barrier inside the loop. The per-wave exit is widened before
        // applying the iteration limit when its condition is not uniform.
        if latches.len() == 1 {
            let jump = latches[0];
            let has_guest_barrier = inside.iter().enumerate().any(|(b, &in_loop)| {
                in_loop && p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier")
            });
            if !has_guest_barrier
                && p.blocks[jump].preds.len() > 1
                && matches!(st.exits[jump], LaneExit::Jump(t) if t == header)
                && !result.jumps.contains_key(&jump)
                && !result.gates.contains_key(&header)
            {
                if let LaneExit::Branch {
                    when,
                    taken,
                    not_taken,
                } = st.exits[header]
                {
                    let again = if inside[taken] && !inside[not_taken] {
                        Some(taken)
                    } else if inside[not_taken] && !inside[taken] {
                        Some(not_taken)
                    } else {
                        None
                    };
                    let exit = if again == Some(taken) {
                        not_taken
                    } else {
                        taken
                    };
                    if let Some(again) = again
                        && place[exit] > place[header]
                    {
                        let convergent = all
                            .as_ref()
                            .is_some_and(|all| all.get(header).copied().unwrap_or(false))
                            && (st.wide.contains(&header)
                                || st
                                    .bools
                                    .support(when)
                                    .iter()
                                    .all(|a| matches!(a, Atom::Uniform(_))));
                        if convergent {
                            let gate = RotatedGate {
                                header,
                                jump,
                                controller: header,
                                again,
                            };
                            result.jumps.insert(jump, gate);
                            result.gates.insert(header, gate);
                        } else {
                            result.needs.push(header);
                        }
                    }
                }
            }
        }
    }
    result.needs.sort_unstable();
    result.needs.dedup();
    result
}

#[cfg(test)]
mod tests;
