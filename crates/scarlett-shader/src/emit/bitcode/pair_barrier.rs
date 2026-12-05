//! Expand a proven logical wave64 rendezvous after the lowering has built
//! its CFG and phis. No group-wide barrier is introduced: the two complete
//! host waves use one monotonically advancing TGSM arrival counter.
use super::*;

const PAIR_LANES: u32 = 64;
const PHASE_MASK: u32 = !(PAIR_LANES - 1);

impl Module {
    /// Mark an existing effectful TGSM memory fence for a logical wave64
    /// rendezvous. The caller proves that all 64 lanes arrive in the same
    /// order, and initializes a separate counter for each logical wave.
    /// Expand these markers before running any cleanup pass: `counter`
    /// may otherwise look unused until the polling instructions exist.
    pub(crate) fn mark_pair_barrier(&mut self, marker: V, counter: V) {
        let V::Inst(i) = marker else {
            panic!("a pair barrier marker must be an instruction")
        };
        let Op::Call(function, args) = &self.insts[i as usize].op else {
            panic!("a pair barrier marker must be a TGSM fence call")
        };
        let declaration = &self.funcs[*function as usize];
        assert_eq!(declaration.name, "dx.op.barrier");
        assert_eq!(declaration.attr, Some(Attr::NoDuplicate));
        assert!(self.is_void(self.insts[i as usize].ty));
        assert_eq!(args.len(), 2);
        assert_eq!(self.int_value(args[0]), Some(80));
        assert_eq!(
            self.int_value(args[1]),
            Some(8),
            "only a TGSM fence may mark a pair rendezvous"
        );
        let TypeDef::Ptr(pointee, 3) = self.types[self.type_of(counter).0 as usize] else {
            panic!("a pair barrier counter must point into TGSM")
        };
        assert_eq!(self.types[pointee.0 as usize], TypeDef::Int(32));
        assert!(
            !self.pair_barriers.iter().any(|&(old, _)| old == marker),
            "a marker registered twice"
        );
        self.pair_barriers.push((marker, counter));
    }

    /// Split each marker's block into an arrival prefix, an atomic poll
    /// loop and an acquire-fenced continuation. Existing instruction IDs
    /// stay valid, including phi operands and markers moved by an earlier
    /// split. Every old outgoing edge now originates at the continuation.
    pub(crate) fn expand_pair_barriers(&mut self) {
        if self.pair_barriers.is_empty() {
            return;
        }
        let barriers = std::mem::take(&mut self.pair_barriers);
        let i32t = self.int(32);
        let (zero, thirty_two, mask, lane_code, first_code) = (
            self.i32(0),
            self.i32(32),
            self.i32(PHASE_MASK),
            self.i32(111),
            self.i32(118),
        );
        let lane_ty = self.func_ty(i32t, vec![i32t]);
        self.ptr(lane_ty);
        let lane_index = self.function(
            "dx.op.waveGetLaneIndex",
            lane_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let first_ty = self.func_ty(i32t, vec![i32t, i32t]);
        self.ptr(first_ty);
        let read_first = self.function(
            "dx.op.waveReadLaneFirst.i32",
            first_ty,
            Some(Attr::NoUnwind),
            false,
        );
        for (marker, counter) in barriers {
            let V::Inst(marker) = marker else {
                unreachable!("checked when registered")
            };
            let (source, position) = self
                .blocks
                .iter()
                .enumerate()
                .find_map(|(block, body)| {
                    body.body
                        .iter()
                        .position(|&i| i == marker)
                        .map(|position| (block, position))
                })
                .expect("a pair barrier marker disappeared before expansion");
            let suffix = self.blocks[source].body.split_off(position + 1);
            let term = self.blocks[source]
                .term
                .take()
                .expect("pair barrier expansion requires a finished CFG");
            let fence = self.insts[marker as usize].clone();
            let arrive = self.new_block();
            let arrive_skip = self.new_block();
            let arrive_join = self.new_block();
            let poll = self.new_block();
            let read = self.new_block();
            let skip = self.new_block();
            let join = self.new_block();
            let continuation = self.new_block();

            // The marker remains the release fence. Each physical wave's
            // lane zero publishes 32 arrivals for its 32 guest lanes. The
            // two halves therefore advance this logical wave's counter by
            // exactly 64 using two atomics instead of 64.
            let lane = self.call(source, lane_index, vec![lane_code]);
            let first_lane = self.cmp(source, pred::EQ, lane, zero);
            self.terminate(source, Term::CondBr(first_lane, arrive, arrive_skip));
            let ticket = self.atomic(arrive, Rmw::Add, counter, thirty_two);
            self.terminate(arrive, Term::Br(arrive_join));
            self.terminate(arrive_skip, Term::Br(arrive_join));
            let ticket_phi = self.phi(arrive_join, i32t);
            self.set_phi(ticket_phi, vec![(ticket, arrive), (zero, arrive_skip)]);
            let ticket = self.call(arrive_join, read_first, vec![first_code, ticket_phi]);
            let phase = self.bin(arrive_join, Bin::And, ticket, mask);
            self.terminate(arrive_join, Term::Br(poll));

            // Only lane zero in each host wave performs the atomic
            // observation. The value is broadcast after reconvergence,
            // avoiding 32 contending atomic reads per polling iteration.
            self.terminate(poll, Term::CondBr(first_lane, read, skip));
            let observed = self.atomic(read, Rmw::Or, counter, zero);
            self.terminate(read, Term::Br(join));
            self.terminate(skip, Term::Br(join));
            let observed_phi = self.phi(join, i32t);
            self.set_phi(observed_phi, vec![(observed, read), (zero, skip)]);
            let observed = self.call(join, read_first, vec![first_code, observed_phi]);
            let observed_phase = self.bin(join, Bin::And, observed, mask);
            let ready = self.cmp(join, pred::NE, observed_phase, phase);
            // Both inputs are broadcast from lane zero and the phase is
            // identical for all 64 tickets. The branch is therefore uniform
            // within each host wave; an additional WaveAllTrue is redundant.
            self.terminate(join, Term::CondBr(ready, continuation, poll));

            self.push(continuation, fence.ty, fence.op);
            self.blocks[continuation].body.extend(suffix);
            self.terminate(continuation, term);

            // Include the source's own phis (a self-loop) and every
            // successor. Repeating this repair follows multiple markers
            // through successive continuations, in either marking order.
            for instruction in &mut self.insts {
                if let Op::Phi(incoming) = &mut instruction.op {
                    for (_, predecessor) in incoming {
                        if *predecessor == source {
                            *predecessor = continuation;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kit() -> (Module, usize, V, V) {
        let mut m = Module::default();
        let (void, i32t) = (m.void(), m.int(32));
        let main = m.func_ty(void, Vec::new());
        m.ptr(main);
        m.function("main", main, None, true);
        let counter = m.global("pair_counter", i32t, 3);
        let output = m.global("test_output", i32t, 3);
        let entry = m.new_block();
        (m, entry, counter, output)
    }

    fn fence(m: &mut Module, block: usize, mode: u32) -> V {
        let (void, i32t) = (m.void(), m.int(32));
        let ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(ty);
        let f = m.function("dx.op.barrier", ty, Some(Attr::NoDuplicate), false);
        let args = vec![m.i32(80), m.i32(mode)];
        m.call(block, f, args)
    }

    fn id(value: V) -> u32 {
        let V::Inst(i) = value else {
            panic!("expected instruction")
        };
        i
    }

    fn owner(m: &Module, value: V) -> usize {
        let i = id(value);
        m.blocks
            .iter()
            .position(|b| b.body.contains(&i) || b.phis.contains(&i))
            .unwrap()
    }

    fn incoming(m: &Module, phi: V) -> Vec<(V, usize)> {
        let Op::Phi(incoming) = &m.insts[id(phi) as usize].op else {
            panic!("expected phi")
        };
        incoming.clone()
    }

    fn fence_mode(m: &Module, instruction: u32) -> Option<i64> {
        let Op::Call(function, args) = &m.insts[instruction as usize].op else {
            return None;
        };
        (m.funcs[*function as usize].name == "dx.op.barrier")
            .then(|| m.int_value(args[1]))
            .flatten()
    }

    #[test]
    fn a_pair_barrier_preserves_suffix_ids_and_repairs_both_successor_phis() {
        let (mut m, entry, counter, output) = kit();
        let (i32t, zero, one) = (m.int(32), m.i32(0), m.i32(1));
        let before = m.load(entry, output);
        let marker = fence(&mut m, entry, 8);
        m.mark_pair_barrier(marker, counter);
        let after = m.bin(entry, Bin::Add, before, one);
        // An ordinary guest group barrier remains its original instruction.
        let group_barrier = fence(&mut m, entry, 9);
        let condition = m.cmp(entry, pred::NE, after, zero);
        let (left, right) = (m.new_block(), m.new_block());
        let a = m.phi(left, i32t);
        let b = m.phi(right, i32t);
        m.set_phi(a, vec![(after, entry)]);
        m.set_phi(b, vec![(before, entry)]);
        m.store(left, output, a);
        m.store(right, output, b);
        m.terminate(left, Term::Ret);
        m.terminate(right, Term::Ret);
        m.terminate(entry, Term::CondBr(condition, left, right));

        m.expand_pair_barriers();

        let continuation = owner(&m, after);
        assert_ne!(continuation, entry);
        assert_eq!(owner(&m, before), entry);
        assert_eq!(owner(&m, marker), entry);
        assert_eq!(owner(&m, group_barrier), continuation);
        assert_eq!(fence_mode(&m, id(group_barrier)), Some(9));
        assert_eq!(fence_mode(&m, m.blocks[continuation].body[0]), Some(8));
        assert_eq!(incoming(&m, a), [(after, continuation)]);
        assert_eq!(incoming(&m, b), [(before, continuation)]);
        assert!(matches!(m.blocks[continuation].term,
            Some(Term::CondBr(c, t, f)) if c == condition && t == left && f == right));
        assert!(!m.write().is_empty());
    }

    #[test]
    fn two_markers_in_one_block_work_in_either_registration_order() {
        for reverse in [false, true] {
            let (mut m, entry, counter, output) = kit();
            let (i32t, one) = (m.int(32), m.i32(1));
            let before = m.load(entry, output);
            let first = fence(&mut m, entry, 8);
            let middle = m.bin(entry, Bin::Add, before, one);
            m.store(entry, output, middle);
            let second = fence(&mut m, entry, 8);
            let after = m.bin(entry, Bin::Add, middle, one);
            let exit = m.new_block();
            let result = m.phi(exit, i32t);
            m.set_phi(result, vec![(after, entry)]);
            m.store(exit, output, result);
            m.terminate(entry, Term::Br(exit));
            m.terminate(exit, Term::Ret);
            let originals = m.insts.len();
            for marker in if reverse {
                [second, first]
            } else {
                [first, second]
            } {
                m.mark_pair_barrier(marker, counter);
            }

            m.expand_pair_barriers();

            assert_eq!(m.blocks.len(), 18);
            assert_eq!(owner(&m, first), entry);
            assert_eq!(owner(&m, second), owner(&m, middle));
            assert_ne!(owner(&m, middle), owner(&m, after));
            assert_eq!(incoming(&m, result), [(after, owner(&m, after))]);
            for i in 0..originals as u32 {
                assert_eq!(
                    m.blocks
                        .iter()
                        .map(|b| b.body.iter().chain(&b.phis).filter(|&&id| id == i).count())
                        .sum::<usize>(),
                    1,
                    "an original instruction must be moved exactly once: {i}"
                );
            }
            let sizes = (m.blocks.len(), m.insts.len());
            m.expand_pair_barriers();
            assert_eq!(
                (m.blocks.len(), m.insts.len()),
                sizes,
                "expansion is idempotent"
            );
            m.optimise(opt::ALL);
            assert!(!m.write().is_empty());
        }
    }

    #[test]
    fn a_barrier_inside_a_self_loop_repairs_the_headers_backedge_phi() {
        let (mut m, entry, counter, output) = kit();
        let (i32t, zero, one, limit) = (m.int(32), m.i32(0), m.i32(1), m.i32(3));
        let (header, exit) = (m.new_block(), m.new_block());
        m.terminate(entry, Term::Br(header));
        let value = m.phi(header, i32t);
        let marker = fence(&mut m, header, 8);
        m.mark_pair_barrier(marker, counter);
        let next = m.bin(header, Bin::Add, value, one);
        let again = m.cmp(header, pred::IULT, next, limit);
        m.set_phi(value, vec![(zero, entry), (next, header)]);
        m.terminate(header, Term::CondBr(again, header, exit));
        m.store(exit, output, next);
        m.terminate(exit, Term::Ret);

        m.expand_pair_barriers();

        let continuation = owner(&m, next);
        assert_eq!(owner(&m, value), header);
        assert_eq!(incoming(&m, value), [(zero, entry), (next, continuation)]);
        assert!(matches!(m.blocks[continuation].term,
            Some(Term::CondBr(c, t, f)) if c == again && t == header && f == exit));
        m.optimise(opt::ALL);
        assert!(!m.write().is_empty());
    }

    #[test]
    fn atomic_poll_and_leader_broadcast_survive_every_cleanup_pass() {
        let (mut m, entry, counter, _) = kit();
        let marker = fence(&mut m, entry, 8);
        m.mark_pair_barrier(marker, counter);
        m.terminate(entry, Term::Ret);
        m.expand_pair_barriers();
        m.optimise(opt::ALL);

        let atomic_blocks = |op| {
            let module = &m;
            module
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(block, b)| {
                    b.body
                        .iter()
                        .filter_map(move |&i| match &module.insts[i as usize].op {
                            Op::AtomicRmw(actual, pointer, value) if *actual == op => {
                                Some((block, *pointer, *value))
                            }
                            _ => None,
                        })
                })
                .collect::<Vec<_>>()
        };
        let adds = atomic_blocks(Rmw::Add);
        let polls = atomic_blocks(Rmw::Or);
        assert_eq!(adds.len(), 1);
        assert_eq!(polls.len(), 1);
        assert_eq!(
            (adds[0].0, adds[0].1, m.int_value(adds[0].2)),
            (adds[0].0, counter, Some(32))
        );
        assert_ne!(adds[0].0, entry, "only the host-wave leader arrives");
        let Some(Term::CondBr(_, arrival, skipped)) = m.blocks[entry].term else {
            panic!("lane zero must select the arrival path")
        };
        assert_eq!(arrival, adds[0].0);
        assert_ne!(arrival, skipped);
        assert!(m.blocks[entry].body.iter().any(|&i| {
            matches!(&m.insts[i as usize].op, Op::Call(function, args)
                if m.funcs[*function as usize].name == "dx.op.waveGetLaneIndex"
                    && m.int_value(args[0]) == Some(111))
        }));
        assert_eq!((polls[0].1, m.int_value(polls[0].2)), (counter, Some(0)));
        let read_first_count = m
            .blocks
            .iter()
            .flat_map(|block| &block.body)
            .filter(|&&i| {
                matches!(&m.insts[i as usize].op, Op::Call(function, _)
                    if m.funcs[*function as usize].name == "dx.op.waveReadLaneFirst.i32")
            })
            .count();
        assert_eq!(
            read_first_count, 2,
            "arrival and polling each broadcast one leader value"
        );
        // One lane performs the atomic read, then broadcasts it at the
        // reconvergence block before the uniform exit branch.
        let read = polls[0].0;
        assert_ne!(read, entry);
        let poll = m
            .blocks
            .iter()
            .position(
                |block| matches!(block.term, Some(Term::CondBr(_, a, b)) if a == read || b == read),
            )
            .expect("lane-zero poll branch");
        let join = m
            .blocks
            .iter()
            .position(|block| {
                matches!(block.term, Some(Term::CondBr(_, _, back)) if back == poll)
                    && block.body.iter().any(|&i| {
                        matches!(&m.insts[i as usize].op, Op::Call(function, args)
                            if m.funcs[*function as usize].name == "dx.op.waveReadLaneFirst.i32"
                                && m.int_value(args[0]) == Some(118))
                    })
            })
            .expect("leader-broadcast poll join");
        assert!(matches!(m.blocks[read].term, Some(Term::Br(b)) if b == join));
        let Some(Term::CondBr(ready, continuation, back)) = m.blocks[join].term else {
            panic!("the polling loop must keep its conditional exit")
        };
        assert_eq!(back, poll);
        assert!(matches!(
            &m.insts[id(ready) as usize].op,
            Op::Cmp(pred::NE, _, _)
        ));
        assert!(
            !m.blocks
                .iter()
                .flat_map(|block| &block.body)
                .any(|&i| matches!(&m.insts[i as usize].op, Op::Call(function, _)
                    if m.funcs[*function as usize].name == "dx.op.waveAllTrue")),
            "the leader broadcast already makes the polling predicate uniform"
        );
        assert!(m.blocks[join].body.iter().any(|&i| {
            matches!(&m.insts[i as usize].op, Op::Call(function, args)
                if m.funcs[*function as usize].name == "dx.op.waveReadLaneFirst.i32"
                    && m.funcs[*function as usize].attr == Some(Attr::NoUnwind)
                    && m.int_value(args[0]) == Some(118))
        }));
        assert_eq!(fence_mode(&m, m.blocks[entry].body[0]), Some(8));
        assert_eq!(fence_mode(&m, m.blocks[continuation].body[0]), Some(8));
        assert!(
            m.usage().wave_ops,
            "lane selection and leader broadcasts must retain the wave-ops feature flag"
        );
        assert!(!m.write().is_empty());
    }

    #[test]
    fn phase_counter_waits_for_both_wave32_leaders_and_recovers_across_u32_wrap() {
        for start in [0u32, 64, 0x7fff_ffc0, 0xffff_ffc0] {
            let mut counter = start;
            let lower_ticket = counter;
            counter = counter.wrapping_add(32);
            assert_eq!(lower_ticket & PHASE_MASK, start);
            assert_eq!(
                counter & PHASE_MASK,
                start,
                "one host-wave half cannot release a logical wave64"
            );

            let upper_ticket = counter;
            counter = counter.wrapping_add(32);
            assert_eq!(upper_ticket & PHASE_MASK, start);
            assert_ne!(
                counter & PHASE_MASK,
                start,
                "both host-wave leaders advance exactly one generation"
            );

            // The first half of the next generation cannot release itself.
            let next_phase = counter & PHASE_MASK;
            let next_lower_ticket = counter;
            counter = counter.wrapping_add(32);
            assert_eq!(next_lower_ticket & PHASE_MASK, next_phase);
            assert_eq!(counter & PHASE_MASK, next_phase);
            let next_upper_ticket = counter;
            counter = counter.wrapping_add(32);
            assert_eq!(next_upper_ticket & PHASE_MASK, next_phase);
            assert_ne!(counter & PHASE_MASK, next_phase);
        }
    }

    #[test]
    fn leader_poll_broadcasts_a_uniform_result_to_each_host_wave() {
        for start in [0u32, 0xffff_ffc0] {
            // The lower half has arrived but the upper half has not.
            let lower_observation = start.wrapping_add(32);
            let lower_ready = lower_observation & PHASE_MASK != start;
            assert!(!lower_ready);
            let lower_lanes = [lower_ready; 32];
            assert!(lower_lanes.iter().all(|&ready| ready == lower_ready));

            // The upper leader contributes the final 32 arrivals. Its
            // broadcast releases all lanes in that host wave, and the lower
            // leader's next poll observes the same completed generation.
            let completed = lower_observation.wrapping_add(32);
            let upper_ready = completed & PHASE_MASK != start;
            assert!(upper_ready);
            let upper_lanes = [upper_ready; 32];
            let next_lower_poll = [upper_ready; 32];
            assert!(upper_lanes.iter().all(|&ready| ready == upper_ready));
            assert!(next_lower_poll.iter().all(|&ready| ready == upper_ready));
        }
    }
}
