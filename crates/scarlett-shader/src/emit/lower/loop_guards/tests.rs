//! Proof boundaries for moving a rotated loop's limit to its conditional exit.
use super::*;

#[derive(Clone, Copy)]
enum Shape {
    Valid,
    MemoryPrefix,
    OtherLatch,
    LaneBranch,
}

fn branch(op: u32, at: usize, target: usize) -> u32 {
    let relative = i16::try_from(target as isize - at as isize - 1).unwrap();
    op | u32::from(relative as u16)
}

/// First entry skips the prefix. The conditional controller returns through
/// that prefix, whose fallthrough is a plain Jump back to the RPO header.
fn fixture(shape: Shape) -> Program {
    fixture_with_prefix(shape, &[0x87FE_C17E]) // s_and_b64 exec, exec, -1
}

fn fixture_with_prefix(shape: Shape, prefix_words: &[u32]) -> Program {
    let mut words = vec![0xBE82_0380]; // s_mov_b32 s2, 0
    let first = words.len();
    words.push(0); // first iteration skips the prefix
    let prefix = words.len();
    words.extend_from_slice(prefix_words);
    if matches!(shape, Shape::MemoryPrefix) {
        words.extend([0xD834_0000, 0x0000_0100]); // ds_write_b32 v0, v1
    }
    let header = words.len();
    words[first] = branch(0xBF82_0000, first, header);
    words.push(0x8002_8102); // s_add_u32 s2, s2, 1
    let op = if matches!(shape, Shape::LaneBranch) {
        words.push(0x7D88_0000); // v_cmp_gt_u32 vcc, s0, v0
        words.push(0xBE88_246A); // s_and_saveexec_b64 s[8:9], vcc
        0xBF89_0000 // s_cbranch_execnz
    } else {
        words.push(0xBF0A_0402); // s_cmp_lt_u32 s2, s4
        0xBF85_0000 // s_cbranch_scc1
    };
    let controller = words.len();
    words.push(branch(op, controller, prefix));
    if matches!(shape, Shape::OtherLatch) {
        // The controller's other edge is another continuing path, not an
        // exit: the natural loop must include BOTH latches when proving it.
        words.push(0xBF06_8006); // s_cmp_eq_u32 s6, 0
        let second = words.len();
        words.push(branch(0xBF85_0000, second, header));
    }
    words.push(0xBF81_0000); // s_endpgm
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    crate::ir::build(&code, true, 16).expect("minimal rotated GFX10 fixture")
}

/// A conventional while-loop: the header decides whether to enter the
/// body or take the forward exit, and the latch jumps directly back to the
/// header. Unlike the rotated fixture, the header branch is the limit point.
fn header_controlled_fixture(lane_branch: bool, barrier_inside: bool) -> Program {
    let mut words = vec![0xBE82_0380]; // s_mov_b32 s2, 0
    let header = words.len();
    let op = if lane_branch {
        words.push(0x7D88_0000); // v_cmp_gt_u32 vcc, s0, v0
        words.push(0xBE88_246A); // s_and_saveexec_b64 s[8:9], vcc
        0xBF89_0000 // s_cbranch_execnz
    } else {
        words.push(0xBF0A_0402); // s_cmp_lt_u32 s2, s4
        0xBF85_0000 // s_cbranch_scc1
    };
    let controller = words.len();
    words.push(0); // branch into body or forward exit
    let exit = words.len();
    words.push(0xBF81_0000); // s_endpgm
    let body = words.len();
    words.push(0x8002_8102); // s_add_u32 s2, s2, 1
    if barrier_inside {
        words.push(0xBF8A_0000); // s_barrier
    }
    words.push(0xBF068002); // s_cmp_eq_u32 s0, s2
    let diamond = words.len();
    words.push(0); // two harmless paths converge at the latch
    words.push(0x7E140280); // v_mov_b32 v10, 0
    let path_b_jump = words.len();
    words.push(0);
    let path_a = words.len();
    words.push(0x7E140281); // v_mov_b32 v10, 1
    let path_a_jump = words.len();
    words.push(0);
    let latch = words.len();
    words.push(0x7E0E050A); // v_readfirstlane_b32 s7, v10
    words.push(branch(0xBF820000, words.len(), header)); // s_branch header
    words[controller] = branch(op, controller, body);
    words[diamond] = branch(0xBF850000, diamond, path_a); // s_cbranch_scc1 path_a
    words[path_b_jump] = branch(0xBF820000, path_b_jump, latch);
    words[path_a_jump] = branch(0xBF820000, path_a_jump, latch);
    assert_eq!(exit, controller + 1);
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    crate::ir::build(&code, true, 16).expect("minimal header-controlled GFX10 loop")
}

const REGISTER_PREFIXES: [u32; 2] = [
    0xBE87_0306, // s_mov_b32 s7, s6
    0x7E0E_0500, // v_readfirstlane_b32 s7, v0
];

const ARITHMETIC_PREFIX: u32 = 0x8104_8104; // s_add_i32 s4, s4, 1

#[test]
fn rotated_read_only_constant_table_prefix_keeps_normal_exit() {
    // The full constant-table search prefix: increment the logical
    // element, compute its address, elect the first lane, read four
    // ordinary SGPRs, and copy one result to a VGPR.
    let words = [
        0x4A02_0281, 0x3404_0284, 0x4A04_04FF, 0x0000_04B0,
        0x7E00_0502, 0xF428_0004, 0x0000_0000, 0xBF8C_C07F,
        0x7E12_0202, 0x7E14_0201, 0x7E16_0200, 0xBF80_0000,
    ];
    let p=fixture_with_prefix(Shape::Valid,&words);
    let prefix=block_with(&p,"s_buffer_load_dwordx4");
    assert!(harmless_prefix(&p.blocks[prefix]));
    let result=plan(&p);
    assert_eq!(result.gates.len(),1);
    assert!(result.jumps.contains_key(&prefix));
    assert!(result.needs.is_empty());
    let mut invalid=p.clone();
    let load=invalid.blocks[prefix].insts.iter_mut()
        .find(|i|i.name()=="s_buffer_load_dwordx4").unwrap();
    load.writes[0].0=Reg::S(EXEC);
    assert!(!harmless_prefix(&invalid.blocks[prefix]));
    let unsafe_prefix=fixture_with_prefix(Shape::MemoryPrefix,&words);
    assert!(plan(&unsafe_prefix).jumps.is_empty());
}

#[test]
fn a_header_controlled_loop_uses_its_uniform_exit_branch() {
    let p = header_controlled_fixture(false, false);
    let header = block_with(&p, "s_cmp_lt_u32");
    let body = block_with(&p, "s_add_u32");
    let latch = block_with(&p, "v_readfirstlane_b32");
    let result = plan(&p);
    assert_eq!(result.gates.len(), 1);
    assert_eq!(result.jumps.len(), 1);
    assert!(result.needs.is_empty());
    let gate = result.jumps.get(&latch).expect("header-controlled latch");
    assert_eq!(
        (gate.header, gate.controller, gate.again),
        (header, header, body)
    );
}

#[test]
fn a_lane_divergent_header_loop_requests_wave_widening() {
    let p = header_controlled_fixture(true, false);
    let header = block_with(&p, "s_cbranch_execnz");
    let result = plan(&p);
    assert!(result.jumps.is_empty());
    assert!(result.gates.is_empty());
    assert_eq!(result.needs, [header]);
}

#[test]
fn a_header_controlled_loop_with_a_guest_barrier_inside_is_not_admitted() {
    let p = header_controlled_fixture(false, true);
    let result = plan(&p);
    assert!(result.jumps.is_empty());
    assert!(result.gates.is_empty());
    assert!(result.needs.is_empty());
}

fn register_prefix(p: &Program) -> usize {
    p.blocks
        .iter()
        .position(|b| b.insts.iter().any(|i| i.machine.offset == 8))
        .expect("the register prefix begins after the two entry instructions")
}

#[test]
fn a_rotated_register_copy_or_first_lane_prefix_uses_the_original_normal_exit() {
    for instruction in REGISTER_PREFIXES {
        let p = fixture_with_prefix(Shape::Valid, &[instruction]);
        let prefix = register_prefix(&p);
        let header = block_with(&p, "s_add_u32");
        assert!(matches!(p.blocks[prefix].exit, Exit::Jump(to) if to == header));
        let result = plan(&p);
        assert_eq!(result.gates.len(), 1);
        assert_eq!(result.jumps.len(), 1);
        assert!(result.needs.is_empty());
        let gate = result.jumps.get(&prefix).expect("ordinary scalar prefix");
        assert_eq!(
            (gate.header, gate.controller, gate.again),
            (header, header, prefix)
        );
    }
}

#[test]
fn a_rotated_scalar_increment_prefix_uses_the_original_normal_exit() {
    let p = fixture_with_prefix(Shape::Valid, &[ARITHMETIC_PREFIX]);
    let prefix = block_with(&p, "s_add_i32");
    let header = block_with(&p, "s_add_u32");
    assert!(matches!(p.blocks[prefix].exit, Exit::Jump(to) if to == header));
    let result = plan(&p);
    assert_eq!(result.gates.len(), 1);
    assert_eq!(result.jumps.len(), 1);
    assert!(result.needs.is_empty());
    let gate = result.jumps.get(&prefix).expect("scalar increment prefix");
    assert_eq!(
        (gate.header, gate.controller, gate.again),
        (header, header, prefix)
    );
}

#[test]
fn a_scalar_increment_prefix_must_not_write_control_registers() {
    for register in [106, 107, 108, 124, 125, EXEC, EXEC + 1, 128] {
        let mut p = fixture_with_prefix(Shape::Valid, &[ARITHMETIC_PREFIX]);
        let prefix = block_with(&p, "s_add_i32");
        let i = p.blocks[prefix]
            .insts
            .iter_mut()
            .find(|i| i.name() == "s_add_i32")
            .unwrap();
        let data = i
            .writes
            .iter_mut()
            .find(|(r, _)| matches!(r, Reg::S(c) if *c < 106))
            .expect("ordinary SGPR destination");
        data.0 = Reg::S(register);
        assert!(
            !harmless_prefix(&p.blocks[prefix]),
            "control destination {register}"
        );
    }
}

#[test]
fn a_scalar_increment_prefix_requires_wave_convergence_before_a_gate() {
    let p = fixture_with_prefix(Shape::LaneBranch, &[ARITHMETIC_PREFIX]);
    let prefix = block_with(&p, "s_add_i32");
    let result = plan(&p);
    assert!(result.jumps.is_empty());
    assert!(result.gates.is_empty());
    assert_eq!(result.needs, [prefix]);
}

#[test]
fn a_first_lane_prefix_must_not_write_exec_vcc_or_other_control_registers() {
    for register in [106, 107, 108, 124, 125, EXEC, EXEC + 1, 128] {
        let mut p = fixture_with_prefix(Shape::Valid, &[REGISTER_PREFIXES[1]]);
        let prefix = register_prefix(&p);
        let i = p.blocks[prefix]
            .insts
            .iter_mut()
            .find(|i| i.name() == "v_readfirstlane_b32")
            .unwrap();
        assert_eq!(i.writes.len(), 1);
        // Test the IR proof contract directly, without depending on which
        // special destinations the native decoder elects to normalize.
        i.writes[0].0 = Reg::S(register);
        assert!(
            !harmless_prefix(&p.blocks[prefix]),
            "control destination {register}"
        );
    }
}

#[test]
fn a_scalar_data_prefix_must_not_change_vcc_or_have_implicit_mask_effects() {
    for register in [106, 107, 108, 124, 125, 128] {
        let mut p = fixture_with_prefix(Shape::Valid, &[REGISTER_PREFIXES[0]]);
        let prefix = register_prefix(&p);
        let i = p.blocks[prefix]
            .insts
            .iter_mut()
            .find(|i| i.name() == "s_mov_b32")
            .unwrap();
        i.writes[0].0 = Reg::S(register);
        assert!(
            !harmless_prefix(&p.blocks[prefix]),
            "control destination {register}"
        );
    }
    for instruction in REGISTER_PREFIXES {
        let mut p = fixture_with_prefix(Shape::Valid, &[instruction]);
        let prefix = register_prefix(&p);
        let i = &mut p.blocks[prefix].insts[0];
        let value = i.writes[0].1;
        i.writes.push((Reg::Scc, value));
        assert!(
            !harmless_prefix(&p.blocks[prefix]),
            "an implicit condition side effect"
        );
    }
}

#[test]
fn a_register_prefix_keeps_memory_and_guest_barrier_refusals() {
    for instruction in REGISTER_PREFIXES {
        for p in [
            fixture_with_prefix(Shape::MemoryPrefix, &[instruction]),
            fixture_with_prefix(Shape::Valid, &[instruction, 0xBF8A_0000]), // s_barrier
        ] {
            let result = plan(&p);
            assert!(result.jumps.is_empty());
            assert!(result.gates.is_empty());
            assert!(
                result.needs.is_empty(),
                "widening does not waive prefix effects"
            );
        }
    }
}

#[test]
fn a_register_prefix_still_requires_a_unique_entry_and_a_real_loop_exit() {
    for instruction in REGISTER_PREFIXES {
        let p = fixture_with_prefix(Shape::OtherLatch, &[instruction]);
        let result = plan(&p);
        assert!(result.jumps.is_empty());
        assert!(result.gates.is_empty());
        assert!(result.needs.is_empty());

        let mut p = fixture_with_prefix(Shape::Valid, &[instruction]);
        let mut st = crate::structure::structure(&p).unwrap();
        let prefix = register_prefix(&p);
        let header = block_with(&p, "s_add_u32");
        let LaneExit::Branch { when, .. } = st.exits[header] else {
            panic!("conditional controller");
        };
        p.blocks[0].exit = Exit::Branch {
            taken: prefix,
            not_taken: header,
        };
        p.blocks[prefix].preds.push(0);
        st.exits[0] = LaneExit::Branch {
            when,
            taken: prefix,
            not_taken: header,
        };
        let result = rotated_guards(&p, &st);
        assert!(result.jumps.is_empty());
        assert!(result.gates.is_empty());
        assert!(result.needs.is_empty());
    }
}

#[test]
fn a_register_prefix_requires_wave_convergence_before_admitting_a_gate() {
    for instruction in REGISTER_PREFIXES {
        let p = fixture_with_prefix(Shape::LaneBranch, &[instruction]);
        let prefix = register_prefix(&p);
        let result = plan(&p);
        assert!(result.jumps.is_empty());
        assert!(result.gates.is_empty());
        assert_eq!(result.needs, [prefix]);
    }
}

fn block_with(p: &Program, name: &str) -> usize {
    p.blocks
        .iter()
        .position(|b| b.insts.iter().any(|i| i.name() == name))
        .unwrap_or_else(|| panic!("fixture has no {name}"))
}

fn plan(p: &Program) -> RotatedGuards {
    let st = crate::structure::structure(p).expect("rotated fixture structure");
    rotated_guards(p, &st)
}

#[test]
fn a_rotated_exec_prefix_uses_its_conditional_controller() {
    let p = fixture(Shape::Valid);
    let prefix = block_with(&p, "s_and_b64");
    let header = block_with(&p, "s_add_u32");
    assert!(matches!(p.blocks[prefix].exit, Exit::Jump(to) if to == header));
    let result = plan(&p);
    assert_eq!(result.jumps.len(), 1);
    assert_eq!(result.gates.len(), 1);
    assert!(result.needs.is_empty());
    let gate = result
        .jumps
        .get(&prefix)
        .expect("proved plain-Jump backedge");
    assert_eq!(
        (gate.header, gate.jump, gate.controller, gate.again),
        (header, prefix, header, prefix)
    );
    assert_eq!(result.gates[&header].jump, prefix);
}

#[test]
fn a_memory_effect_in_the_prefix_cannot_be_skipped_by_the_limit() {
    let p = fixture(Shape::MemoryPrefix);
    let prefix = block_with(&p, "s_and_b64");
    assert!(
        p.blocks[prefix]
            .insts
            .iter()
            .any(|i| i.name() == "ds_write_b32")
    );
    let result = plan(&p);
    assert!(result.jumps.is_empty());
    assert!(result.gates.is_empty());
    assert!(
        result.needs.is_empty(),
        "widening cannot make a memory effect harmless"
    );
}

#[test]
fn an_alternate_entry_into_the_prefix_has_no_single_controller() {
    let mut p = fixture(Shape::Valid);
    let mut st = crate::structure::structure(&p).expect("valid base structure");
    let prefix = block_with(&p, "s_and_b64");
    let header = block_with(&p, "s_add_u32");
    // Test the proof's graph contract directly, after ISA canonicalization:
    // an ISA parser may legally clone an irreducible prefix before this pass.
    // Preserve the existing entry->header edge, add entry->prefix, and use
    // an already known uniform predicate for that new structural branch.
    assert!(matches!(p.blocks[0].exit, Exit::Jump(to) if to == header));
    let LaneExit::Branch { when, .. } = st.exits[header] else {
        panic!("the base header must be its conditional controller");
    };
    p.blocks[0].exit = Exit::Branch {
        taken: prefix,
        not_taken: header,
    };
    p.blocks[prefix].preds.push(0);
    st.exits[0] = LaneExit::Branch {
        when,
        taken: prefix,
        not_taken: header,
    };
    assert_eq!(p.blocks[prefix].preds.len(), 2);
    let result = rotated_guards(&p, &st);
    assert!(result.jumps.is_empty());
    assert!(result.gates.is_empty());
    assert!(result.needs.is_empty());
}

#[test]
fn another_latch_is_not_mistaken_for_a_normal_loop_exit() {
    let p = fixture(Shape::OtherLatch);
    let header = block_with(&p, "s_add_u32");
    assert_eq!(
        p.blocks[header].preds.len(),
        3,
        "entry and two loop latches"
    );
    let result = plan(&p);
    assert!(result.jumps.is_empty());
    assert!(result.gates.is_empty());
    assert!(
        result.needs.is_empty(),
        "all-latch loop membership is a structural refusal"
    );
}

#[test]
fn a_lane_controller_requires_proven_wave_widening_before_a_gate() {
    let p = fixture(Shape::LaneBranch);
    let prefix = block_with(&p, "s_and_b64");
    let result = plan(&p);
    assert!(result.jumps.is_empty());
    assert!(result.gates.is_empty());
    assert_eq!(result.needs, [prefix]);
}

#[test]
fn an_outer_loop_backedge_cannot_replace_the_inner_normal_exit() {
    // Outer H branches to inner h or done. Inner h is its own controller:
    // one edge returns through the harmless prefix, the other back to H.
    // H lies outside loop(h), but its own counter/PHI edge must still run.
    let words: [u32; 10] = [
        0xBE83_0380, // entry: s_mov_b32 s3, 0
        0xBF82_0000, // s_branch H
        0xBF0A_0503, // H: s_cmp_lt_u32 s3, s5
        0xBF84_0005, // s_cbranch_scc0 done
        0x8002_8102, // h: s_add_u32 s2, s2, 1
        0xBF0A_0402, // s_cmp_lt_u32 s2, s4
        0xBF84_FFFB, // s_cbranch_scc0 H: an OUTER backedge
        0x87FE_C17E, // prefix: s_and_b64 exec, exec, -1
        0xBF82_FFFB, // s_branch h: the INNER backedge
        0xBF81_0000, // done: s_endpgm
    ];
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let p = crate::ir::build(&code, true, 16).expect("nested rotated fixture");
    let prefix = block_with(&p, "s_and_b64");
    let inner = block_with(&p, "s_add_u32");
    assert!(matches!(p.blocks[prefix].exit, Exit::Jump(to) if to == inner));
    let result = plan(&p);
    assert!(result.jumps.is_empty());
    assert!(result.gates.is_empty());
    assert!(
        result.needs.is_empty(),
        "widening cannot replace the outer counter edge"
    );
}
