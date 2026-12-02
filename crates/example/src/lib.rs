//! Example integration tests for the OpenVM RISC-V F extension.
//!
//! These tests construct OpenVM instructions directly (bypassing ELF
//! compilation) and execute them through the VM interpreter, verifying
//! that FMUL.S and FADD.S produce correct IEEE 754 results.

#![allow(unexpected_cfgs, dead_code)]

use openvm_circuit::arch::{VmExecutor, VmState};
use openvm_instructions::{
    exe::{SparseMemoryImage, VmExe},
    instruction::Instruction,
    program::Program,
    riscv::{RV32_MEMORY_AS, RV32_REGISTER_AS},
    LocalOpcode, SystemOpcode, VmOpcode,
};
use openvm_rv32f_circuit::Rv32FConfig;
use openvm_rv32f_guest::RoundingMode;
use openvm_rv32f_transpiler::FpOpcode;
use openvm_stark_sdk::{
    openvm_stark_backend::p3_field::PrimeCharacteristicRing, p3_baby_bear::BabyBear,
};

type F = BabyBear;

/// Address space for FP registers — AS 1 (integer registers) for Zfinx.
const FP_AS: u32 = RV32_REGISTER_AS;
fn write_fp_reg(mem: &mut SparseMemoryImage, reg_idx: u32, val: f32) {
    let offset = reg_idx * 4;
    for (i, byte) in val.to_le_bytes().iter().enumerate() {
        mem.insert((FP_AS, offset + i as u32), *byte);
    }
}

fn read_fp_reg(state: &VmState<F>, reg_idx: u32) -> f32 {
    let offset = reg_idx * 4;
    let bytes: [u8; 4] = unsafe { state.memory.read::<u8, 4>(FP_AS, offset) };
    f32::from_le_bytes(bytes)
}

fn terminate() -> Instruction<F> {
    Instruction {
        opcode: SystemOpcode::TERMINATE.global_opcode(),
        ..Default::default()
    }
}

fn fmul_s(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FMUL_S.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::from_usize(4 * rs2 as usize),
        F::from_u32(FP_AS),
        F::from_u32(FP_AS),
        F::ZERO,
        F::ZERO,
    )
}

fn fadd_s(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FADD_S.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::from_usize(4 * rs2 as usize),
        F::from_u32(FP_AS),
        F::from_u32(FP_AS),
        F::ZERO,
        F::ZERO,
    )
}

fn fsub_s(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FSUB_S.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::from_usize(4 * rs2 as usize),
        F::from_u32(FP_AS),
        F::from_u32(FP_AS),
        F::ZERO,
        F::ZERO,
    )
}

fn fdiv_s(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FDIV_S.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::from_usize(4 * rs2 as usize),
        F::from_u32(FP_AS),
        F::from_u32(FP_AS),
        F::ZERO,
        F::ZERO,
    )
}

fn fsgnj_s(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FSGNJ_S.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::from_usize(4 * rs2 as usize),
        F::from_u32(FP_AS),
        F::from_u32(FP_AS),
        F::ZERO,
        F::ZERO,
    )
}

fn fsgnjn_s(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FSGNJN_S.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::from_usize(4 * rs2 as usize),
        F::from_u32(FP_AS),
        F::from_u32(FP_AS),
        F::ZERO,
        F::ZERO,
    )
}

fn fsgnjx_s(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FSGNJX_S.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::from_usize(4 * rs2 as usize),
        F::from_u32(FP_AS),
        F::from_u32(FP_AS),
        F::ZERO,
        F::ZERO,
    )
}

fn fmin_s(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FMIN_S.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::from_usize(4 * rs2 as usize),
        F::from_u32(FP_AS),
        F::from_u32(FP_AS),
        F::ZERO,
        F::ZERO,
    )
}

fn fmax_s(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FMAX_S.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::from_usize(4 * rs2 as usize),
        F::from_u32(FP_AS),
        F::from_u32(FP_AS),
        F::ZERO,
        F::ZERO,
    )
}

fn feq_s(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FEQ_S.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::from_usize(4 * rs2 as usize),
        F::from_u32(FP_AS),
        F::from_u32(FP_AS),
        F::ZERO,
        F::ZERO,
    )
}

fn flt_s(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FLT_S.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::from_usize(4 * rs2 as usize),
        F::from_u32(FP_AS),
        F::from_u32(FP_AS),
        F::ZERO,
        F::ZERO,
    )
}

fn fle_s(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FLE_S.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::from_usize(4 * rs2 as usize),
        F::from_u32(FP_AS),
        F::from_u32(FP_AS),
        F::ZERO,
        F::ZERO,
    )
}

/// Unary FP instruction with a single source register (fclass / fcvt).
fn fp_unary(opcode: FpOpcode, rd: u32, rs1: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(opcode.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::ZERO,
        F::from_u32(FP_AS),
        F::from_u32(FP_AS),
        F::ZERO,
        F::ZERO,
    )
}

fn fclass_s(rd: u32, rs1: u32) -> Instruction<F> {
    fp_unary(FpOpcode::FCLASS_S, rd, rs1)
}

/// fcvt.w.s (RTZ, the C cast).
fn fcvt_w_s(rd: u32, rs1: u32) -> Instruction<F> {
    fp_unary(FpOpcode::FCVT_W_S, rd, rs1)
}

/// fcvt.wu.s (RTZ, the C cast).
fn fcvt_wu_s(rd: u32, rs1: u32) -> Instruction<F> {
    fp_unary(FpOpcode::FCVT_WU_S, rd, rs1)
}

/// fcvt.s.w (RNE, the C cast).
fn fcvt_s_w(rd: u32, rs1: u32) -> Instruction<F> {
    fp_unary(FpOpcode::FCVT_S_W, rd, rs1)
}

/// fcvt.s.wu (RNE, the C cast).
fn fcvt_s_wu(rd: u32, rs1: u32) -> Instruction<F> {
    fp_unary(FpOpcode::FCVT_S_WU, rd, rs1)
}

/// `fcvt.w.s` / `fcvt.wu.s` under an explicit rounding mode.
fn fcvt_f2i(rd: u32, rs1: u32, is_wu: bool, mode: RoundingMode) -> Instruction<F> {
    fp_unary(FpOpcode::fcvt_f2i(mode, is_wu), rd, rs1)
}

/// `fcvt.s.w` / `fcvt.s.wu` under an explicit rounding mode.
fn fcvt_i2f(rd: u32, rs1: u32, is_wu: bool, mode: RoundingMode) -> Instruction<F> {
    fp_unary(FpOpcode::fcvt_i2f(mode, is_wu), rd, rs1)
}

const ALL_F2I: [(bool, RoundingMode); 10] = [
    (false, RoundingMode::Rne),
    (true, RoundingMode::Rne),
    (false, RoundingMode::Rtz),
    (true, RoundingMode::Rtz),
    (false, RoundingMode::Rdn),
    (true, RoundingMode::Rdn),
    (false, RoundingMode::Rup),
    (true, RoundingMode::Rup),
    (false, RoundingMode::Rmm),
    (true, RoundingMode::Rmm),
];
const ALL_I2F: [(bool, RoundingMode); 10] = [
    (false, RoundingMode::Rne),
    (true, RoundingMode::Rne),
    (false, RoundingMode::Rtz),
    (true, RoundingMode::Rtz),
    (false, RoundingMode::Rdn),
    (true, RoundingMode::Rdn),
    (false, RoundingMode::Rup),
    (true, RoundingMode::Rup),
    (false, RoundingMode::Rmm),
    (true, RoundingMode::Rmm),
];

fn fsqrt_s(rd: u32, rs1: u32) -> Instruction<F> {
    fp_unary(FpOpcode::FSQRT_S, rd, rs1)
}

/// FMV.X.S: move FP register bits to integer register.
/// Operand layout: a=integer rd, b=FP rs1, c=0, d=integer AS, e=FP AS.
fn fmv_x_s(rd: u32, rs1: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FMV_X_S.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::ZERO,
        F::from_u32(RV32_REGISTER_AS), // d: integer register AS
        F::from_u32(FP_AS),            // e: FP register AS
        F::ZERO,
        F::ZERO,
    )
}

/// FMV.S.X: move integer register bits to FP register.
/// Operand layout: a=FP rd, b=integer rs1, c=0, d=FP AS, e=integer AS.
fn fmv_s_x(rd: u32, rs1: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FMV_S_X.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::ZERO,
        F::from_u32(FP_AS),            // d: FP register AS
        F::from_u32(RV32_REGISTER_AS), // e: integer register AS
        F::ZERO,
        F::ZERO,
    )
}

/// FLW: load a float from memory into an FP register.
/// Operand layout: a=FP rd, b=integer base (AS 1), c=imm, d=FP AS, e=memory AS.
fn flw(rd: u32, base: u32, imm: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FLW.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * base as usize),
        F::from_u32(imm),
        F::from_u32(FP_AS),
        F::from_u32(RV32_MEMORY_AS),
        F::ZERO,
        F::ZERO,
    )
}

/// FLW in F-extension mode: FP register in AS `fp_as`.
fn flw_f(rd: u32, base: u32, imm: u32, fp_as: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FLW.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * base as usize),
        F::from_u32(imm),
        F::from_u32(fp_as),
        F::from_u32(RV32_MEMORY_AS),
        F::ZERO,
        F::ZERO,
    )
}

/// FSW: store a float from an FP register to memory.
/// Operand layout: a=integer base (AS 1), b=FP source, c=imm, d=memory AS, e=FP AS.
fn fsw(base: u32, rs2: u32, imm: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FSW.global_opcode_usize()),
        F::from_usize(4 * base as usize),
        F::from_usize(4 * rs2 as usize),
        F::from_u32(imm),
        F::from_u32(RV32_MEMORY_AS),
        F::from_u32(FP_AS),
        F::ONE, // store indicator
        F::ZERO,
    )
}

/// FSW in F-extension mode: FP source in AS `fp_as`.
fn fsw_f(base: u32, rs2: u32, imm: u32, fp_as: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FSW.global_opcode_usize()),
        F::from_usize(4 * base as usize),
        F::from_usize(4 * rs2 as usize),
        F::from_u32(imm),
        F::from_u32(RV32_MEMORY_AS),
        F::from_u32(fp_as),
        F::ONE, // store indicator
        F::ZERO,
    )
}

/// FMV.X.S in F-extension mode: FP register (AS `fp_as`) -> integer register (AS 1).
/// Operand layout: a = int rd, b = FP rs1, c = 0, d = int AS, e = FP AS.
fn fmv_x_s_f(rd: u32, rs1: u32, fp_as: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FMV_X_S.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::ZERO,
        F::from_u32(RV32_REGISTER_AS), // d: integer register AS
        F::from_u32(fp_as),            // e: FP register AS
        F::ZERO,
        F::ZERO,
    )
}

/// FMV.S.X in F-extension mode: integer register (AS 1) -> FP register (AS `fp_as`).
/// Operand layout: a = FP rd, b = int rs1, c = 0, d = FP AS, e = int AS.
fn fmv_s_x_f(rd: u32, rs1: u32, fp_as: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(FpOpcode::FMV_S_X.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::ZERO,
        F::from_u32(fp_as),            // d: FP register AS
        F::from_u32(RV32_REGISTER_AS), // e: integer register AS
        F::ZERO,
        F::ZERO,
    )
}

/// Ternary FP instruction (fused multiply-add family): rd, rs1, rs2, rs3.
/// Operand layout: a=rd, b=rs1, c=rs2, d=rs3, e=address space.
fn fp_ternary(opcode: FpOpcode, rd: u32, rs1: u32, rs2: u32, rs3: u32) -> Instruction<F> {
    Instruction::new(
        VmOpcode::from_usize(opcode.global_opcode_usize()),
        F::from_usize(4 * rd as usize),
        F::from_usize(4 * rs1 as usize),
        F::from_usize(4 * rs2 as usize),
        F::from_usize(4 * rs3 as usize),
        F::from_u32(FP_AS),
        F::ZERO,
        F::ZERO,
    )
}

fn fmadd_s(rd: u32, rs1: u32, rs2: u32, rs3: u32) -> Instruction<F> {
    fp_ternary(FpOpcode::FMADD_S, rd, rs1, rs2, rs3)
}

fn fmsub_s(rd: u32, rs1: u32, rs2: u32, rs3: u32) -> Instruction<F> {
    fp_ternary(FpOpcode::FMSUB_S, rd, rs1, rs2, rs3)
}

fn fnmsub_s(rd: u32, rs1: u32, rs2: u32, rs3: u32) -> Instruction<F> {
    fp_ternary(FpOpcode::FNMSUB_S, rd, rs1, rs2, rs3)
}

fn fnmadd_s(rd: u32, rs1: u32, rs2: u32, rs3: u32) -> Instruction<F> {
    fp_ternary(FpOpcode::FNMADD_S, rd, rs1, rs2, rs3)
}

fn run_program(instructions: Vec<Instruction<F>>, init_memory: SparseMemoryImage) -> VmState<F> {
    let program = Program::new_without_debug_infos(&instructions, 0);
    let exe = VmExe::new(program).with_init_memory(init_memory);
    let executor = VmExecutor::new(Rv32FConfig::default()).expect("failed to create executor");
    let instance = executor.instance(&exe).expect("failed to create instance");
    instance.execute(vec![], None).expect("execution failed")
}

#[test]
fn test_fmul_basic() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 3.0);
    write_fp_reg(&mut mem, 2, 4.0);

    let state = run_program(vec![fmul_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), 12.0);
}

#[test]
fn test_fmul_fractions() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 1.5);
    write_fp_reg(&mut mem, 2, 2.5);

    let state = run_program(vec![fmul_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), 3.75);
}

#[test]
fn test_fmul_negative() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, -3.0);
    write_fp_reg(&mut mem, 2, 7.0);

    let state = run_program(vec![fmul_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), -21.0);
}

#[test]
fn test_fadd_basic() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 1.5);
    write_fp_reg(&mut mem, 2, 2.5);

    let state = run_program(vec![fadd_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), 4.0);
}

#[test]
fn test_fadd_negative() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 10.0);
    write_fp_reg(&mut mem, 2, -3.0);

    let state = run_program(vec![fadd_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), 7.0);
}

#[test]
fn test_chained_mul_add() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 3.0);
    write_fp_reg(&mut mem, 2, 4.0);
    write_fp_reg(&mut mem, 3, 5.0);

    let state = run_program(
        vec![
            fmul_s(0, 1, 2), // f0 = 12.0
            fadd_s(4, 0, 3), // f4 = 17.0
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg(&state, 0), 12.0);
    assert_eq!(read_fp_reg(&state, 4), 17.0);
}

#[test]
fn test_dot_product_3() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 1.0);
    write_fp_reg(&mut mem, 2, 2.0);
    write_fp_reg(&mut mem, 3, 3.0);
    write_fp_reg(&mut mem, 4, 4.0);
    write_fp_reg(&mut mem, 5, 5.0);
    write_fp_reg(&mut mem, 6, 6.0);

    let state = run_program(
        vec![
            fmul_s(0, 1, 4), // f0 = 4
            fmul_s(7, 2, 5), // f7 = 10
            fadd_s(0, 0, 7), // f0 = 14
            fmul_s(7, 3, 6), // f7 = 18
            fadd_s(0, 0, 7), // f0 = 32
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg(&state, 0), 32.0);
}

#[test]
fn test_fmul_preserves_inputs() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 3.5);
    write_fp_reg(&mut mem, 2, 2.5);

    let state = run_program(vec![fmul_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 1), 3.5);
    assert_eq!(read_fp_reg(&state, 2), 2.5);
    assert_eq!(read_fp_reg(&state, 0), 3.5 * 2.5);
}

// ════════════════════════════════════════════════════════════════════════════
// FMIN.S / FMAX.S execution tests
// ════════════════════════════════════════════════════════════════════════════

const CANONICAL_NAN: u32 = 0x7FC0_0000;

fn write_fp_reg_bits(mem: &mut SparseMemoryImage, reg_idx: u32, bits: u32) {
    let offset = reg_idx * 4;
    for (i, byte) in bits.to_le_bytes().iter().enumerate() {
        mem.insert((FP_AS, offset + i as u32), *byte);
    }
}

fn read_fp_reg_bits(state: &VmState<F>, reg_idx: u32) -> u32 {
    let offset = reg_idx * 4;
    let bytes: [u8; 4] = unsafe { state.memory.read::<u8, 4>(FP_AS, offset) };
    u32::from_le_bytes(bytes)
}

fn write_int_reg_bits(mem: &mut SparseMemoryImage, reg_idx: u32, bits: u32) {
    let offset = reg_idx * 4;
    for (i, byte) in bits.to_le_bytes().iter().enumerate() {
        mem.insert((RV32_REGISTER_AS, offset + i as u32), *byte);
    }
}

fn read_int_reg_bits(state: &VmState<F>, reg_idx: u32) -> u32 {
    let offset = reg_idx * 4;
    let bytes: [u8; 4] = unsafe { state.memory.read::<u8, 4>(RV32_REGISTER_AS, offset) };
    u32::from_le_bytes(bytes)
}

#[test]
fn test_fmin_basic() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 3.0);
    write_fp_reg(&mut mem, 2, 4.0);

    let state = run_program(vec![fmin_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), 3.0);
}

#[test]
fn test_fmax_basic() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 3.0);
    write_fp_reg(&mut mem, 2, 4.0);

    let state = run_program(vec![fmax_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), 4.0);
}

#[test]
fn test_fmin_negative() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, -3.0);
    write_fp_reg(&mut mem, 2, 7.0);

    let state = run_program(vec![fmin_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), -3.0);
}

#[test]
fn test_fmax_negative() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, -3.0);
    write_fp_reg(&mut mem, 2, -7.0);

    let state = run_program(vec![fmax_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), -3.0);
}

#[test]
fn test_fmin_nan_first() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg_bits(&mut mem, 1, CANONICAL_NAN);
    write_fp_reg(&mut mem, 2, 2.0);

    let state = run_program(vec![fmin_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), 2.0);
}

#[test]
fn test_fmax_nan_second() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 1.5);
    write_fp_reg_bits(&mut mem, 2, CANONICAL_NAN);

    let state = run_program(vec![fmax_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), 1.5);
}

#[test]
fn test_fminmax_both_nan() {
    let snan = 0x7FA0_0001u32;
    let mut mem = SparseMemoryImage::new();
    write_fp_reg_bits(&mut mem, 1, CANONICAL_NAN);
    write_fp_reg_bits(&mut mem, 2, snan);

    let state = run_program(
        vec![
            fmin_s(0, 1, 2), // f0 = canonical NaN
            fmax_s(3, 1, 2), // f3 = canonical NaN
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg_bits(&state, 0), CANONICAL_NAN);
    assert_eq!(read_fp_reg_bits(&state, 3), CANONICAL_NAN);
}

#[test]
fn test_fmin_signed_zero() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg_bits(&mut mem, 1, 0x0000_0000); // +0.0
    write_fp_reg_bits(&mut mem, 2, 0x8000_0000); // -0.0

    let state = run_program(vec![fmin_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg_bits(&state, 0), 0x8000_0000); // -0.0
}

#[test]
fn test_fmax_signed_zero() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg_bits(&mut mem, 1, 0x8000_0000); // -0.0
    write_fp_reg_bits(&mut mem, 2, 0x0000_0000); // +0.0

    let state = run_program(vec![fmax_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg_bits(&state, 0), 0x0000_0000); // +0.0
}

#[test]
fn test_fminmax_chained() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 5.0);
    write_fp_reg(&mut mem, 2, -2.0);
    write_fp_reg(&mut mem, 3, 3.5);

    let state = run_program(
        vec![
            fmin_s(0, 1, 2), // f0 = -2.0
            fmax_s(4, 0, 3), // f4 = 3.5
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg(&state, 0), -2.0);
    assert_eq!(read_fp_reg(&state, 4), 3.5);
}

// ════════════════════════════════════════════════════════════════════════════
// FEQ.S / FLT.S / FLE.S execution tests
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn test_feq_equal() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 2.0);
    write_fp_reg(&mut mem, 2, 2.0);

    let state = run_program(vec![feq_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg_bits(&state, 0), 1);
}

#[test]
fn test_feq_not_equal() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 2.0);
    write_fp_reg(&mut mem, 2, 3.0);

    let state = run_program(vec![feq_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg_bits(&state, 0), 0);
}

#[test]
fn test_flt_true() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, -1.0);
    write_fp_reg(&mut mem, 2, 1.0);

    let state = run_program(vec![flt_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg_bits(&state, 0), 1);
}

#[test]
fn test_flt_false_when_equal() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 1.0);
    write_fp_reg(&mut mem, 2, 1.0);

    let state = run_program(vec![flt_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg_bits(&state, 0), 0);
}

#[test]
fn test_fle_true_when_equal() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 1.0);
    write_fp_reg(&mut mem, 2, 1.0);

    let state = run_program(vec![fle_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg_bits(&state, 0), 1);
}

#[test]
fn test_fle_false() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 1.0);
    write_fp_reg(&mut mem, 2, -1.0);

    let state = run_program(vec![fle_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg_bits(&state, 0), 0);
}

#[test]
fn test_fcmp_signed_zero() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg_bits(&mut mem, 1, 0x8000_0000); // -0.0
    write_fp_reg_bits(&mut mem, 2, 0x0000_0000); // +0.0

    let state = run_program(
        vec![
            feq_s(0, 1, 2), // -0.0 == +0.0 -> 1
            flt_s(3, 1, 2), // -0.0 < +0.0  -> 0
            fle_s(4, 1, 2), // -0.0 <= +0.0 -> 1
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg_bits(&state, 0), 1);
    assert_eq!(read_fp_reg_bits(&state, 3), 0);
    assert_eq!(read_fp_reg_bits(&state, 4), 1);
}

#[test]
fn test_fcmp_nan_is_false() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg_bits(&mut mem, 1, CANONICAL_NAN);
    write_fp_reg(&mut mem, 2, 1.0);

    let state = run_program(
        vec![
            feq_s(0, 1, 2), // NaN == 1.0 -> 0
            flt_s(3, 1, 2), // NaN < 1.0  -> 0
            fle_s(4, 2, 1), // 1.0 <= NaN -> 0
            feq_s(5, 1, 1), // NaN == NaN -> 0
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg_bits(&state, 0), 0);
    assert_eq!(read_fp_reg_bits(&state, 3), 0);
    assert_eq!(read_fp_reg_bits(&state, 4), 0);
    assert_eq!(read_fp_reg_bits(&state, 5), 0);
}

#[test]
fn test_fcmp_infinity() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, f32::INFINITY);
    write_fp_reg(&mut mem, 2, 1.0);

    let state = run_program(
        vec![
            flt_s(0, 1, 2), // inf < 1.0  -> 0
            fle_s(3, 2, 1), // 1.0 <= inf -> 1
            feq_s(4, 1, 1), // inf == inf -> 1
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg_bits(&state, 0), 0);
    assert_eq!(read_fp_reg_bits(&state, 3), 1);
    assert_eq!(read_fp_reg_bits(&state, 4), 1);
}

#[test]
fn test_fcmp_chained() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 5.0);
    write_fp_reg(&mut mem, 2, -2.0);
    write_fp_reg(&mut mem, 3, -2.0);

    let state = run_program(
        vec![
            flt_s(0, 1, 2), // 5.0 < -2.0   -> 0
            fle_s(4, 2, 3), // -2.0 <= -2.0 -> 1
            feq_s(5, 2, 3), // -2.0 == -2.0 -> 1
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg_bits(&state, 0), 0);
    assert_eq!(read_fp_reg_bits(&state, 4), 1);
    assert_eq!(read_fp_reg_bits(&state, 5), 1);
}

// ════════════════════════════════════════════════════════════════════════════
// FCLASS.S execution tests
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn test_fclass_categories() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 1.5); // +normal
    write_fp_reg(&mut mem, 2, -1.5); // -normal
    write_fp_reg(&mut mem, 3, f32::INFINITY);
    write_fp_reg(&mut mem, 4, f32::NEG_INFINITY);
    write_fp_reg_bits(&mut mem, 5, 0x0000_0000); // +0
    write_fp_reg_bits(&mut mem, 6, 0x8000_0000); // -0
    write_fp_reg_bits(&mut mem, 7, 0x0000_0001); // +subnormal
    write_fp_reg_bits(&mut mem, 8, 0x8000_0001); // -subnormal
    write_fp_reg_bits(&mut mem, 9, 0x7FC0_0000); // qNaN
    write_fp_reg_bits(&mut mem, 10, 0x7FA0_0001); // sNaN

    let state = run_program(
        vec![
            fclass_s(11, 1),
            fclass_s(12, 2),
            fclass_s(13, 3),
            fclass_s(14, 4),
            fclass_s(15, 5),
            fclass_s(16, 6),
            fclass_s(17, 7),
            fclass_s(18, 8),
            fclass_s(19, 9),
            fclass_s(20, 10),
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg_bits(&state, 11), 1 << 6);
    assert_eq!(read_fp_reg_bits(&state, 12), 1 << 1);
    assert_eq!(read_fp_reg_bits(&state, 13), 1 << 7);
    assert_eq!(read_fp_reg_bits(&state, 14), 1 << 0);
    assert_eq!(read_fp_reg_bits(&state, 15), 1 << 4);
    assert_eq!(read_fp_reg_bits(&state, 16), 1 << 3);
    assert_eq!(read_fp_reg_bits(&state, 17), 1 << 5);
    assert_eq!(read_fp_reg_bits(&state, 18), 1 << 2);
    assert_eq!(read_fp_reg_bits(&state, 19), 1 << 9);
    assert_eq!(read_fp_reg_bits(&state, 20), 1 << 8);
}

// ════════════════════════════════════════════════════════════════════════════
// FCVT.W.S / FCVT.WU.S execution tests
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn test_fcvt_w_s_basic() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 3.7);
    write_fp_reg(&mut mem, 2, -3.7);
    write_fp_reg(&mut mem, 3, 2.5); // truncation -> 2

    let state = run_program(
        vec![fcvt_w_s(0, 1), fcvt_w_s(4, 2), fcvt_w_s(5, 3), terminate()],
        mem,
    );

    assert_eq!(read_fp_reg_bits(&state, 0), 3); // truncation toward zero
    assert_eq!(read_fp_reg_bits(&state, 4), (-3i32) as u32);
    assert_eq!(read_fp_reg_bits(&state, 5), 2);
}

#[test]
fn test_fcvt_w_s_special() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg_bits(&mut mem, 1, CANONICAL_NAN);
    write_fp_reg(&mut mem, 2, f32::NEG_INFINITY);
    write_fp_reg(&mut mem, 3, 3e9); // out of i32 range

    let state = run_program(
        vec![
            fcvt_w_s(0, 1), // NaN -> INT32_MAX
            fcvt_w_s(4, 2), // -inf -> INT32_MIN
            fcvt_w_s(5, 3), // saturate -> INT32_MAX
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg_bits(&state, 0), i32::MAX as u32);
    assert_eq!(read_fp_reg_bits(&state, 4), i32::MIN as u32);
    assert_eq!(read_fp_reg_bits(&state, 5), i32::MAX as u32);
}

#[test]
fn test_fcvt_wu_s() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 3.7);
    write_fp_reg(&mut mem, 2, -3.7);
    write_fp_reg_bits(&mut mem, 3, CANONICAL_NAN);
    write_fp_reg(&mut mem, 4, 3e9); // in u32 range

    let state = run_program(
        vec![
            fcvt_wu_s(0, 1),
            fcvt_wu_s(5, 2),
            fcvt_wu_s(6, 3),
            fcvt_wu_s(7, 4),
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg_bits(&state, 0), 3); // truncation toward zero
    assert_eq!(read_fp_reg_bits(&state, 5), 0); // negative -> 0
    assert_eq!(read_fp_reg_bits(&state, 6), u32::MAX); // NaN -> UINT32_MAX
    assert_eq!(read_fp_reg_bits(&state, 7), 3000000000);
}

// ════════════════════════════════════════════════════════════════════════════
// FCVT.S.W / FCVT.S.WU execution tests
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn test_fcvt_s_w() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg_bits(&mut mem, 1, 42);
    write_fp_reg_bits(&mut mem, 2, (-42i32) as u32);
    write_fp_reg_bits(&mut mem, 3, 0x0100_0001); // 2^24+1 -> 2^24 (ties to even)

    let state = run_program(
        vec![fcvt_s_w(0, 1), fcvt_s_w(4, 2), fcvt_s_w(5, 3), terminate()],
        mem,
    );

    assert_eq!(read_fp_reg(&state, 0), 42.0);
    assert_eq!(read_fp_reg(&state, 4), -42.0);
    assert_eq!(read_fp_reg(&state, 5), 16777216.0);
}

#[test]
fn test_fcvt_s_wu() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg_bits(&mut mem, 1, 42);
    write_fp_reg_bits(&mut mem, 2, u32::MAX); // rounds to 2^32

    let state = run_program(vec![fcvt_s_wu(0, 1), fcvt_s_wu(4, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), 42.0);
    assert_eq!(read_fp_reg(&state, 4), 4294967296.0);
}

#[test]
fn test_fcvt_roundtrip() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 17.0);

    let state = run_program(
        vec![
            fcvt_w_s(2, 1), // f2 = 17 (as int)
            fcvt_s_w(3, 2), // f3 = 17.0 (as float)
            feq_s(4, 1, 3), // 17.0 == 17.0 -> 1
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg_bits(&state, 2), 17);
    assert_eq!(read_fp_reg(&state, 3), 17.0);
    assert_eq!(read_fp_reg_bits(&state, 4), 1);
}

// ════════════════════════════════════════════════════════════════════════════
// FCVT rounding-mode execution tests: floor / ceil / ties-even / ties-away
// for float -> int, and the directed / ties-away modes for int -> float.
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn test_fcvt_w_s_rounding_modes() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 2.5);
    write_fp_reg(&mut mem, 2, -2.5);
    write_fp_reg(&mut mem, 3, 0.5);
    write_fp_reg(&mut mem, 4, -0.5);
    write_fp_reg(&mut mem, 5, 3.7);
    write_fp_reg(&mut mem, 6, -3.7);

    let state = run_program(
        vec![
            fcvt_f2i(10, 1, false, RoundingMode::Rdn),
            fcvt_f2i(11, 1, false, RoundingMode::Rup),
            fcvt_f2i(12, 1, false, RoundingMode::Rne),
            fcvt_f2i(13, 1, false, RoundingMode::Rmm),
            fcvt_f2i(14, 2, false, RoundingMode::Rdn),
            fcvt_f2i(15, 2, false, RoundingMode::Rup),
            fcvt_f2i(16, 3, false, RoundingMode::Rne),
            fcvt_f2i(17, 3, false, RoundingMode::Rmm),
            fcvt_f2i(18, 4, false, RoundingMode::Rdn),
            fcvt_f2i(19, 4, false, RoundingMode::Rup),
            fcvt_f2i(20, 5, false, RoundingMode::Rup),
            fcvt_f2i(21, 6, false, RoundingMode::Rdn),
            terminate(),
        ],
        mem,
    );

    let i = |r: u32| read_fp_reg_bits(&state, r) as i32;
    assert_eq!(i(10), 2); // floor(2.5)
    assert_eq!(i(11), 3); // ceil(2.5)
    assert_eq!(i(12), 2); // rne(2.5) ties to even
    assert_eq!(i(13), 3); // rmm(2.5) ties away
    assert_eq!(i(14), -3); // floor(-2.5)
    assert_eq!(i(15), -2); // ceil(-2.5)
    assert_eq!(i(16), 0); // rne(0.5) = 0
    assert_eq!(i(17), 1); // rmm(0.5) = 1
    assert_eq!(i(18), -1); // floor(-0.5)
    assert_eq!(i(19), 0); // ceil(-0.5)
    assert_eq!(i(20), 4); // ceil(3.7)
    assert_eq!(i(21), -4); // floor(-3.7)
}

#[test]
fn test_fcvt_wu_s_rounding_modes() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 0.5);
    write_fp_reg(&mut mem, 2, -0.5);
    write_fp_reg(&mut mem, 3, 3.7);
    write_fp_reg_bits(&mut mem, 4, CANONICAL_NAN);

    let state = run_program(
        vec![
            fcvt_f2i(10, 1, true, RoundingMode::Rup),
            fcvt_f2i(11, 1, true, RoundingMode::Rne),
            fcvt_f2i(12, 2, true, RoundingMode::Rdn), // floor(-0.5) = -1 -> 0
            fcvt_f2i(13, 3, true, RoundingMode::Rup),
            fcvt_f2i(14, 3, true, RoundingMode::Rdn),
            fcvt_f2i(15, 4, true, RoundingMode::Rdn), // NaN -> u32::MAX in every mode
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg_bits(&state, 10), 1);
    assert_eq!(read_fp_reg_bits(&state, 11), 0);
    assert_eq!(read_fp_reg_bits(&state, 12), 0);
    assert_eq!(read_fp_reg_bits(&state, 13), 4);
    assert_eq!(read_fp_reg_bits(&state, 14), 3);
    assert_eq!(read_fp_reg_bits(&state, 15), u32::MAX);
}

#[test]
fn test_fcvt_s_w_rounding_modes() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg_bits(&mut mem, 1, 0x0100_0001); // 2^24 + 1: tie
    write_fp_reg_bits(&mut mem, 2, 0xFEFF_FFFF); // -(2^24 + 1): tie
    write_fp_reg_bits(&mut mem, 3, 0x7FFF_FFFF); // i32::MAX
    write_fp_reg_bits(&mut mem, 4, u32::MAX);

    let state = run_program(
        vec![
            fcvt_i2f(10, 1, false, RoundingMode::Rne),
            fcvt_i2f(11, 1, false, RoundingMode::Rmm),
            fcvt_i2f(12, 1, false, RoundingMode::Rtz),
            fcvt_i2f(13, 2, false, RoundingMode::Rdn),
            fcvt_i2f(14, 2, false, RoundingMode::Rup),
            fcvt_i2f(15, 3, false, RoundingMode::Rtz),
            fcvt_i2f(16, 3, false, RoundingMode::Rup),
            fcvt_i2f(17, 4, true, RoundingMode::Rdn),
            fcvt_i2f(18, 4, true, RoundingMode::Rup),
            fcvt_i2f(19, 4, true, RoundingMode::Rmm),
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg(&state, 10), 16777216.0); // tie to even
    assert_eq!(read_fp_reg(&state, 11), 16777218.0); // tie away
    assert_eq!(read_fp_reg(&state, 12), 16777216.0);
    assert_eq!(read_fp_reg(&state, 13), -16777218.0); // floor of -(2^24 + 1)
    assert_eq!(read_fp_reg(&state, 14), -16777216.0); // ceil
    assert_eq!(read_fp_reg(&state, 15), 2147483520.0); // trunc(i32::MAX)
    assert_eq!(read_fp_reg(&state, 16), 2147483648.0);
    assert_eq!(read_fp_reg(&state, 17), 4294967040.0); // floor(u32::MAX)
    assert_eq!(read_fp_reg(&state, 18), 4294967296.0); // ceil -> 2^32
    assert_eq!(read_fp_reg(&state, 19), 4294967296.0);
}

// ════════════════════════════════════════════════════════════════════════════
// x0 is hardwired: FP instructions with rd = x0 (Zfinx) must not write it.
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn test_x0_writes_are_discarded_through_the_transpiler() {
    use openvm_rv32f_guest::{
        FADD_S_FUNCT7, FCLASS_FUNCT3, FCLASS_S_FUNCT7, FCMP_S_FUNCT7, FEQ_FUNCT3, FLW_FSW_FUNCT3,
        RM_RNE,
    };
    use openvm_rv32f_transpiler::Rv32FTranspilerExtension;
    use openvm_transpiler::TranspilerExtension;

    // fadd.s x0, x1, x2 / feq.s x0, x1, x2 / flw x0, 0(x1) / fclass.s x0, x1
    // encoded for Zfinx, transpiled, and executed.
    let ext = Rv32FTranspilerExtension::new_zfinx();
    let mut instrs = Vec::new();
    for insn in [
        0x53 | (RM_RNE as u32) << 12 | (2 << 15) | (3 << 20) | (FADD_S_FUNCT7 as u32) << 25, // fadd.s x0, x2, x3
        0x53 | (FEQ_FUNCT3 as u32) << 12 | (2 << 15) | (3 << 20) | (FCMP_S_FUNCT7 as u32) << 25, // feq.s x0, x2, x3
        0x53 | (FCLASS_FUNCT3 as u32) << 12 | (2 << 15) | (FCLASS_S_FUNCT7 as u32) << 25, // fclass.s x0, x2
        0x07 | (FLW_FSW_FUNCT3 as u32) << 12 | (2 << 15), // flw x0, 0(x2)
    ] {
        let out = ext
            .process_custom(&[insn])
            .expect("F instruction must be handled");
        assert_eq!(out.used_u32s, 1);
        instrs.push(out.instructions[0].clone().expect("one instruction"));
    }
    instrs.push(terminate());

    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 2, 5.0);
    write_fp_reg(&mut mem, 3, 7.0);
    // x1 holds a non-zero value that the first instruction would overwrite
    // if writes were not discarded (fadd x0 would read x2 + x3 = 12).
    write_fp_reg_bits(&mut mem, 1, 0xDEADBEEF);
    write_fp_reg_bits(&mut mem, 0, 0);

    let state = run_program(instrs, mem);
    assert_eq!(read_fp_reg_bits(&state, 0), 0, "x0 was corrupted");
    assert_eq!(read_fp_reg_bits(&state, 1), 0xDEADBEEF);
    assert_eq!(read_fp_reg_bits(&state, 2), 5.0f32.to_bits());
}

// ════════════════════════════════════════════════════════════════════════════
// FMADD.S / FMSUB.S / FNMSUB.S / FNMADD.S execution tests
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn test_fmadd_basic() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 3.0);
    write_fp_reg(&mut mem, 2, 4.0);
    write_fp_reg(&mut mem, 3, 1.0);

    let state = run_program(vec![fmadd_s(0, 1, 2, 3), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), 13.0);
}

#[test]
fn test_fmsub_basic() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 3.0);
    write_fp_reg(&mut mem, 2, 4.0);
    write_fp_reg(&mut mem, 3, 1.0);

    let state = run_program(vec![fmsub_s(0, 1, 2, 3), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), 11.0);
}

#[test]
fn test_fnmsub_basic() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 3.0);
    write_fp_reg(&mut mem, 2, 4.0);
    write_fp_reg(&mut mem, 3, 1.0);

    let state = run_program(vec![fnmsub_s(0, 1, 2, 3), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), -11.0); // -(3*4) + 1
}

#[test]
fn test_fnmadd_basic() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 3.0);
    write_fp_reg(&mut mem, 2, 4.0);
    write_fp_reg(&mut mem, 3, 1.0);

    let state = run_program(vec![fnmadd_s(0, 1, 2, 3), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), -13.0); // -(3*4) - 1
}

#[test]
fn test_fma_fused_single_rounding() {
    // (1 + 2^-12)^2 - 1 = 2^-11 + 2^-24: only survives with fused rounding.
    let mut mem = SparseMemoryImage::new();
    let a = 1.0f32 + 2f32.powi(-12);
    write_fp_reg(&mut mem, 1, a);
    write_fp_reg(&mut mem, 2, -1.0);

    let state = run_program(vec![fmadd_s(0, 1, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), 2f32.powi(-11) + 2f32.powi(-24));
}

#[test]
fn test_fma_inf_and_nan() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, f32::INFINITY);
    write_fp_reg(&mut mem, 2, 2.0);
    write_fp_reg(&mut mem, 3, 1.0);
    write_fp_reg(&mut mem, 4, f32::NEG_INFINITY);
    write_fp_reg_bits(&mut mem, 5, CANONICAL_NAN);

    let state = run_program(
        vec![
            fmadd_s(6, 1, 2, 3),   // inf * 2 + 1 = inf
            fmadd_s(7, 1, 2, 4),   // inf * 2 + (-inf) = canonical NaN
            fmadd_s(8, 1, 3, 5),   // inf * 1 + NaN = canonical NaN
            fmsub_s(9, 2, 2, 3),   // 2*2 - 1 = 3.0
            fnmsub_s(10, 1, 2, 4), // -(inf * 2) + (-inf) = -inf
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg(&state, 6), f32::INFINITY);
    assert_eq!(read_fp_reg_bits(&state, 7), CANONICAL_NAN);
    assert_eq!(read_fp_reg_bits(&state, 8), CANONICAL_NAN);
    assert_eq!(read_fp_reg(&state, 9), 3.0);
    assert_eq!(read_fp_reg(&state, 10), f32::NEG_INFINITY);
}

#[test]
fn test_fma_zero_operand() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg_bits(&mut mem, 1, 0x0000_0000); // +0.0
    write_fp_reg(&mut mem, 2, f32::INFINITY);
    write_fp_reg(&mut mem, 3, 1.0);

    let state = run_program(vec![fmadd_s(0, 1, 2, 3), terminate()], mem);

    // 0 * inf is invalid -> canonical NaN
    assert_eq!(read_fp_reg_bits(&state, 0), CANONICAL_NAN);
}

// ════════════════════════════════════════════════════════════════════════════
// FDIV.S execution tests
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn test_fdiv_basic() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 12.0);
    write_fp_reg(&mut mem, 2, 4.0);

    let state = run_program(vec![fdiv_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), 3.0);
}

#[test]
fn test_fdiv_fraction() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 1.0);
    write_fp_reg(&mut mem, 2, 3.0);

    let state = run_program(vec![fdiv_s(0, 1, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), 1.0 / 3.0);
}

#[test]
fn test_fdiv_special() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 1.0);
    write_fp_reg_bits(&mut mem, 2, 0x0000_0000); // +0.0
    write_fp_reg(&mut mem, 3, f32::INFINITY);

    let state = run_program(
        vec![
            fdiv_s(4, 1, 2), // 1.0 / +0.0 = +inf
            fdiv_s(5, 2, 2), // 0 / 0 = canonical NaN
            fdiv_s(6, 3, 3), // inf / inf = canonical NaN
            fdiv_s(7, 1, 3), // 1.0 / inf = +0.0
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg(&state, 4), f32::INFINITY);
    assert_eq!(read_fp_reg_bits(&state, 5), CANONICAL_NAN);
    assert_eq!(read_fp_reg_bits(&state, 6), CANONICAL_NAN);
    assert_eq!(read_fp_reg_bits(&state, 7), 0);
}

#[test]
fn test_fdiv_negative_sign() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, -7.0);
    write_fp_reg(&mut mem, 2, 2.0);

    let state = run_program(
        vec![
            fdiv_s(0, 1, 2), // -7/2 = -3.5
            fdiv_s(3, 2, 1), // 2/-7 = -0.2857...
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg(&state, 0), -3.5);
    assert_eq!(read_fp_reg(&state, 3), 2.0 / -7.0);
}

// ════════════════════════════════════════════════════════════════════════════
// FSQRT.S execution tests
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn test_fsqrt_basic() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 4.0);
    write_fp_reg(&mut mem, 2, 2.0);

    let state = run_program(vec![fsqrt_s(0, 1), fsqrt_s(3, 2), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), 2.0);
    assert_eq!(read_fp_reg(&state, 3), f32::sqrt(2.0));
}

#[test]
fn test_fsqrt_special() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg_bits(&mut mem, 1, 0x0000_0000); // +0.0
    write_fp_reg_bits(&mut mem, 2, 0x8000_0000); // -0.0
    write_fp_reg(&mut mem, 3, f32::INFINITY);
    write_fp_reg(&mut mem, 4, -1.0);

    let state = run_program(
        vec![
            fsqrt_s(5, 1), // sqrt(+0.0) = +0.0
            fsqrt_s(6, 2), // sqrt(-0.0) = -0.0
            fsqrt_s(7, 3), // sqrt(+inf) = +inf
            fsqrt_s(8, 4), // sqrt(-1.0) = canonical NaN
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg_bits(&state, 5), 0);
    assert_eq!(read_fp_reg_bits(&state, 6), 0x8000_0000);
    assert_eq!(read_fp_reg(&state, 7), f32::INFINITY);
    assert_eq!(read_fp_reg_bits(&state, 8), CANONICAL_NAN);
}

#[test]
fn test_fsqrt_subnormal_input() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg_bits(&mut mem, 1, 0x0000_0001); // min subnormal

    let state = run_program(vec![fsqrt_s(0, 1), terminate()], mem);

    assert_eq!(read_fp_reg(&state, 0), f32::from_bits(0x0000_0001).sqrt());
}

// ════════════════════════════════════════════════════════════════════════════
// FSGNJ.S / FSGNJN.S / FSGNJX.S execution tests
// ════════════════════════════════════════════════════════════════════════════

#[test]
fn test_fsgnj_family() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg(&mut mem, 1, 3.5);
    write_fp_reg(&mut mem, 2, -2.71);

    let a = 3.5f32.to_bits();
    let b = (-2.71f32).to_bits();

    let state = run_program(
        vec![
            fsgnj_s(0, 1, 2),  // 3.5 with sign of -2.71 -> -3.5
            fsgnjn_s(3, 1, 2), // 3.5 with negated sign of -2.71 -> +3.5
            fsgnjx_s(4, 1, 2), // 3.5 with sign ^ of (+,-) -> -3.5
            fsgnjx_s(5, 2, 2), // -2.71 with sign ^ of (-,-) -> +2.71
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg(&state, 0), -3.5);
    assert_eq!(read_fp_reg(&state, 3), 3.5);
    assert_eq!(read_fp_reg(&state, 4), -3.5);
    assert_eq!(read_fp_reg(&state, 5), 2.71);
    // inputs preserved
    assert_eq!(read_fp_reg_bits(&state, 1), a);
    assert_eq!(read_fp_reg_bits(&state, 2), b);
}

// ════════════════════════════════════════════════════════════════════════════
// FMV.X.S / FMV.S.X execution tests
// ════════════════════════════════════════════════════════════════════════════
#[test]
fn test_fmv_family() {
    let mut mem = SparseMemoryImage::new();
    write_fp_reg_bits(&mut mem, 1, 3.5f32.to_bits());
    write_fp_reg_bits(&mut mem, 2, (-2.25f32).to_bits());
    write_fp_reg_bits(&mut mem, 3, 12345);

    let state = run_program(
        vec![
            fmv_x_s(4, 1), // f4 = 3.5 bits
            fmv_x_s(5, 2), // f5 = -2.25 bits
            fmv_s_x(6, 3), // f6 = 12345 (int bits -> fp reg)
            fmv_x_s(7, 6), // f7 = 12345 (back to int reg)
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg_bits(&state, 4), 3.5f32.to_bits());
    assert_eq!(read_fp_reg_bits(&state, 5), (-2.25f32).to_bits());
    assert_eq!(read_fp_reg_bits(&state, 6), 12345);
    assert_eq!(read_fp_reg_bits(&state, 7), 12345);
    // inputs preserved
    assert_eq!(read_fp_reg_bits(&state, 1), 3.5f32.to_bits());
    assert_eq!(read_fp_reg_bits(&state, 2), (-2.25f32).to_bits());
    assert_eq!(read_fp_reg_bits(&state, 3), 12345);
}

// ════════════════════════════════════════════════════════════════════════════
// FLW / FSW execution tests
// ════════════════════════════════════════════════════════════════════════════

fn read_mem_bytes(state: &VmState<F>, addr: u32) -> u32 {
    let bytes: [u8; 4] = unsafe { state.memory.read::<u8, 4>(RV32_MEMORY_AS, addr) };
    u32::from_le_bytes(bytes)
}

fn write_mem_bytes(mem: &mut SparseMemoryImage, addr: u32, bits: u32) {
    for (i, byte) in bits.to_le_bytes().iter().enumerate() {
        mem.insert((RV32_MEMORY_AS, addr + i as u32), *byte);
    }
}

#[test]
fn test_flw_fsw_roundtrip() {
    let mut mem = SparseMemoryImage::new();
    // Integer base register (AS 1) holds the memory address 0x1000.
    write_int_reg_bits(&mut mem, 1, 0x1000);
    // Initialize memory at 0x1000 with a float bit pattern.
    write_mem_bytes(&mut mem, 0x1000, 3.5f32.to_bits());
    // Pre-store the value to be written by fsw into FP register 2.
    write_fp_reg_bits(&mut mem, 2, (-2.25f32).to_bits());

    let state = run_program(
        vec![
            flw(0, 1, 0),  // f0 = load(0x1000) = 3.5
            fsw(1, 2, 0),  // store f2 (-2.25) to memory[0x1000]
            flw(3, 1, 0),  // f3 = load(0x1000) = -2.25
            fsw(1, 0, 16), // store f0 (3.5) to memory[0x1010]
            flw(4, 1, 16), // f4 = load(0x1010) = 3.5
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg(&state, 0), 3.5);
    assert_eq!(read_fp_reg(&state, 3), -2.25);
    assert_eq!(read_fp_reg(&state, 4), 3.5);
    // fsw wrote -2.25 over the initial 3.5 at 0x1000; 0x1010 holds 3.5.
    assert_eq!(read_mem_bytes(&state, 0x1000), (-2.25f32).to_bits());
    assert_eq!(read_mem_bytes(&state, 0x1010), 3.5f32.to_bits());
}

#[test]
fn test_flw_fsw_negative_offset() {
    let mut mem = SparseMemoryImage::new();
    write_int_reg_bits(&mut mem, 1, 0x1004);
    write_mem_bytes(&mut mem, 0x1000, 7.5f32.to_bits());
    write_fp_reg(&mut mem, 2, 9.5);

    let state = run_program(
        vec![
            flw(0, 1, 0xFFFC), // f0 = load(0x1004 - 4) = load(0x1000) = 7.5
            fsw(1, 2, 0xFFFC), // store f2 (9.5) to memory[0x1000]
            terminate(),
        ],
        mem,
    );

    assert_eq!(read_fp_reg(&state, 0), 7.5);
    assert_eq!(read_mem_bytes(&state, 0x1000), 9.5f32.to_bits());
}

/// A misaligned FLW/FSW address must fail loudly (clear panic), not silently
/// round down and prove a different access.
#[test]
#[should_panic(expected = "misaligned")]
fn test_flw_misaligned_fails_loudly() {
    let mut mem = SparseMemoryImage::new();
    write_int_reg_bits(&mut mem, 1, 0x1002); // not 4-byte aligned
    let state = run_program(vec![flw(0, 1, 0), terminate()], mem);
    let _ = state;
}

#[test]
#[should_panic(expected = "misaligned")]
fn test_fsw_misaligned_fails_loudly() {
    let mut mem = SparseMemoryImage::new();
    write_int_reg_bits(&mut mem, 1, 0x1002);
    write_fp_reg(&mut mem, 2, 1.0);
    let state = run_program(vec![fsw(1, 2, 0), terminate()], mem);
    let _ = state;
}

/// An aligned but out-of-bounds address (`flw x1, -4(x0)` -> 0xFFFFFFFC) must
/// fail loudly in the interpreter, not reach the unchecked guest memory read.
#[test]
#[should_panic(expected = "mem_ptr")]
fn test_flw_out_of_bounds_fails_loudly() {
    let mut mem = SparseMemoryImage::new();
    write_int_reg_bits(&mut mem, 1, 0);
    let state = run_program(vec![flw(0, 1, 0xFFFC), terminate()], mem); // -4
    let _ = state;
}

#[test]
#[should_panic(expected = "mem_ptr")]
fn test_fsw_out_of_bounds_fails_loudly() {
    let mut mem = SparseMemoryImage::new();
    write_int_reg_bits(&mut mem, 1, 0);
    write_fp_reg(&mut mem, 2, 1.0);
    let state = run_program(vec![fsw(1, 2, 0xFFF8), terminate()], mem); // -8
    let _ = state;
}

/// Hand-crafted operand fields the transpiler never produces (a non-boolean
/// store flag, a foreign FP address space, an out-of-file register offset) are
/// rejected by the fmem pre-compute before any memory access.
#[test]
#[should_panic(expected = "InvalidInstruction")]
fn test_fsw_non_boolean_store_flag_rejected() {
    let mut insn = fsw(1, 2, 0);
    insn.f = F::from_u32(2);
    let _ = run_program(vec![insn, terminate()], SparseMemoryImage::new());
}

#[test]
#[should_panic(expected = "InvalidInstruction")]
fn test_flw_foreign_address_space_rejected() {
    let mut insn = flw(0, 1, 0);
    insn.d = F::from_u32(5); // FP_AS is 1 (Zfinx)
    let _ = run_program(vec![insn, terminate()], SparseMemoryImage::new());
}

#[test]
#[should_panic(expected = "InvalidInstruction")]
fn test_flw_out_of_file_register_offset_rejected() {
    let mut insn = flw(0, 1, 0);
    insn.a = F::from_usize(4 * 40);
    let _ = run_program(vec![insn, terminate()], SparseMemoryImage::new());
}

// ════════════════════════════════════════════════════════════════════════════
// Execution-level fuzz: random operands through the VM interpreter, verified
// against the native semantics helpers from the circuit crate.
// ════════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod fuzz_tests {
    use openvm_rv32f_circuit::{
        fclass::fclass_s as fclass_native,
        fcmp::{fcmp_result, FcmpOp},
        fcvt_f2i::fcvt_f2i_result,
        fcvt_i2f::fcvt_i2f_result,
        fdiv::fdiv_s as fdiv_native,
        fma::{fmadd_result, FmaddOp},
        fminmax::fminmax_result,
        fsqrt::fsqrt_s as fsqrt_native,
    };

    use super::*;

    struct XorShift64 {
        state: u64,
    }
    impl XorShift64 {
        fn new(seed: u64) -> Self {
            Self {
                state: seed.wrapping_add(1),
            }
        }
        fn next_u32(&mut self) -> u32 {
            let mut x = self.state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.state = x;
            x as u32
        }
    }

    const SPECIALS: [u32; 12] = [
        0x0000_0000, // +0.0 / 0
        0x8000_0000, // -0.0 / i32::MIN
        0x7FC0_0000, // qNaN
        0x7FA0_0001, // sNaN
        0x7F80_0000, // +inf
        0xFF80_0000, // -inf
        0x0000_0001, // min subnormal / 1
        0x8000_0001, // -min subnormal
        0x007F_FFFF, // max subnormal
        0x0080_0000, // min normal
        0x7F7F_FFFF, // max finite
        0xFF7F_FFFF, // -max finite
    ];

    fn rand_bits(rng: &mut XorShift64) -> u32 {
        if rng.next_u32().is_multiple_of(3) {
            SPECIALS[(rng.next_u32() as usize) % SPECIALS.len()]
        } else {
            rng.next_u32()
        }
    }

    /// Builds one program of binary FP ops (inputs in regs 1..30, rd aliases
    /// rs1 so results stay readable; max 15 cases).
    fn build_binary_chunk(
        chunk: &[(u32, u32)],
        make: &mut impl FnMut(u32, u32, u32, usize) -> Instruction<F>,
    ) -> (Vec<Instruction<F>>, SparseMemoryImage) {
        let mut mem = SparseMemoryImage::new();
        let mut instrs = Vec::new();
        for (i, &(a, b)) in chunk.iter().enumerate() {
            let rs1 = 2 * i as u32 + 1;
            let rs2 = rs1 + 1;
            write_fp_reg_bits(&mut mem, rs1, a);
            write_fp_reg_bits(&mut mem, rs2, b);
            instrs.push(make(rs1, rs1, rs2, i));
        }
        instrs.push(terminate());
        (instrs, mem)
    }

    /// Builds one program of unary FP ops (rd aliases rs1; max 30 cases).
    fn build_unary_chunk(
        chunk: &[u32],
        make: &mut impl FnMut(u32, u32, usize) -> Instruction<F>,
    ) -> (Vec<Instruction<F>>, SparseMemoryImage) {
        let mut mem = SparseMemoryImage::new();
        let mut instrs = Vec::new();
        for (i, &a) in chunk.iter().enumerate() {
            let rs1 = i as u32 + 1;
            write_fp_reg_bits(&mut mem, rs1, a);
            instrs.push(make(rs1, rs1, i));
        }
        instrs.push(terminate());
        (instrs, mem)
    }

    /// Runs binary FP ops through the VM in chunks of 15.
    fn fuzz_binary(
        cases: &[(u32, u32)],
        mut make: impl FnMut(u32, u32, u32, usize) -> Instruction<F>,
        mut expect: impl FnMut(u32, u32, usize) -> u32,
    ) {
        for (chunk_idx, chunk) in cases.chunks(15).enumerate() {
            let (instrs, mem) = build_binary_chunk(chunk, &mut make);
            let state = run_program(instrs, mem);
            for (i, &(a, b)) in chunk.iter().enumerate() {
                let rs1 = 2 * i as u32 + 1;
                let got = read_fp_reg_bits(&state, rs1);
                let want = expect(a, b, i);
                assert_eq!(
                    got, want,
                    "chunk {chunk_idx} case {i}: a={a:#010x} b={b:#010x}"
                );
            }
        }
    }

    /// Runs unary FP ops through the VM in chunks of 30 (rd aliases rs1).
    fn fuzz_unary(
        cases: &[u32],
        mut make: impl FnMut(u32, u32, usize) -> Instruction<F>,
        mut expect: impl FnMut(u32, usize) -> u32,
    ) {
        for (chunk_idx, chunk) in cases.chunks(30).enumerate() {
            let (instrs, mem) = build_unary_chunk(chunk, &mut make);
            let state = run_program(instrs, mem);
            for (i, &a) in chunk.iter().enumerate() {
                let rs1 = i as u32 + 1;
                let got = read_fp_reg_bits(&state, rs1);
                let want = expect(a, i);
                assert_eq!(got, want, "chunk {chunk_idx} case {i}: a={a:#010x}");
            }
        }
    }

    #[test]
    fn fuzz_exec_fminmax() {
        let mut rng = XorShift64::new(0xA11C_E001);
        let cases: Vec<(u32, u32)> = (0..150)
            .map(|_| (rand_bits(&mut rng), rand_bits(&mut rng)))
            .collect();
        fuzz_binary(
            &cases,
            |rd, rs1, rs2, i| {
                if i % 2 == 0 {
                    fmin_s(rd, rs1, rs2)
                } else {
                    fmax_s(rd, rs1, rs2)
                }
            },
            |a, b, i| fminmax_result(a, b, i % 2 == 0),
        );
    }

    #[test]
    fn fuzz_exec_fcmp() {
        const OPS: [FcmpOp; 3] = [FcmpOp::Le, FcmpOp::Lt, FcmpOp::Eq];
        let mut rng = XorShift64::new(0xA11C_E002);
        let cases: Vec<(u32, u32)> = (0..150)
            .map(|_| (rand_bits(&mut rng), rand_bits(&mut rng)))
            .collect();
        fuzz_binary(
            &cases,
            |rd, rs1, rs2, i| match OPS[i % 3] {
                FcmpOp::Le => fle_s(rd, rs1, rs2),
                FcmpOp::Lt => flt_s(rd, rs1, rs2),
                FcmpOp::Eq => feq_s(rd, rs1, rs2),
            },
            |a, b, i| fcmp_result(a, b, OPS[i % 3]),
        );
    }

    #[test]
    fn fuzz_exec_fclass() {
        let mut rng = XorShift64::new(0xA11C_E003);
        let cases: Vec<u32> = (0..300).map(|_| rand_bits(&mut rng)).collect();
        fuzz_unary(
            &cases,
            |rd, rs1, _| fclass_s(rd, rs1),
            |a, _| fclass_native(a),
        );
    }

    #[test]
    fn fuzz_exec_fcvt_f2i() {
        let mut rng = XorShift64::new(0xA11C_E004);
        let cases: Vec<u32> = (0..150).map(|_| rand_bits(&mut rng)).collect();
        fuzz_unary(
            &cases,
            |rd, rs1, i| {
                if i % 2 == 0 {
                    fcvt_w_s(rd, rs1)
                } else {
                    fcvt_wu_s(rd, rs1)
                }
            },
            |a, i| fcvt_f2i_result(a, i % 2 == 1, RoundingMode::Rtz),
        );
    }

    /// Every float -> int opcode (mode x w/wu) against the native reference.
    #[test]
    fn fuzz_exec_fcvt_f2i_all_modes() {
        let mut rng = XorShift64::new(0xA11C_E014);
        let mut cases: Vec<u32> = (0..240).map(|_| rand_bits(&mut rng)).collect();
        // Ties, |x| < 1 classes, in-range boundaries of .w / .wu.
        cases.extend([
            0x3F000000, 0xBF000000, 0x3FC00000, 0xC0200000, 0x40600000, 0xC0600000, 0x3EFFFFFF,
            0xBF000001, 0x3F800001, 0xBF7FFFFF, 0x80000001, 0x000116C2, 0x4A800001, 0xCAFFFFFF,
            0x4EFFFFFF, 0xCEFFFFFF, 0x4F000000, 0xCF000000, 0x4F7FFFFF, 0x4F800000, 0xCF000001,
        ]);
        for chunk in cases.chunks(30) {
            let (instrs, mem) = build_unary_chunk(chunk, &mut |rd, rs1, i| {
                let (is_wu, mode) = ALL_F2I[i % ALL_F2I.len()];
                fcvt_f2i(rd, rs1, is_wu, mode)
            });
            let state = run_program(instrs, mem);
            for (i, &a) in chunk.iter().enumerate() {
                let (is_wu, mode) = ALL_F2I[i % ALL_F2I.len()];
                let got = read_fp_reg_bits(&state, i as u32 + 1);
                let want = fcvt_f2i_result(a, is_wu, mode);
                assert_eq!(got, want, "case {i}: a={a:#010x} wu={is_wu} {mode:?}");
            }
        }
    }

    /// Builds one program of ternary FP ops (inputs in regs 1..30, rd aliases
    /// rs1 so results stay readable; max 10 cases).
    fn build_ternary_chunk(
        chunk: &[(u32, u32, u32)],
        make: &mut impl FnMut(u32, u32, u32, u32, usize) -> Instruction<F>,
    ) -> (Vec<Instruction<F>>, SparseMemoryImage) {
        let mut mem = SparseMemoryImage::new();
        let mut instrs = Vec::new();
        for (i, &(a, b, c)) in chunk.iter().enumerate() {
            let rs1 = 3 * i as u32 + 1;
            let rs2 = rs1 + 1;
            let rs3 = rs1 + 2;
            write_fp_reg_bits(&mut mem, rs1, a);
            write_fp_reg_bits(&mut mem, rs2, b);
            write_fp_reg_bits(&mut mem, rs3, c);
            instrs.push(make(rs1, rs1, rs2, rs3, i));
        }
        instrs.push(terminate());
        (instrs, mem)
    }

    #[test]
    fn fuzz_exec_fma() {
        const OPS: [FmaddOp; 4] = [FmaddOp::Madd, FmaddOp::Msub, FmaddOp::Nmsub, FmaddOp::Nmadd];
        let mut rng = XorShift64::new(0xA11C_E006);
        let cases: Vec<(u32, u32, u32)> = (0..100)
            .map(|_| {
                (
                    rand_bits(&mut rng),
                    rand_bits(&mut rng),
                    rand_bits(&mut rng),
                )
            })
            .collect();
        for (chunk_idx, chunk) in cases.chunks(10).enumerate() {
            let (instrs, mem) =
                build_ternary_chunk(chunk, &mut |rd, rs1, rs2, rs3, i| match OPS[i % 4] {
                    FmaddOp::Madd => fmadd_s(rd, rs1, rs2, rs3),
                    FmaddOp::Msub => fmsub_s(rd, rs1, rs2, rs3),
                    FmaddOp::Nmsub => fnmsub_s(rd, rs1, rs2, rs3),
                    FmaddOp::Nmadd => fnmadd_s(rd, rs1, rs2, rs3),
                });
            let state = run_program(instrs, mem);
            for (i, &(a, b, c)) in chunk.iter().enumerate() {
                let rs1 = 3 * i as u32 + 1;
                let got = read_fp_reg_bits(&state, rs1);
                let want = fmadd_result(a, b, c, OPS[i % 4]);
                assert_eq!(
                    got,
                    want,
                    "chunk {chunk_idx} case {i}: {:?} a={a:#010x} b={b:#010x} c={c:#010x}",
                    OPS[i % 4]
                );
            }
        }
    }

    #[test]
    fn fuzz_exec_fdiv() {
        let mut rng = XorShift64::new(0xA11C_E007);
        let cases: Vec<(u32, u32)> = (0..150)
            .map(|_| (rand_bits(&mut rng), rand_bits(&mut rng)))
            .collect();
        fuzz_binary(
            &cases,
            |rd, rs1, rs2, _| fdiv_s(rd, rs1, rs2),
            |a, b, _| fdiv_native(a, b),
        );
    }

    #[test]
    fn fuzz_exec_fsqrt() {
        let mut rng = XorShift64::new(0xA11C_E008);
        let cases: Vec<u32> = (0..300).map(|_| rand_bits(&mut rng)).collect();
        fuzz_unary(
            &cases,
            |rd, rs1, _| fsqrt_s(rd, rs1),
            |a, _| fsqrt_native(a),
        );
    }

    #[test]
    fn fuzz_exec_fcvt_i2f() {
        let mut rng = XorShift64::new(0xA11C_E005);
        let cases: Vec<u32> = (0..150).map(|_| rand_bits(&mut rng)).collect();
        fuzz_unary(
            &cases,
            |rd, rs1, i| {
                if i % 2 == 0 {
                    fcvt_s_w(rd, rs1)
                } else {
                    fcvt_s_wu(rd, rs1)
                }
            },
            |a, i| fcvt_i2f_result(a, i % 2 == 1, RoundingMode::Rne),
        );
    }

    /// Every int -> float opcode (mode x w/wu) against the native reference.
    #[test]
    fn fuzz_exec_fcvt_i2f_all_modes() {
        let mut rng = XorShift64::new(0xA11C_E015);
        let mut cases: Vec<u32> = (0..240).map(|_| rand_bits(&mut rng)).collect();
        cases.extend([
            0x01000001, 0x01000003, 0x01000002, 0xFEFFFFFF, 0x7FFFFFFF, 0x80000000, 0x80000001,
            0xFFFFFFFF, 0xFFFFFF00, 0x00800001, 0x80000080, 0x80000081,
        ]);
        for chunk in cases.chunks(30) {
            let (instrs, mem) = build_unary_chunk(chunk, &mut |rd, rs1, i| {
                let (is_wu, mode) = ALL_I2F[i % ALL_I2F.len()];
                fcvt_i2f(rd, rs1, is_wu, mode)
            });
            let state = run_program(instrs, mem);
            for (i, &a) in chunk.iter().enumerate() {
                let (is_wu, mode) = ALL_I2F[i % ALL_I2F.len()];
                let got = read_fp_reg_bits(&state, i as u32 + 1);
                let want = fcvt_i2f_result(a, is_wu, mode);
                assert_eq!(got, want, "case {i}: a={a:#010x} wu={is_wu} {mode:?}");
            }
        }
    }

    #[test]
    fn fuzz_exec_fxfer() {
        let mut rng = XorShift64::new(0xA11C_E006);
        let cases: Vec<u32> = (0..150).map(|_| rand_bits(&mut rng)).collect();
        fuzz_unary(
            &cases,
            |rd, rs1, i| {
                if i % 2 == 0 {
                    fmv_x_s(rd, rs1)
                } else {
                    fmv_s_x(rd, rs1)
                }
            },
            |a, _| a, // register-to-register copy: result bits == source bits
        );
    }

    // ════════════════════════════════════════════════════════════════════════
    // Proving-level fuzz: random programs through air_test (constraint check).
    // ════════════════════════════════════════════════════════════════════════

    #[cfg(feature = "proving")]
    fn prove_chunk(instrs: Vec<Instruction<F>>, mem: SparseMemoryImage) {
        use openvm_circuit::utils::air_test;
        use openvm_rv32f_circuit::Rv32FCpuBuilder;

        let program = Program::new_without_debug_infos(&instrs, 0);
        let exe = VmExe::new(program).with_init_memory(mem);
        air_test(Rv32FCpuBuilder, Rv32FConfig::default(), exe);
    }

    #[cfg(feature = "proving")]
    #[test]
    fn fuzz_prove_fsgnj() {
        let mut rng = XorShift64::new(0xB0B0_0007);
        let cases: Vec<(u32, u32)> = (0..15)
            .map(|_| (rand_bits(&mut rng), rand_bits(&mut rng)))
            .collect();
        let (instrs, mem) = build_binary_chunk(&cases, &mut |rd, rs1, rs2, i| match i % 3 {
            0 => fsgnj_s(rd, rs1, rs2),
            1 => fsgnjn_s(rd, rs1, rs2),
            _ => fsgnjx_s(rd, rs1, rs2),
        });
        prove_chunk(instrs, mem);
    }

    #[cfg(feature = "proving")]
    #[test]
    fn fuzz_prove_fminmax() {
        let mut rng = XorShift64::new(0xB0B0_0001);
        let cases: Vec<(u32, u32)> = (0..15)
            .map(|_| (rand_bits(&mut rng), rand_bits(&mut rng)))
            .collect();
        let (instrs, mem) = build_binary_chunk(&cases, &mut |rd, rs1, rs2, i| {
            if i % 2 == 0 {
                fmin_s(rd, rs1, rs2)
            } else {
                fmax_s(rd, rs1, rs2)
            }
        });
        prove_chunk(instrs, mem);
    }

    #[cfg(feature = "proving")]
    #[test]
    fn fuzz_prove_fcmp() {
        const OPS: [FcmpOp; 3] = [FcmpOp::Le, FcmpOp::Lt, FcmpOp::Eq];
        let mut rng = XorShift64::new(0xB0B0_0002);
        let cases: Vec<(u32, u32)> = (0..15)
            .map(|_| (rand_bits(&mut rng), rand_bits(&mut rng)))
            .collect();
        let (instrs, mem) = build_binary_chunk(&cases, &mut |rd, rs1, rs2, i| match OPS[i % 3] {
            FcmpOp::Le => fle_s(rd, rs1, rs2),
            FcmpOp::Lt => flt_s(rd, rs1, rs2),
            FcmpOp::Eq => feq_s(rd, rs1, rs2),
        });
        prove_chunk(instrs, mem);
    }

    #[cfg(feature = "proving")]
    #[test]
    fn fuzz_prove_fclass() {
        let mut rng = XorShift64::new(0xB0B0_0003);
        let cases: Vec<u32> = (0..30).map(|_| rand_bits(&mut rng)).collect();
        let (instrs, mem) = build_unary_chunk(&cases, &mut |rd, rs1, _| fclass_s(rd, rs1));
        prove_chunk(instrs, mem);
    }

    #[cfg(feature = "proving")]
    #[test]
    fn fuzz_prove_fxfer() {
        let mut rng = XorShift64::new(0xB0B0_0008);
        let cases: Vec<u32> = (0..30).map(|_| rand_bits(&mut rng)).collect();
        let (instrs, mem) = build_unary_chunk(&cases, &mut |rd, rs1, i| {
            if i % 2 == 0 {
                fmv_x_s(rd, rs1)
            } else {
                fmv_s_x(rd, rs1)
            }
        });
        prove_chunk(instrs, mem);
    }

    #[cfg(feature = "proving")]
    #[test]
    fn fuzz_prove_fcvt_f2i() {
        let mut rng = XorShift64::new(0xB0B0_0004);
        let mut cases: Vec<u32> = (0..18).map(|_| rand_bits(&mut rng)).collect();
        // Curated in-range truncation cases exercising both .w/.wu, signs, and the
        // exp boundaries (127, 150, 157, 158) of the new RTZ constraint.
        cases.extend([
            2.0f32.to_bits(),
            (-3.0f32).to_bits(),
            2.5f32.to_bits(),
            (-2.5f32).to_bits(),
            0x4affffff, // ~2^12, .w in-range
            0xcaffffff, // large negative, .w in-range
            0x4f7fffff, // ~2^32-128, .wu in-range (exp 158)
            0x3f000000, // 0.5 -> trunc 0
            0x42000000, // 8.0
            0x4219999a, // ~9.6 -> trunc 9
            0x80000000, // -0 -> 0
            0x00400000, // subnormal -> 0
        ]);
        let (instrs, mem) = build_unary_chunk(&cases, &mut |rd, rs1, i| {
            if i % 2 == 0 {
                fcvt_w_s(rd, rs1)
            } else {
                fcvt_wu_s(rd, rs1)
            }
        });
        prove_chunk(instrs, mem);
    }

    #[cfg(feature = "proving")]
    #[test]
    fn fuzz_prove_fcvt_i2f() {
        let mut rng = XorShift64::new(0xB0B0_0005);
        let mut cases: Vec<u32> = (0..18).map(|_| rand_bits(&mut rng)).collect();
        // Curated cases exercising RNE rounding boundaries, signs, and magnitude
        // negation (.w). 2^24+1/2^24+3 are tie/round-up; large values need the
        // carry-into-exponent path; i32::MIN checks two's-complement magnitude.
        cases.extend([
            1,          // 1.0
            0x01000000, // 2^24 (exact boundary)
            0x01000001, // 2^24 + 1 (tie → even)
            0x01000003, // 2^24 + 3 (round up)
            0x7FFFFFFF, // i32::MAX (.w), u32 large (.wu)
            0x80000000, // i32::MIN (.w negative, |m| = 2^31)
            0xFFFFFFFF, // -1 (.w), u32::MAX (.wu)
            0xC0000000, // large negative (.w)
            0x00001234, // small positive
            0x40000000, // 2^30
            0x00800000, // 2^23
            0x00800001, // 2^23 + 1
        ]);
        let (instrs, mem) = build_unary_chunk(&cases, &mut |rd, rs1, i| {
            if i % 2 == 0 {
                fcvt_s_w(rd, rs1)
            } else {
                fcvt_s_wu(rd, rs1)
            }
        });
        prove_chunk(instrs, mem);
    }

    /// Prove one chunk per (mode, w/wu) float -> int opcode over ties, the
    /// |x| < 1 classes and the range boundaries.
    #[cfg(feature = "proving")]
    #[test]
    fn fuzz_prove_fcvt_f2i_all_modes() {
        let cases: Vec<u32> = vec![
            2.5f32.to_bits(),
            (-2.5f32).to_bits(),
            3.5f32.to_bits(),
            (-3.5f32).to_bits(),
            0.5f32.to_bits(),
            (-0.5f32).to_bits(),
            0x3F000001, // 0.5 + ulp
            0xBF000001,
            0x3EFFFFFF, // 0.5 - ulp
            0xBF7FFFFF, // -(1 - ulp)
            0x000116C2, // subnormal
            0x80000001, // -min subnormal
            0x80000000, // -0
            0x4A800001, // 2^22 + 0.5 (tie, even truncation)
            0xCAFFFFFF, // -(2^23 - 0.75)
            0x4EFFFFFF, // 2^31 - 128 (.w in range)
            0xCEFFFFFF, // -(2^31 - 128) (.w in range, negative)
            0x4F7FFFFF, // 2^32 - 256 (.wu in range, shift = 0... shift = 0)
            0x4F000000, // 2^31 (.w saturates, .wu in range)
            0xCF000001, // -(2^31 + 256)
        ];
        for (is_wu, mode) in ALL_F2I {
            let (instrs, mem) =
                build_unary_chunk(&cases, &mut |rd, rs1, _| fcvt_f2i(rd, rs1, is_wu, mode));
            prove_chunk(instrs, mem);
        }
    }

    /// Prove one chunk per (mode, w/wu) int -> float opcode over ties, exact
    /// values, sign boundaries and the carry-into-exponent path.
    #[cfg(feature = "proving")]
    #[test]
    fn fuzz_prove_fcvt_i2f_all_modes() {
        let cases: Vec<u32> = vec![
            0, 1, 0x01000001, // 2^24 + 1 (tie)
            0x01000003, // 2^24 + 3
            0x01000002, // exact
            0xFEFFFFFF, // -(2^24 + 1) (tie)
            0x7FFFFFFF, // i32::MAX
            0x80000000, // i32::MIN
            0x80000001, // i32::MIN + 1 / 2^31 + 1
            0x80000080, // 2^31 + 128 (tie as u32)
            0x80000081, // 2^31 + 129
            0xFFFFFFFF, // u32::MAX
            0xFFFFFF00, // exact as u32
            0x00800001, // 2^23 + 1 (exact)
            0xC0000000, // large negative
        ];
        for (is_wu, mode) in ALL_I2F {
            let (instrs, mem) =
                build_unary_chunk(&cases, &mut |rd, rs1, _| fcvt_i2f(rd, rs1, is_wu, mode));
            prove_chunk(instrs, mem);
        }
    }

    #[cfg(feature = "proving")]
    #[test]
    fn fuzz_prove_fma() {
        const OPS: [FmaddOp; 4] = [FmaddOp::Madd, FmaddOp::Msub, FmaddOp::Nmsub, FmaddOp::Nmadd];
        let mut rng = XorShift64::new(0xB0B0_0006);
        // Curated finite-path cases: ediff=0 cancellation, c=+-0, overflow ->
        // inf (add overflow and rounding carry), alignment sticky loss, deep
        // alignment, plus specials. (Op, a, b, c) — results must stay outside
        // the deferred bucket (subnormal/zero).
        let m = FmaddOp::Madd;
        let s = FmaddOp::Msub;
        let mut cases: Vec<(FmaddOp, u32, u32, u32)> = vec![
            (m, 0x3F800000, 0x3F800000, 0xBFC00000), // 1*1 + (-1.5) = -0.5
            (s, 0x40400000, 0x3F800000, 0xC0000000), // 3*1 - (-2) = 5
            (m, 0x25800000, 0x25800000, 0x00000000), // tiny product + 0
            (m, 0x25800000, 0x25800000, 0x80000000), // tiny product + (-0)
            (m, 0x7F7FFFFF, 0x40000000, 0x00000000), // MAX * 2 = inf
            (m, 0x7F7FFFFF, 0x3F800000, 0x7F7FFFFF), // MAX + MAX = inf
            (m, 0x7F7FFFFF, 0x3F800000, 0x73000000), // MAX + 2^103: tie -> inf
            (m, 0x3F801000, 0x3F801000, 0xBF800000), // (1+2^-12)^2 - 1
            (m, 0x3F800000, 0x3F800000, 0x0C800000), // 1 + tiny (deep)
            (s, 0x3F800000, 0x3F800000, 0x8C800000), // 1 - (-tiny) (deep)
            (m, 0x7F800000, 0x40000000, 0x3F800000), // inf * 2 + 1 = inf
            (m, 0x7F800000, 0x40000000, 0xFF800000), // inf * 2 + (-inf) = NaN
            (m, 0x7FC00000, 0x3F800000, 0x3F800000), // NaN
            (m, 0x00000000, 0x3F800000, 0x3F800000), // +0 * 1 + 1
            (m, 0x80000000, 0x3F800000, 0x3F800000), // -0 * 1 + 1
            (m, 0x00400000, 0x3F800000, 0x3F800000), // subnormal a
            (m, 0x3F800000, 0x40000000, 0xC0000000), // 1*2 + (-2) = +0
            (m, 0x80000000, 0x3F800000, 0x80000000), // -0 * 1 + -0 = -0
            (m, 0x00000000, 0x3F800000, 0x00400000), // +0 * 1 + subnormal c
            (m, 0x00800000, 0x00800000, 0x00800000), // min_norm^2 + min_norm
            (m, 0x00000001, 0x3F800000, 0x80000001), // min_sub - min_sub = +0
            (s, 0x00800000, 0x3F000000, 0x00000001), // min_norm*0.5 - min_sub
            (m, 0x007FFFFF, 0x007FFFFF, 0x00000000), // max_sub^2 + 0
            (m, 0x33800000, 0x33800000, 0x00000000), // deep underflow -> +0
        ];
        // Random operands with random signs (some subnormal/zero); all
        // results are provable — no deferred buckets remain.
        let mut i = 0usize;
        while cases.len() < 40 {
            i += 1;
            let gen = |rng: &mut XorShift64| {
                if i.is_multiple_of(4) {
                    ((rng.next_u32() % 255) << 23)
                        | (rng.next_u32() & 0x7FFFFF)
                        | ((rng.next_u32() & 1) << 31)
                } else {
                    ((rng.next_u32() % 254) + 1) << 23
                        | (rng.next_u32() & 0x7FFFFF)
                        | ((rng.next_u32() & 1) << 31)
                }
            };
            let (a, b, c) = (gen(&mut rng), gen(&mut rng), gen(&mut rng));
            let op = OPS[rng.next_u32() as usize % 4];
            cases.push((op, a, b, c));
        }
        // 10 rows per chunk: the register file has only 32 entries.
        for chunk in cases.chunks(10) {
            let triples: Vec<(u32, u32, u32)> =
                chunk.iter().map(|&(_, a, b, c)| (a, b, c)).collect();
            let (instrs, mem) =
                build_ternary_chunk(&triples, &mut |rd, rs1, rs2, rs3, i| match chunk[i].0 {
                    FmaddOp::Madd => fmadd_s(rd, rs1, rs2, rs3),
                    FmaddOp::Msub => fmsub_s(rd, rs1, rs2, rs3),
                    FmaddOp::Nmsub => fnmsub_s(rd, rs1, rs2, rs3),
                    FmaddOp::Nmadd => fnmadd_s(rd, rs1, rs2, rs3),
                });
            prove_chunk(instrs, mem);
        }
    }

    #[cfg(feature = "proving")]
    #[test]
    fn fuzz_prove_fdiv() {
        // Deterministic set exercising normal / overflow / NaN / inf / zero
        // paths, including +-0 / finite and subnormal results.
        let cases: Vec<(u32, u32)> = vec![
            (3.0f32.to_bits(), 2.0f32.to_bits()), // 1.5
            (7.0f32.to_bits(), 3.0f32.to_bits()), // 2.333...
            (1.0f32.to_bits(), 3.0f32.to_bits()), // 0.333...
            (5.0f32.to_bits(), 7.0f32.to_bits()),
            (1.5f32.to_bits(), 1.5f32.to_bits()),        // 1.0
            (f32::MAX.to_bits(), f32::MIN.to_bits()),    // overflow -> -inf
            (f32::NAN.to_bits(), 1.0f32.to_bits()),      // NaN
            (f32::INFINITY.to_bits(), 2.0f32.to_bits()), // inf/finite = inf
            (1.0f32.to_bits(), 0.0f32.to_bits()),        // finite/0 = inf
            (0.0f32.to_bits(), f32::INFINITY.to_bits()), // 0/inf = 0
            (0x3F800000, 0x3F800000),                    // 1/1 = 1
            (0x7F7FFFFF, 0x00800000),                    // MAX/MIN_NORMAL -> overflow
            (0x42C80000, 0x41A00000),                    // 100/20 = 5
            ((-1.0f32).to_bits(), 1.0f32.to_bits()),     // -1/1 = -1
            (0.0f32.to_bits(), 0.0f32.to_bits()),        // 0/0 = NaN
            (0.0f32.to_bits(), 3.0f32.to_bits()),        // +0 / 3 = +0
            (0x80000000, (-3.0f32).to_bits()),           // -0 / -3 = +0
            (0x00800000, 0x7F7FFFFF),                    // MIN_NORMAL / MAX -> subnormal result
            (0x3F800000, 0x7F000000),                    // 1 / huge -> subnormal result
            (0x00000001, 0x3F800000),                    // min subnormal / 1
            (0x3F800000, 0x00000001),                    // 1 / min subnormal -> overflow
            (0x007FFFFF, 0x40000000),                    // max subnormal * 2
            (0x00800000, 0x00400000),                    // MIN_NORMAL / subnormal
            (0x00000001, 0x00000001),                    // min subnormal / min subnormal = 1.0
        ];
        // 15 rows per chunk: the register file has only 32 entries.
        for chunk in cases.chunks(15) {
            let (instrs, mem) =
                build_binary_chunk(chunk, &mut |rd, rs1, rs2, _| fdiv_s(rd, rs1, rs2));
            prove_chunk(instrs, mem);
        }
    }

    #[cfg(feature = "proving")]
    #[test]
    fn fuzz_prove_fsqrt() {
        let cases: Vec<u32> = vec![
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            4.0f32.to_bits(),
            0.25f32.to_bits(),
            1e10f32.to_bits(),
            1.5f32.to_bits(),
            3.0f32.to_bits(),
            100.0f32.to_bits(),
            f32::MAX.to_bits(),
            f32::NAN.to_bits(),
            f32::INFINITY.to_bits(),
            0.0f32.to_bits(),
            (-0.0f32).to_bits(),
            (-1.0f32).to_bits(),
            f32::MIN.to_bits(),
            0x00800000,            // MIN_NORMAL
            0x7F7FFFFF,            // MAX
            0x00000001,            // min subnormal
            0x007FFFFF,            // max subnormal
            0x00400000,            // mid subnormal
            0x3FA00000,            // 1.25
            0x40A00000,            // 5.0
            0x00200000,            // subnormal
            (-100.0f32).to_bits(), // negative -> NaN
            0x00100000,            // subnormal
            0x80100000,            // negative subnormal -> NaN
            0x80000001,            // negative min subnormal -> NaN
        ];
        let (instrs, mem) = build_unary_chunk(&cases, &mut |rd, rs1, _| fsqrt_s(rd, rs1));
        prove_chunk(instrs, mem);
    }

    #[cfg(feature = "proving")]
    #[test]
    fn fuzz_prove_fmul() {
        // Deterministic set exercising normal / overflow / subnormal / underflow
        // / NaN / inf / zero paths of the finite constraints.
        let cases: Vec<(u32, u32)> = vec![
            (3.0f32.to_bits(), 4.0f32.to_bits()),
            (f32::MAX.to_bits(), f32::MAX.to_bits()),
            (f32::NAN.to_bits(), 1.0f32.to_bits()),
            (f32::INFINITY.to_bits(), 2.0f32.to_bits()),
            (0.0f32.to_bits(), 5.0f32.to_bits()),
            ((-3.0f32).to_bits(), 7.0f32.to_bits()),
            (0x3C << 23, 0x3C << 23), // exp 60*60 → subnormal result
            (0x43 << 23, 0x43 << 23), // tiny → underflow 0
            (1.5f32.to_bits(), 1.5f32.to_bits()),
            (0x00000001, 0x3F800000), // min subnormal * 1.0
            (0x00000001, 0x00000001), // min subnormal^2 -> +0
            (0x007FFFFF, 0x3F800000), // max subnormal * 1.0
            (0x00400000, 0x40000000), // subnormal * 2.0
            (0x80400000, 0x40000000), // negative subnormal * 2.0
            (0x00000001, 0x7F7FFFFF), // min subnormal * MAX
        ];
        let (instrs, mem) = build_binary_chunk(&cases, &mut |rd, rs1, rs2, _| fmul_s(rd, rs1, rs2));
        prove_chunk(instrs, mem);
    }

    fn sign_exp_mant(sign: u32, exp: u32, mant: u32) -> u32 {
        (sign << 31) | (exp << 23) | (mant & 0x7FFFFF)
    }

    #[cfg(feature = "proving")]
    #[test]
    fn fuzz_prove_fadd() {
        let mut rng = XorShift64::new(0xB0B0_0009);
        let mut cases: Vec<(u32, u32)> = (0..8)
            .map(|_| (rand_bits(&mut rng), rand_bits(&mut rng)))
            .collect();
        // Same-sign both-normal (magnitude add).
        for _ in 0..3 {
            let sign = ((rng.next_u32()) & 1) << 31;
            let ea = (rng.next_u32() % 254) + 1;
            let eb = (rng.next_u32() % 254) + 1;
            cases.push((
                sign | (ea << 23) | (rng.next_u32() & 0x7FFFFF),
                sign | (eb << 23) | (rng.next_u32() & 0x7FFFFF),
            ));
        }
        // Opposite-sign both-normal (cancellation path): various ediffs.
        for _ in 0..3 {
            let ea = (rng.next_u32() % 254) + 1;
            let eb = (rng.next_u32() % 254) + 1;
            cases.push((
                (ea << 23) | (rng.next_u32() & 0x7FFFFF),
                (1 << 31) | (eb << 23) | (rng.next_u32() & 0x7FFFFF),
            ));
        }
        // Heavy cancellation (close magnitudes, large left shift).
        cases.push((0x3f800000, 0xbf800001)); // 1.0 + (-(1.0+tiny))
                                              // Deep opposite-sign (ediff >= 25): result is the larger operand (except pow2 binade boundary).
        cases.push((0x74800000, 0x84800000)); // 2^100 + (-2^-5ish... tiny)
        cases.push((0x3F800000, 0x80800000)); // 1.0 + (-min_normal)
        cases.push((0x00800000, 0xBF800000)); // min_normal + (-1.0)
                                              // Exact-zero and subnormal cancellation results.
        cases.push((0x3F800000, 0xBF800000)); // 1.0 + (-1.0) = +0
        cases.push((0x00800000, 0x80800001)); // min_normal - (min_normal+1ulp)
        cases.push((0x00800000, 0x807FFFFF)); // min_normal - (min_normal-1ulp)
        cases.push((0x00000001, 0x80000001)); // min_sub - min_sub = +0
                                              // Subnormal operands (incl. both-subnormal -> subnormal result).
        cases.push((0x00000001, 0x3F800000)); // min subnormal + 1.0
        cases.push((0x00400000, 0x80400000)); // subnormal - subnormal
        cases.push((0x00000001, 0x00000001)); // min_sub + min_sub = 2*min_sub
        cases.push((0x007FFFFF, 0x007FFFFF)); // max_sub + max_sub (round to normal)
        cases.push((0x00400000, 0x00000001)); // sub + min_sub
                                              // 15 rows per chunk: the register file has only 32 entries.
        for chunk in cases.chunks(15) {
            let (instrs, mem) =
                build_binary_chunk(chunk, &mut |rd, rs1, rs2, _| fadd_s(rd, rs1, rs2));
            prove_chunk(instrs, mem);
        }
    }

    #[cfg(feature = "proving")]
    #[test]
    fn fuzz_prove_fsub() {
        let mut rng = XorShift64::new(0xB0B0_000A);
        let mut cases: Vec<(u32, u32)> = (0..6)
            .map(|_| (rand_bits(&mut rng), rand_bits(&mut rng)))
            .collect();
        // Opposite-sign both-normal (magnitude add, no-cancellation path).
        for _ in 0..3 {
            let sa = (rng.next_u32()) & 1;
            let sb = 1 - sa;
            let ea = (rng.next_u32() % 254) + 1;
            let eb = (rng.next_u32() % 254) + 1;
            cases.push((
                (sa << 31) | (ea << 23) | (rng.next_u32() & 0x7FFFFF),
                (sb << 31) | (eb << 23) | (rng.next_u32() & 0x7FFFFF),
            ));
        }
        // Same-sign both-normal (cancellation path): various ediffs.
        for _ in 0..3 {
            let sign = (rng.next_u32() & 1) << 31;
            let ea = (rng.next_u32() % 254) + 1;
            let eb = (rng.next_u32() % 254) + 1;
            cases.push((
                sign | (ea << 23) | (rng.next_u32() & 0x7FFFFF),
                sign | (eb << 23) | (rng.next_u32() & 0x7FFFFF),
            ));
        }
        // Heavy cancellation (close magnitudes).
        cases.push((0x3f800000, 0x3f800001)); // 1.0 - (1.0+tiny)
                                              // Deep same-sign (ediff >= 25): result is the larger operand (except pow2 binade boundary for fsub).
        cases.push((0x74800000, 0x04800000)); // 2^100 - tiny
        cases.push((0x04800000, 0x74800000)); // tiny - 2^100 (negative result)
        cases.push((0x3F800000, 0x00800000)); // 1.0 - min_normal
                                              // Exact-zero and subnormal cancellation results.
        cases.push((0x3F800000, 0x3F800000)); // 1.0 - 1.0 = +0
        cases.push((0x00800000, 0x00800001)); // min_normal - (min_normal+1ulp)
        cases.push((0x00800001, 0x00800000)); // (min_normal+1ulp) - min_normal
        cases.push((0x00000001, 0x00000001)); // min_sub - min_sub = +0
                                              // Subnormal operands (incl. both-subnormal -> subnormal result).
        cases.push((0x00000001, 0x3F800000)); // min subnormal - 1.0
        cases.push((0x00400000, 0x00800000)); // subnormal - subnormal (neg)
        cases.push((0x00000001, 0x80000001)); // min_sub - (-min_sub) = 2*min_sub
        cases.push((0x807FFFFF, 0x007FFFFF)); // max_sub - (-max_sub) -> normal
        cases.push((0x80400000, 0x00000001)); // -sub - (-min_sub)
                                              // 15 rows per chunk: the register file has only 32 entries.
        for chunk in cases.chunks(15) {
            let (instrs, mem) =
                build_binary_chunk(chunk, &mut |rd, rs1, rs2, _| fsub_s(rd, rs1, rs2));
            prove_chunk(instrs, mem);
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Guest program test: builds a real rv32im ELF with inline-asm F instructions,
// transpiles with Zfinx, and executes through the VM.
// ════════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod guest_program_tests {
    use std::{fs::read, path::PathBuf};

    use openvm_build::{build_guest_package, get_package, GuestOptions, TargetFilter};
    use openvm_instructions::exe::VmExe;
    use openvm_rv32f_transpiler::Rv32FTranspilerExtension;
    use openvm_rv32im_transpiler::{
        Rv32ITranspilerExtension, Rv32IoTranspilerExtension, Rv32MTranspilerExtension,
    };
    use openvm_transpiler::{
        elf::Elf, openvm_platform::memory::MEM_SIZE, transpiler::Transpiler, FromElf,
    };

    use super::*;

    fn programs_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("programs")
    }

    fn build_and_run_dot3(a: [f32; 3], b: [f32; 3]) -> u32 {
        let manifest_dir = programs_dir();
        let pkg = get_package(&manifest_dir);
        let guest_opts = GuestOptions::default();
        let output_dir = build_guest_package(
            &pkg,
            &guest_opts,
            None,
            &Some(TargetFilter {
                name: "float_ops".to_string(),
                kind: "example".to_string(),
            }),
        )
        .expect("failed to build guest program");

        let elf_path = output_dir.join("float_ops");
        let data = read(&elf_path).expect("failed to read ELF");
        let elf = Elf::decode(&data, MEM_SIZE as u32).expect("failed to decode ELF");

        let exe = VmExe::from_elf(
            elf,
            Transpiler::<F>::default()
                .with_extension(Rv32ITranspilerExtension)
                .with_extension(Rv32MTranspilerExtension)
                .with_extension(Rv32IoTranspilerExtension)
                .with_extension(Rv32FTranspilerExtension::default()), // Zfinx mode
        )
        .expect("failed to transpile");

        // Provide inputs: each read() call consumes one Vec<F> chunk from input_stream.
        // Order: ax, ay, az, bx, by, bz
        let to_fields =
            |v: u32| -> Vec<F> { v.to_le_bytes().iter().map(|b| F::from_u8(*b)).collect() };
        let mut streams = openvm_circuit::arch::Streams::<F>::default();
        for &v in &[
            a[0].to_bits(),
            a[1].to_bits(),
            a[2].to_bits(),
            b[0].to_bits(),
            b[1].to_bits(),
            b[2].to_bits(),
        ] {
            streams.input_stream.push_back(to_fields(v));
        }

        let config = Rv32FConfig::default();
        let executor = VmExecutor::new(config).expect("failed to create executor");
        let instance = executor.instance(&exe).expect("failed to create instance");
        let _state = instance.execute(streams, None).expect("execution failed");

        // Read the dot3 result from public values slot 0
        let bytes: [u8; 4] = unsafe { _state.memory.read::<u8, 4>(3, 0) };
        u32::from_le_bytes(bytes)
    }

    /// Compute dot3 on the host with the same evaluation order as JoltPhysics:
    /// ((ax*bx) + (ay*by)) + (az*bz)
    fn host_dot3(a: [f32; 3], b: [f32; 3]) -> u32 {
        let m1 = a[0] * b[0];
        let m2 = a[1] * b[1];
        let m3 = a[2] * b[2];
        let s1 = m1 + m2;
        (s1 + m3).to_bits()
    }

    #[test]
    fn test_guest_dot3_basic() {
        let a = [1.0f32, 2.0, 3.0];
        let b = [4.0f32, 5.0, 6.0];
        let result = build_and_run_dot3(a, b);
        assert_eq!(result, host_dot3(a, b), "dot3([1,2,3],[4,5,6]) = 32");
    }

    #[test]
    fn test_guest_dot3_fractions() {
        let a = [0.1f32, 0.2, 0.3];
        let b = [1.0f32, 1.0, 1.0];
        let result = build_and_run_dot3(a, b);
        assert_eq!(result, host_dot3(a, b), "dot3 with fractions");
    }

    #[test]
    fn test_guest_dot3_negative() {
        let a = [-1.0f32, 2.0, -3.0];
        let b = [4.0f32, -5.0, 6.0];
        let result = build_and_run_dot3(a, b);
        assert_eq!(result, host_dot3(a, b), "dot3 with negatives = -32");
    }

    #[test]
    fn test_guest_dot3_physics_like() {
        // Physics-like values: position/velocity magnitudes
        let a = [9.81f32, -0.001, 3.5];
        let b = [0.3048f32, 1000.0, -2.0];
        let result = build_and_run_dot3(a, b);
        assert_eq!(result, host_dot3(a, b), "physics-like dot3");
    }

    /// Helper: build a guest example, transpile, and run air_test.
    #[cfg(feature = "proving")]
    fn prove_guest_example(example_name: &str) {
        use openvm_circuit::utils::air_test;
        use openvm_rv32f_circuit::Rv32FCpuBuilder;

        let manifest_dir = programs_dir();
        let pkg = get_package(&manifest_dir);
        let guest_opts = GuestOptions::default();
        let output_dir = build_guest_package(
            &pkg,
            &guest_opts,
            None,
            &Some(TargetFilter {
                name: example_name.to_string(),
                kind: "example".to_string(),
            }),
        )
        .unwrap_or_else(|e| panic!("failed to build guest program {example_name}: {e:?}"));

        let elf_path = output_dir.join(example_name);
        let data = read(&elf_path).expect("failed to read ELF");
        let elf = Elf::decode(&data, MEM_SIZE as u32).expect("failed to decode ELF");

        let exe = VmExe::from_elf(
            elf,
            Transpiler::<F>::default()
                .with_extension(Rv32ITranspilerExtension)
                .with_extension(Rv32MTranspilerExtension)
                .with_extension(Rv32IoTranspilerExtension)
                .with_extension(Rv32FTranspilerExtension::default()),
        )
        .expect("failed to transpile");

        let config = Rv32FConfig::default();
        air_test(Rv32FCpuBuilder, config, exe);
    }

    #[cfg(feature = "proving")]
    #[test]
    fn test_prove_fmul_only() {
        prove_guest_example("fmul_only");
    }

    #[cfg(feature = "proving")]
    #[test]
    fn test_prove_fadd_only() {
        prove_guest_example("fadd_only");
    }

    #[cfg(feature = "proving")]
    #[test]
    fn test_prove_dot3() {
        prove_guest_example("dot3_prove");
    }

    #[cfg(feature = "proving")]
    #[test]
    fn test_prove_fminmax() {
        prove_guest_example("fminmax_prove");
    }

    #[cfg(feature = "proving")]
    #[test]
    fn test_prove_fcmp() {
        prove_guest_example("fcmp_prove");
    }

    #[cfg(feature = "proving")]
    #[test]
    fn test_prove_fcvt() {
        prove_guest_example("fcvt_prove");
    }

    #[cfg(feature = "proving")]
    #[test]
    fn test_prove_fma() {
        prove_guest_example("fma_prove");
    }

    #[cfg(feature = "proving")]
    #[test]
    fn test_prove_fdiv() {
        prove_guest_example("fdiv_prove");
    }

    #[cfg(feature = "proving")]
    #[test]
    fn test_prove_fsqrt() {
        prove_guest_example("fsqrt_prove");
    }
}

/// Chip-level proving tests: hand-built programs run through air_test.
#[cfg(feature = "proving")]
#[cfg(test)]
mod chip_proving_tests {
    use openvm_circuit::utils::air_test;
    use openvm_rv32f_circuit::Rv32FCpuBuilder;

    use super::*;

    fn prove_program(instructions: Vec<Instruction<F>>, init_memory: SparseMemoryImage) {
        let program = Program::new_without_debug_infos(&instructions, 0);
        let exe = VmExe::new(program).with_init_memory(init_memory);
        air_test(Rv32FCpuBuilder, Rv32FConfig::default(), exe);
    }

    #[test]
    fn test_prove_fcvt_s_w_single() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg_bits(&mut mem, 1, (-42i32) as u32);
        prove_program(vec![fcvt_s_w(0, 1), terminate()], mem);
    }

    #[test]
    fn test_prove_fcvt_s_wu_single() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg_bits(&mut mem, 1, 42);
        prove_program(vec![fcvt_s_wu(0, 1), terminate()], mem);
    }

    #[test]
    fn test_prove_fclass_single() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg(&mut mem, 1, 1.5);
        prove_program(vec![fclass_s(0, 1), terminate()], mem);
    }

    #[test]
    fn test_prove_fcvt_w_s_single() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg(&mut mem, 1, 3.7);
        prove_program(vec![fcvt_w_s(0, 1), terminate()], mem);
    }

    #[test]
    fn test_prove_fcvt_wu_s_single() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg(&mut mem, 1, 3.7);
        prove_program(vec![fcvt_wu_s(0, 1), terminate()], mem);
    }

    #[test]
    fn test_prove_fadd_basic() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg(&mut mem, 1, 1.5);
        write_fp_reg(&mut mem, 2, 2.5);
        prove_program(vec![fadd_s(0, 1, 2), terminate()], mem);
    }

    #[test]
    fn test_prove_fadd_neg() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg(&mut mem, 1, -3.0);
        write_fp_reg(&mut mem, 2, 7.0);
        prove_program(vec![fadd_s(0, 1, 2), terminate()], mem);
    }

    #[test]
    fn test_prove_fsub_basic() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg(&mut mem, 1, 7.0);
        write_fp_reg(&mut mem, 2, 3.0);
        prove_program(vec![fsub_s(0, 1, 2), terminate()], mem);
    }

    #[test]
    fn test_prove_fsub_special() {
        // Exercises the special-case selectors: inf - finite = inf,
        // and inf - inf = NaN.
        let mut mem = SparseMemoryImage::new();
        write_fp_reg(&mut mem, 1, f32::INFINITY);
        write_fp_reg(&mut mem, 2, 3.0);
        write_fp_reg(&mut mem, 3, f32::NEG_INFINITY);
        prove_program(
            vec![
                fsub_s(0, 1, 2), // +inf - 3 = +inf
                fsub_s(4, 1, 3), // +inf - -inf = +inf
                terminate(),
            ],
            mem,
        );
    }

    #[test]
    fn test_prove_fmul_basic() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg(&mut mem, 1, 3.0);
        write_fp_reg(&mut mem, 2, 4.0);
        prove_program(vec![fmul_s(0, 1, 2), terminate()], mem);
    }

    #[test]
    fn test_prove_fmul_overflow() {
        // MAX * MAX = +inf (exercises the finite overflow -> inf path).
        let mut mem = SparseMemoryImage::new();
        write_fp_reg(&mut mem, 1, f32::MAX);
        write_fp_reg(&mut mem, 2, f32::MAX);
        prove_program(vec![fmul_s(0, 1, 2), terminate()], mem);
    }

    #[test]
    fn test_prove_fmul_edge_cases() {
        let cases: &[(u32, f32, f32)] = &[(1, 1e20, 1e-20)];
        let mut mem = SparseMemoryImage::new();
        for &(idx, a, b) in cases {
            write_fp_reg(&mut mem, idx * 2, a);
            write_fp_reg(&mut mem, idx * 2 + 1, b);
        }
        let mut instrs = Vec::new();
        for &(idx, _, _) in cases {
            instrs.push(fmul_s(0, idx * 2, idx * 2 + 1));
        }
        instrs.push(terminate());
        prove_program(instrs, mem);
    }

    #[test]
    fn test_prove_fmv() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg_bits(&mut mem, 1, 3.5f32.to_bits());
        write_fp_reg_bits(&mut mem, 2, (-2.25f32).to_bits());
        prove_program(
            vec![
                fmv_x_s(5, 1), // f5 = 3.5 bits
                fmv_x_s(6, 2), // f6 = -2.25 bits
                fmv_s_x(7, 5), // f7 = 3.5 bits
                terminate(),
            ],
            mem,
        );
    }

    #[test]
    fn test_prove_flw_fsw() {
        let mut mem = SparseMemoryImage::new();
        write_int_reg_bits(&mut mem, 1, 0x1000);
        write_mem_bytes(&mut mem, 0x1000, 3.5f32.to_bits());
        write_fp_reg_bits(&mut mem, 2, (-2.25f32).to_bits());
        prove_program(
            vec![
                flw(5, 1, 0),  // f5 = load(0x1000) = 3.5
                fsw(1, 2, 0),  // store f2 (-2.25) to memory[0x1000]
                flw(6, 1, 16), // f6 = load(0x1010) = 0
                fsw(1, 5, 16), // store f5 (3.5) to memory[0x1010]
                flw(7, 1, 16), // f7 = load(0x1010) = 3.5
                terminate(),
            ],
            mem,
        );
    }

    #[test]
    fn test_prove_flw_fsw_fuzz() {
        // Random 4-aligned addresses / values through store-then-load round trips.
        let mut mem = SparseMemoryImage::new();
        let mut instrs = Vec::new();
        let mut rng = 0x5EED_1234u64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        write_int_reg_bits(&mut mem, 1, 0x1000);
        for i in 0..12u32 {
            let rd = 10 + i; // FP dest reg
            let src = 5 + i; // FP source reg
            let val = next() as u32;
            write_fp_reg_bits(&mut mem, src, val);
            let off = (next() as u32) & 0xFFC; // 4-aligned
            instrs.push(fsw(1, src, off));
            instrs.push(flw(rd, 1, off));
        }
        instrs.push(terminate());
        prove_program(instrs, mem);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// STARK-level bite-checks (hardening item 2)
//
// Each bite-check builds a full proving context, verifies the honest trace
// satisfies every constraint + LogUp bus balance, then corrupts a single
// witness column and asserts the corruption is caught by the debug constraint
// checker (the same checks `air_test` runs before proving).
// ════════════════════════════════════════════════════════════════════════════

#[cfg(feature = "proving")]
#[cfg(test)]
mod bite_checks {
    use openvm_circuit::arch::{
        debug_proving_ctx, execution_mode::Segment, PreflightExecutionOutput, Streams,
        VirtualMachine,
    };
    use openvm_circuit_primitives::StructReflectionHelper;
    use openvm_rv32f_circuit::{adapters::Rv32FpAdapterCols, Rv32FCpuBuilder};
    use openvm_stark_sdk::{
        config::baby_bear_poseidon2::BabyBearPoseidon2CpuEngine,
        openvm_stark_backend::{
            p3_field::PrimeCharacteristicRing, prover::ProvingContext, StarkEngine, SystemParams,
        },
    };

    use super::*;

    /// Absolute trace column index of a core column, given the adapter cols type
    /// `A` (u8 instantiation: `size_of` == number of columns) and core cols type `C`.
    fn core_col<A, C>(name: &str) -> usize
    where
        C: StructReflectionHelper,
    {
        std::mem::size_of::<A>()
            + C::struct_reflection()
                .unwrap()
                .iter()
                .position(|n| n == name)
                .unwrap_or_else(|| panic!("core column {name} not found"))
    }

    /// Trace column index of an adapter column, given the adapter cols type `A`.
    fn adapter_col<A>(name: &str) -> usize
    where
        A: StructReflectionHelper,
    {
        A::struct_reflection()
            .unwrap()
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("adapter column {name} not found"))
    }

    type E = BabyBearPoseidon2CpuEngine;

    /// Runs a single program to a proving context (honest). Panics if the honest
    /// trace does not satisfy all constraints + LogUp balances.
    fn build_ctx(
        instrs: Vec<Instruction<F>>,
        init_memory: SparseMemoryImage,
        config: Rv32FConfig,
    ) -> (
        VirtualMachine<E, Rv32FCpuBuilder>,
        ProvingContext<<E as StarkEngine>::PB>,
    ) {
        let program = Program::new_without_debug_infos(&instrs, 0);
        let exe = VmExe::new(program).with_init_memory(init_memory);
        let params = SystemParams::new_for_testing(22);
        let engine = E::new(params);
        let (mut vm, _pk) =
            VirtualMachine::<E, Rv32FCpuBuilder>::new_with_keygen(engine, Rv32FCpuBuilder, config)
                .expect("keygen");
        let metered_ctx = vm.build_metered_ctx(&exe);
        let (segments, _) = vm
            .metered_interpreter(&exe)
            .expect("metered interpreter")
            .execute_metered(Streams::default(), metered_ctx.clone())
            .expect("metered execution");
        let cached_program_trace = vm.commit_program_on_device(&exe.program);
        vm.load_program(cached_program_trace);
        let mut preflight_interpreter = vm
            .preflight_interpreter(&exe)
            .expect("preflight interpreter");
        let mut state = Some(vm.create_initial_state(&exe, Streams::default()));
        let mut ctx = None;
        for segment in &segments {
            let Segment {
                num_insns,
                trace_heights,
                ..
            } = segment.clone();
            let from_state = Option::take(&mut state).expect("state");
            vm.transport_init_memory_to_device(&from_state.memory);
            let PreflightExecutionOutput {
                system_records,
                record_arenas,
                to_state,
            } = vm
                .execute_preflight(
                    &mut preflight_interpreter,
                    from_state,
                    Some(num_insns),
                    &trace_heights,
                )
                .expect("preflight");
            state = Some(to_state);
            ctx = Some(
                vm.generate_proving_ctx(system_records, record_arenas)
                    .expect("proving ctx"),
            );
        }
        let ctx = ctx.expect("empty segments");
        debug_proving_ctx(&vm, &ctx);
        (vm, ctx)
    }

    /// Corrupts cell `(row, col)` of the AIR whose name contains `air_name_substr`
    /// and asserts the corrupted trace is rejected by the constraint + LogUp check.
    fn bite_check(
        instrs: Vec<Instruction<F>>,
        init_memory: SparseMemoryImage,
        air_name_substr: &str,
        row: usize,
        col: usize,
        bad_val: u32,
    ) {
        bite_check_config(
            instrs,
            init_memory,
            Rv32FConfig::default(),
            air_name_substr,
            row,
            col,
            bad_val,
        );
    }

    /// Like [bite_check] but with an explicit VM config (e.g. F-extension mode).
    fn bite_check_config(
        instrs: Vec<Instruction<F>>,
        init_memory: SparseMemoryImage,
        config: Rv32FConfig,
        air_name_substr: &str,
        row: usize,
        col: usize,
        bad_val: u32,
    ) {
        let (vm, mut ctx) = build_ctx(instrs, init_memory, config);
        let air_id = vm
            .air_names()
            .position(|n| n.contains(air_name_substr))
            .unwrap_or_else(|| panic!("no air matching {air_name_substr}"));
        let (_, air_ctx) = ctx
            .per_trace
            .iter_mut()
            .find(|(id, _)| *id == air_id)
            .unwrap_or_else(|| panic!("air {air_name_substr} has no non-empty trace"));
        let width = air_ctx.common_main.width;
        let height = air_ctx.common_main.values.len() / width;
        assert!(
            row < height,
            "bite row {row} out of bounds (height {height})"
        );
        assert!(col < width, "bite col {col} out of bounds (width {width})");
        air_ctx.common_main.values[row * width + col] =
            <_ as PrimeCharacteristicRing>::from_u32(bad_val);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            debug_proving_ctx(&vm, &ctx);
        }));
        assert!(
            caught.is_err(),
            "corruption of {air_name_substr} (row={row}, col={col} -> {bad_val:#x}) was NOT caught"
        );
    }

    /// Bite-check for a binary op: corrupt the low result byte.
    fn bite_result_binary<A, C>(
        rd: u32,
        rs1: u32,
        rs2: u32,
        a: f32,
        b: f32,
        air: &str,
        make: impl Fn(u32, u32, u32) -> Instruction<F>,
    ) where
        C: StructReflectionHelper,
    {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg(&mut mem, rs1, a);
        write_fp_reg(&mut mem, rs2, b);
        let col = core_col::<A, C>("result__0");
        bite_check(
            vec![make(rd, rs1, rs2), terminate()],
            mem,
            air,
            0,
            col,
            0x55,
        );
    }

    /// Bite-check for a unary op: corrupt the low result byte.
    fn bite_result_unary<A, C>(
        rd: u32,
        rs1: u32,
        a: u32,
        air: &str,
        make: impl Fn(u32, u32) -> Instruction<F>,
    ) where
        C: StructReflectionHelper,
    {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg_bits(&mut mem, rs1, a);
        let col = core_col::<A, C>("result__0");
        bite_check(vec![make(rd, rs1), terminate()], mem, air, 0, col, 0x55);
    }

    use openvm_rv32f_circuit::adapters::{
        Rv32Fp3AdapterCols, Rv32FpMemAdapterCols, Rv32FpMoveAdapterCols, Rv32FpUnaryAdapterCols,
    };
    use openvm_rv32f_circuit::{
        fadd::FaddCoreCols, fclass::FclassCoreCols, fcmp::FcmpCoreCols, fcvt_f2i::FcvtF2ICoreCols,
        fcvt_i2f::FcvtI2FCoreCols, fdiv::FdivCoreCols, fma::FmaCoreCols, fmem::FmemCoreCols,
        fminmax::FminmaxCoreCols, fmul::FmulCoreCols, fsgnj::FsgnjCoreCols, fsqrt::FsqrtCoreCols,
        fsub::FsubCoreCols, fxfer::FxferCoreCols,
    };

    // ── fadd ────────────────────────────────────────────────────────────
    #[test]
    fn bite_fadd_result_byte() {
        bite_result_binary::<Rv32FpAdapterCols<u8>, FaddCoreCols<F>>(
            0,
            1,
            2,
            1.5,
            2.5,
            "FaddCoreAir",
            fadd_s,
        );
    }

    // ── fsub ────────────────────────────────────────────────────────────
    #[test]
    fn bite_fsub_result_byte() {
        bite_result_binary::<Rv32FpAdapterCols<u8>, FsubCoreCols<F>>(
            0,
            1,
            2,
            7.0,
            3.0,
            "FsubCoreAir",
            fsub_s,
        );
    }

    // ── fmul ────────────────────────────────────────────────────────────
    #[test]
    fn bite_fmul_result_byte() {
        bite_result_binary::<Rv32FpAdapterCols<u8>, FmulCoreCols<F>>(
            0,
            1,
            2,
            3.0,
            4.0,
            "FmulCoreAir",
            fmul_s,
        );
    }

    // ── fdiv ────────────────────────────────────────────────────────────
    #[test]
    fn bite_fdiv_result_byte() {
        bite_result_binary::<Rv32FpAdapterCols<u8>, FdivCoreCols<F>>(
            0,
            1,
            2,
            7.0,
            2.0,
            "FdivCoreAir",
            fdiv_s,
        );
    }

    // ── fsgnj ───────────────────────────────────────────────────────────
    #[test]
    fn bite_fsgnj_result_byte() {
        bite_result_binary::<Rv32FpAdapterCols<u8>, FsgnjCoreCols<F>>(
            0,
            1,
            2,
            3.5,
            -2.0,
            "FsgnjCoreAir",
            fsgnj_s,
        );
    }

    // ── fminmax ─────────────────────────────────────────────────────────
    #[test]
    fn bite_fminmax_result_byte() {
        bite_result_binary::<Rv32FpAdapterCols<u8>, FminmaxCoreCols<F>>(
            0,
            1,
            2,
            3.0,
            4.0,
            "FminmaxCoreAir",
            fmin_s,
        );
    }

    // ── fcmp ────────────────────────────────────────────────────────────
    #[test]
    fn bite_fcmp_result_byte() {
        bite_result_binary::<Rv32FpAdapterCols<u8>, FcmpCoreCols<F>>(
            0,
            1,
            2,
            1.0,
            2.0,
            "FcmpCoreAir",
            fle_s,
        );
    }

    // ── fclass ──────────────────────────────────────────────────────────
    #[test]
    fn bite_fclass_result_byte() {
        bite_result_unary::<Rv32FpUnaryAdapterCols<u8>, FclassCoreCols<F>>(
            0,
            1,
            1.5f32.to_bits(),
            "FclassCoreAir",
            fclass_s,
        );
    }

    // ── fcvt_f2i ────────────────────────────────────────────────────────
    #[test]
    fn bite_fcvt_f2i_result_byte() {
        bite_result_unary::<Rv32FpUnaryAdapterCols<u8>, FcvtF2ICoreCols<F>>(
            0,
            1,
            3.7f32.to_bits(),
            "FcvtF2ICoreAir",
            fcvt_w_s,
        );
    }

    // ── fcvt_i2f ────────────────────────────────────────────────────────
    #[test]
    fn bite_fcvt_i2f_result_byte() {
        bite_result_unary::<Rv32FpUnaryAdapterCols<u8>, FcvtI2FCoreCols<F>>(
            0,
            1,
            42,
            "FcvtI2FCoreAir",
            fcvt_s_w,
        );
    }

    /// fcvt.w.s rdn of 2.5: honest `round_up` is 0 (floor); force it to 1.
    #[test]
    fn bite_fcvt_f2i_round_up_floor() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg_bits(&mut mem, 1, 2.5f32.to_bits());
        let col = core_col::<Rv32FpUnaryAdapterCols<u8>, FcvtF2ICoreCols<F>>("round_up");
        bite_check(
            vec![fcvt_f2i(5, 1, false, RoundingMode::Rdn), terminate()],
            mem,
            "FcvtF2ICoreAir",
            0,
            col,
            1,
        );
    }

    /// fcvt.w.s rne of 2.5: honest `lsb` is 0 (truncation 2 is even); force 1
    /// (would make the tie round up to 3).
    #[test]
    fn bite_fcvt_f2i_lsb_tie_break() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg_bits(&mut mem, 1, 2.5f32.to_bits());
        let col = core_col::<Rv32FpUnaryAdapterCols<u8>, FcvtF2ICoreCols<F>>("lsb");
        bite_check(
            vec![fcvt_f2i(5, 1, false, RoundingMode::Rne), terminate()],
            mem,
            "FcvtF2ICoreAir",
            0,
            col,
            1,
        );
    }

    /// fcvt.w.s rmm of 0.5 (|x| < 1 path: the shift gadget is disabled, the
    /// fraction is classified from exponent/mantissa): honest `sticky` is 0;
    /// force 1.
    #[test]
    fn bite_fcvt_f2i_small_sticky() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg_bits(&mut mem, 1, 0.5f32.to_bits());
        let col = core_col::<Rv32FpUnaryAdapterCols<u8>, FcvtF2ICoreCols<F>>("shrn__sticky");
        bite_check(
            vec![fcvt_f2i(5, 1, false, RoundingMode::Rmm), terminate()],
            mem,
            "FcvtF2ICoreAir",
            0,
            col,
            1,
        );
    }

    /// A mode flag must be pinned to the opcode: on an `rdn` row, force
    /// `rne_flag` to 1.
    #[test]
    fn bite_fcvt_f2i_mode_flag() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg_bits(&mut mem, 1, 2.5f32.to_bits());
        let col = core_col::<Rv32FpUnaryAdapterCols<u8>, FcvtF2ICoreCols<F>>("rne_flag");
        bite_check(
            vec![fcvt_f2i(5, 1, false, RoundingMode::Rdn), terminate()],
            mem,
            "FcvtF2ICoreAir",
            0,
            col,
            1,
        );
    }

    /// fcvt.s.wu rup of u32::MAX: honest `round_up` is 1 (carry into the
    /// exponent); force 0.
    #[test]
    fn bite_fcvt_i2f_round_up_ceil() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg_bits(&mut mem, 1, u32::MAX);
        let col = core_col::<Rv32FpUnaryAdapterCols<u8>, FcvtI2FCoreCols<F>>("round_up");
        bite_check(
            vec![fcvt_i2f(5, 1, true, RoundingMode::Rup), terminate()],
            mem,
            "FcvtI2FCoreAir",
            0,
            col,
            0,
        );
    }

    /// A mode flag must be pinned to the opcode: on a `rup` row, force
    /// `rtz_flag` to 1.
    #[test]
    fn bite_fcvt_i2f_mode_flag() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg_bits(&mut mem, 1, u32::MAX);
        let col = core_col::<Rv32FpUnaryAdapterCols<u8>, FcvtI2FCoreCols<F>>("rtz_flag");
        bite_check(
            vec![fcvt_i2f(5, 1, true, RoundingMode::Rup), terminate()],
            mem,
            "FcvtI2FCoreAir",
            0,
            col,
            1,
        );
    }

    // ── fsqrt ───────────────────────────────────────────────────────────
    #[test]
    fn bite_fsqrt_result_byte() {
        bite_result_unary::<Rv32FpUnaryAdapterCols<u8>, FsqrtCoreCols<F>>(
            0,
            1,
            4.0f32.to_bits(),
            "FsqrtCoreAir",
            fsqrt_s,
        );
    }

    // ── fma ─────────────────────────────────────────────────────────────
    #[test]
    fn bite_fma_result_byte() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg(&mut mem, 1, 2.0);
        write_fp_reg(&mut mem, 2, 3.0);
        write_fp_reg(&mut mem, 3, 4.0);
        let col = core_col::<Rv32Fp3AdapterCols<u8>, FmaCoreCols<F>>("result__0");
        bite_check(
            vec![fmadd_s(0, 1, 2, 3), terminate()],
            mem,
            "FmaCoreAir",
            0,
            col,
            0x55,
        );
    }

    // ── fxfer ───────────────────────────────────────────────────────────
    #[test]
    fn bite_fxfer_result_byte() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg_bits(&mut mem, 1, 3.5f32.to_bits());
        let col = core_col::<Rv32FpMoveAdapterCols<u8>, FxferCoreCols<F>>("result__0");
        bite_check(
            vec![fmv_x_s(5, 1), terminate()],
            mem,
            "FxferCoreAir",
            0,
            col,
            0x55,
        );
    }

    // ── fxfer in F-extension mode (cross-AS move) ───────────────────────
    #[test]
    fn bite_fxfer_result_byte_f() {
        const F_AS: u32 = 5;
        let mut mem = SparseMemoryImage::new();
        let fp_offset = 1 * 4;
        for (i, byte) in 3.5f32.to_bits().to_le_bytes().iter().enumerate() {
            mem.insert((F_AS, fp_offset + i as u32), *byte);
        }
        let col = core_col::<Rv32FpMoveAdapterCols<u8>, FxferCoreCols<F>>("result__0");
        bite_check_config(
            vec![fmv_x_s_f(5, 1, F_AS), terminate()],
            mem,
            Rv32FConfig::new_f(),
            "FxferCoreAir",
            0,
            col,
            0x55,
        );
    }

    // ── selector / flag bites (opcode routing must be pinned) ───────────
    #[test]
    fn bite_fxfer_opcode_flag() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg_bits(&mut mem, 1, 3.5f32.to_bits());
        let col = core_col::<Rv32FpMoveAdapterCols<u8>, FxferCoreCols<F>>("fmv_x_flag");
        bite_check(
            vec![fmv_x_s(5, 1), terminate()],
            mem,
            "FxferCoreAir",
            0,
            col,
            0,
        );
    }

    #[test]
    fn bite_fsgnj_flag() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg(&mut mem, 1, 3.5);
        write_fp_reg(&mut mem, 2, -2.0);
        let col = core_col::<Rv32FpAdapterCols<u8>, FsgnjCoreCols<F>>("fsgnj_flag");
        bite_check(
            vec![fsgnj_s(0, 1, 2), terminate()],
            mem,
            "FsgnjCoreAir",
            0,
            col,
            0,
        );
    }

    #[test]
    fn bite_fcmp_flag() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg(&mut mem, 1, 1.0);
        write_fp_reg(&mut mem, 2, 2.0);
        let col = core_col::<Rv32FpAdapterCols<u8>, FcmpCoreCols<F>>("fle_flag");
        bite_check(
            vec![fle_s(0, 1, 2), terminate()],
            mem,
            "FcmpCoreAir",
            0,
            col,
            0,
        );
    }

    // ── selector bites for the arithmetic chips (result-routing witnesses) ──
    /// Corrupts a single core column of a binary-op chip's trace and asserts
    /// the corruption is caught. `bad_val` must differ from the honest value.
    fn bite_selector_binary<A, C>(
        rd: u32,
        rs1: u32,
        rs2: u32,
        a: f32,
        b: f32,
        air: &str,
        col_name: &str,
        bad_val: u32,
        make: impl Fn(u32, u32, u32) -> Instruction<F>,
    ) where
        C: StructReflectionHelper,
    {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg(&mut mem, rs1, a);
        write_fp_reg(&mut mem, rs2, b);
        let col = core_col::<A, C>(col_name);
        bite_check(
            vec![make(rd, rs1, rs2), terminate()],
            mem,
            air,
            0,
            col,
            bad_val,
        );
    }

    /// Corrupts a single core column of a unary-op chip's trace.
    /// `bad_val` must differ from the honest value.
    fn bite_selector_unary<A, C>(
        rd: u32,
        rs1: u32,
        a: u32,
        air: &str,
        col_name: &str,
        bad_val: u32,
        make: impl Fn(u32, u32) -> Instruction<F>,
    ) where
        C: StructReflectionHelper,
    {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg_bits(&mut mem, rs1, a);
        let col = core_col::<A, C>(col_name);
        bite_check(vec![make(rd, rs1), terminate()], mem, air, 0, col, bad_val);
    }

    #[test]
    fn bite_fadd_is_add_selector() {
        bite_selector_binary::<Rv32FpAdapterCols<u8>, FaddCoreCols<F>>(
            0,
            1,
            2,
            1.5,
            2.5,
            "FaddCoreAir",
            "is_add",
            0,
            fadd_s,
        );
    }

    #[test]
    fn bite_fsub_is_add_selector() {
        bite_selector_binary::<Rv32FpAdapterCols<u8>, FsubCoreCols<F>>(
            0,
            1,
            2,
            7.0,
            3.0,
            "FsubCoreAir",
            "is_add",
            0,
            fsub_s,
        );
    }

    #[test]
    fn bite_fmul_s_inf_selector() {
        // 3.0 * 4.0 is not special (honest s_inf = 0); claim an inf input.
        bite_selector_binary::<Rv32FpAdapterCols<u8>, FmulCoreCols<F>>(
            0,
            1,
            2,
            3.0,
            4.0,
            "FmulCoreAir",
            "s_inf",
            1,
            fmul_s,
        );
    }

    #[test]
    fn bite_fdiv_s_finite_selector() {
        bite_selector_binary::<Rv32FpAdapterCols<u8>, FdivCoreCols<F>>(
            0,
            1,
            2,
            7.0,
            2.0,
            "FdivCoreAir",
            "s_finite",
            0,
            fdiv_s,
        );
    }

    #[test]
    fn bite_fsqrt_s_finite_selector() {
        bite_selector_unary::<Rv32FpUnaryAdapterCols<u8>, FsqrtCoreCols<F>>(
            0,
            1,
            4.0f32.to_bits(),
            "FsqrtCoreAir",
            "s_finite",
            0,
            fsqrt_s,
        );
    }

    #[test]
    fn bite_fma_s_finite_selector() {
        let mut mem = SparseMemoryImage::new();
        write_fp_reg(&mut mem, 1, 2.0);
        write_fp_reg(&mut mem, 2, 3.0);
        write_fp_reg(&mut mem, 3, 4.0);
        let col = core_col::<Rv32Fp3AdapterCols<u8>, FmaCoreCols<F>>("s_finite");
        bite_check(
            vec![fmadd_s(0, 1, 2, 3), terminate()],
            mem,
            "FmaCoreAir",
            0,
            col,
            0,
        );
    }

    #[test]
    fn bite_fcvt_f2i_sel_wit_selector() {
        bite_selector_unary::<Rv32FpUnaryAdapterCols<u8>, FcvtF2ICoreCols<F>>(
            0,
            1,
            3.7f32.to_bits(),
            "FcvtF2ICoreAir",
            "sel_wit",
            0,
            fcvt_w_s,
        );
    }

    #[test]
    fn bite_fcvt_i2f_a_sign_selector() {
        // fcvt.s.w(42) is positive (honest a_sign = 0); claim negative.
        bite_selector_unary::<Rv32FpUnaryAdapterCols<u8>, FcvtI2FCoreCols<F>>(
            0,
            1,
            42,
            "FcvtI2FCoreAir",
            "a_sign",
            1,
            fcvt_s_w,
        );
    }

    #[test]
    fn bite_fminmax_fmin_flag_selector() {
        bite_selector_binary::<Rv32FpAdapterCols<u8>, FminmaxCoreCols<F>>(
            0,
            1,
            2,
            3.0,
            4.0,
            "FminmaxCoreAir",
            "fmin_flag",
            0,
            fmin_s,
        );
    }

    #[test]
    fn bite_fclass_nan_sel_selector() {
        // FCLASS(1.5) is not NaN (honest nan_sel = 0); claim NaN.
        bite_selector_unary::<Rv32FpUnaryAdapterCols<u8>, FclassCoreCols<F>>(
            0,
            1,
            1.5f32.to_bits(),
            "FclassCoreAir",
            "nan_sel",
            1,
            fclass_s,
        );
    }

    // ── fmem (FLW/FSW) ──────────────────────────────────────────────────
    #[test]
    fn bite_flw_flag() {
        let mut mem = SparseMemoryImage::new();
        write_int_reg_bits(&mut mem, 1, 0x1000);
        write_mem_bytes(&mut mem, 0x1000, 3.5f32.to_bits());
        let col = core_col::<Rv32FpMemAdapterCols<u8>, FmemCoreCols<F>>("flw_flag");
        bite_check(
            vec![flw(5, 1, 0), terminate()],
            mem,
            "FmemCoreAir",
            0,
            col,
            0,
        );
    }

    #[test]
    fn bite_fmem_opcode_flag() {
        // FSW row: corrupting flw_flag (is_load) must be caught.
        let mut mem = SparseMemoryImage::new();
        write_int_reg_bits(&mut mem, 1, 0x1000);
        write_fp_reg_bits(&mut mem, 2, (-2.25f32).to_bits());
        let col = core_col::<Rv32FpMemAdapterCols<u8>, FmemCoreCols<F>>("flw_flag");
        bite_check(
            vec![fsw(1, 2, 0), terminate()],
            mem,
            "FmemCoreAir",
            0,
            col,
            1,
        );
    }

    #[test]
    fn bite_fmem_imm_sign() {
        // FLW with imm=0: corrupting imm_sign (bit 15 of the immediate) must fail.
        let mut mem = SparseMemoryImage::new();
        write_int_reg_bits(&mut mem, 1, 0x1000);
        write_mem_bytes(&mut mem, 0x1000, 3.5f32.to_bits());
        let col = adapter_col::<Rv32FpMemAdapterCols<u8>>("imm_sign");
        bite_check(
            vec![flw(5, 1, 0), terminate()],
            mem,
            "FmemCoreAir",
            0,
            col,
            1,
        );
    }

    #[test]
    fn bite_fmem_mem_ptr_limb() {
        // Corrupting the low address limb must fail (address arithmetic pinned).
        let mut mem = SparseMemoryImage::new();
        write_int_reg_bits(&mut mem, 1, 0x1000);
        write_mem_bytes(&mut mem, 0x1000, 3.5f32.to_bits());
        let col = adapter_col::<Rv32FpMemAdapterCols<u8>>("mem_ptr_limbs__0");
        bite_check(
            vec![flw(5, 1, 0), terminate()],
            mem,
            "FmemCoreAir",
            0,
            col,
            0x1001,
        );
    }

    #[test]
    fn bite_fmove_read_as() {
        // FMV: corrupting the source address space must fail (pinned by program bus).
        let mut mem = SparseMemoryImage::new();
        write_fp_reg_bits(&mut mem, 1, 3.5f32.to_bits());
        let col = adapter_col::<Rv32FpMoveAdapterCols<u8>>("read_as");
        bite_check(
            vec![fmv_x_s(5, 1), terminate()],
            mem,
            "FxferCoreAir",
            0,
            col,
            5,
        );
    }
}

// ════════════════════════════════════════════════════════════════════════════
// F extension mode tests (separate FP register file, AS 5)
// ════════════════════════════════════════════════════════════════════════════
#[cfg(test)]
mod f_extension_tests {
    use openvm_rv32f_circuit::Rv32FConfig;

    use super::*;

    const F_AS: u32 = 5; // RV32_FP_REGISTER_AS

    fn write_fpreg_f(mem: &mut SparseMemoryImage, reg_idx: u32, val: f32) {
        let offset = reg_idx * 4;
        for (i, byte) in val.to_le_bytes().iter().enumerate() {
            mem.insert((F_AS, offset + i as u32), *byte);
        }
    }

    fn read_fpreg_f(state: &VmState<F>, reg_idx: u32) -> f32 {
        let offset = reg_idx * 4;
        let bytes: [u8; 4] = unsafe { state.memory.read::<u8, 4>(F_AS, offset) };
        f32::from_le_bytes(bytes)
    }

    fn fmul_f(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
        Instruction::new(
            VmOpcode::from_usize(FpOpcode::FMUL_S.global_opcode_usize()),
            F::from_usize(4 * rd as usize),
            F::from_usize(4 * rs1 as usize),
            F::from_usize(4 * rs2 as usize),
            F::from_u32(F_AS),
            F::from_u32(F_AS),
            F::ZERO,
            F::ZERO,
        )
    }

    fn fadd_f(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
        Instruction::new(
            VmOpcode::from_usize(FpOpcode::FADD_S.global_opcode_usize()),
            F::from_usize(4 * rd as usize),
            F::from_usize(4 * rs1 as usize),
            F::from_usize(4 * rs2 as usize),
            F::from_u32(F_AS),
            F::from_u32(F_AS),
            F::ZERO,
            F::ZERO,
        )
    }

    /// Binary FP op in F mode: all register operands in AS `F_AS`.
    fn fp_binary_f(opcode: FpOpcode, rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
        Instruction::new(
            VmOpcode::from_usize(opcode.global_opcode_usize()),
            F::from_usize(4 * rd as usize),
            F::from_usize(4 * rs1 as usize),
            F::from_usize(4 * rs2 as usize),
            F::from_u32(F_AS),
            F::from_u32(F_AS),
            F::ZERO,
            F::ZERO,
        )
    }

    fn fsub_f(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
        fp_binary_f(FpOpcode::FSUB_S, rd, rs1, rs2)
    }
    fn fdiv_f(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
        fp_binary_f(FpOpcode::FDIV_S, rd, rs1, rs2)
    }
    fn fsgnj_f(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
        fp_binary_f(FpOpcode::FSGNJ_S, rd, rs1, rs2)
    }
    fn fmin_f(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
        fp_binary_f(FpOpcode::FMIN_S, rd, rs1, rs2)
    }
    fn fmax_f(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
        fp_binary_f(FpOpcode::FMAX_S, rd, rs1, rs2)
    }

    /// Unary FP op in F mode: read/write AS `F_AS`.
    fn fp_unary_f(opcode: FpOpcode, rd: u32, rs1: u32) -> Instruction<F> {
        Instruction::new(
            VmOpcode::from_usize(opcode.global_opcode_usize()),
            F::from_usize(4 * rd as usize),
            F::from_usize(4 * rs1 as usize),
            F::ZERO,
            F::from_u32(F_AS),
            F::from_u32(F_AS),
            F::ZERO,
            F::ZERO,
        )
    }
    fn fsqrt_f(rd: u32, rs1: u32) -> Instruction<F> {
        fp_unary_f(FpOpcode::FSQRT_S, rd, rs1)
    }

    /// Ternary FP op in F mode (fmadd family): rd/rs1/rs2/rs3 in AS `F_AS`.
    fn fp_ternary_f(opcode: FpOpcode, rd: u32, rs1: u32, rs2: u32, rs3: u32) -> Instruction<F> {
        Instruction::new(
            VmOpcode::from_usize(opcode.global_opcode_usize()),
            F::from_usize(4 * rd as usize),
            F::from_usize(4 * rs1 as usize),
            F::from_usize(4 * rs2 as usize),
            F::from_usize(4 * rs3 as usize),
            F::from_u32(F_AS),
            F::ZERO,
            F::ZERO,
        )
    }
    fn fmadd_f(rd: u32, rs1: u32, rs2: u32, rs3: u32) -> Instruction<F> {
        fp_ternary_f(FpOpcode::FMADD_S, rd, rs1, rs2, rs3)
    }

    /// FP compare in F mode: rs1/rs2 in AS `F_AS`, rd is an integer register (AS 1).
    fn fp_cmp_f(opcode: FpOpcode, rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
        Instruction::new(
            VmOpcode::from_usize(opcode.global_opcode_usize()),
            F::from_usize(4 * rd as usize),
            F::from_usize(4 * rs1 as usize),
            F::from_usize(4 * rs2 as usize),
            F::from_u32(RV32_REGISTER_AS), // d: integer register AS
            F::from_u32(F_AS),             // e: FP register AS
            F::ZERO,
            F::ZERO,
        )
    }
    fn fle_f(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
        fp_cmp_f(FpOpcode::FLE_S, rd, rs1, rs2)
    }
    fn flt_f(rd: u32, rs1: u32, rs2: u32) -> Instruction<F> {
        fp_cmp_f(FpOpcode::FLT_S, rd, rs1, rs2)
    }

    fn run_f_program(
        instructions: Vec<Instruction<F>>,
        init_memory: SparseMemoryImage,
    ) -> VmState<F> {
        let program = Program::new_without_debug_infos(&instructions, 0);
        let exe = VmExe::new(program).with_init_memory(init_memory);
        let executor = VmExecutor::new(Rv32FConfig::new_f()).expect("failed to create executor");
        let instance = executor.instance(&exe).expect("failed to create instance");
        instance.execute(vec![], None).expect("execution failed")
    }

    fn write_int_reg(mem: &mut SparseMemoryImage, reg_idx: u32, bits: u32) {
        let offset = reg_idx * 4;
        for (i, byte) in bits.to_le_bytes().iter().enumerate() {
            mem.insert((RV32_REGISTER_AS, offset + i as u32), *byte);
        }
    }

    fn read_int_reg_bits(state: &VmState<F>, reg_idx: u32) -> u32 {
        let offset = reg_idx * 4;
        let bytes: [u8; 4] = unsafe { state.memory.read::<u8, 4>(RV32_REGISTER_AS, offset) };
        u32::from_le_bytes(bytes)
    }

    fn write_fpreg_bits_f(mem: &mut SparseMemoryImage, reg_idx: u32, bits: u32) {
        write_fpreg_f(mem, reg_idx, f32::from_bits(bits));
    }

    fn read_fpreg_bits_f(state: &VmState<F>, reg_idx: u32) -> u32 {
        read_fpreg_f(state, reg_idx).to_bits()
    }

    #[test]
    fn test_f_ext_fmv() {
        let mut mem = SparseMemoryImage::new();
        write_fpreg_bits_f(&mut mem, 1, 3.5f32.to_bits());
        write_fpreg_bits_f(&mut mem, 2, (-2.25f32).to_bits());
        write_int_reg(&mut mem, 3, 12345);
        write_int_reg(&mut mem, 4, 0x7F800000);

        let state = run_f_program(
            vec![
                fmv_x_s_f(0, 1, F_AS), // int r0 = bits of f1 (3.5)
                fmv_x_s_f(5, 2, F_AS), // int r5 = bits of f2 (-2.25)
                fmv_s_x_f(6, 3, F_AS), // f6 = bits of int r3 (12345)
                fmv_s_x_f(7, 4, F_AS), // f7 = bits of int r4 (inf)
                fmv_x_s_f(8, 7, F_AS), // int r8 = bits of f7 (inf)
                terminate(),
            ],
            mem,
        );

        assert_eq!(read_int_reg_bits(&state, 0), 3.5f32.to_bits());
        assert_eq!(read_int_reg_bits(&state, 5), (-2.25f32).to_bits());
        assert_eq!(read_fpreg_bits_f(&state, 6), 12345);
        assert_eq!(read_fpreg_bits_f(&state, 7), 0x7F800000);
        assert_eq!(read_int_reg_bits(&state, 8), 0x7F800000);
        // Sources preserved
        assert_eq!(read_fpreg_bits_f(&state, 1), 3.5f32.to_bits());
        assert_eq!(read_fpreg_bits_f(&state, 2), (-2.25f32).to_bits());
        assert_eq!(read_int_reg_bits(&state, 3), 12345);
    }

    #[cfg(feature = "proving")]
    #[test]
    fn test_prove_fmv_f() {
        use openvm_circuit::utils::air_test;
        use openvm_rv32f_circuit::Rv32FCpuBuilder;

        let mut mem = SparseMemoryImage::new();
        write_fpreg_bits_f(&mut mem, 1, 3.5f32.to_bits());
        write_fpreg_bits_f(&mut mem, 2, (-2.25f32).to_bits());
        write_int_reg(&mut mem, 3, 12345);

        let program = Program::new_without_debug_infos(
            &vec![
                fmv_x_s_f(5, 1, F_AS), // int r5 = bits of f1
                fmv_x_s_f(6, 2, F_AS), // int r6 = bits of f2
                fmv_s_x_f(7, 5, F_AS), // f7 = bits of int r5
                terminate(),
            ],
            0,
        );
        let exe = VmExe::new(program).with_init_memory(mem);
        air_test(Rv32FCpuBuilder, Rv32FConfig::new_f(), exe);
    }

    #[test]
    fn test_f_ext_fmul() {
        let mut mem = SparseMemoryImage::new();
        write_fpreg_f(&mut mem, 1, 3.0);
        write_fpreg_f(&mut mem, 2, 4.0);

        let state = run_f_program(vec![fmul_f(0, 1, 2), terminate()], mem);

        let result = read_fpreg_f(&state, 0);
        assert_eq!(result, 12.0, "FMUL.S in F extension mode: 3.0 * 4.0");
    }

    #[test]
    fn test_f_ext_fadd() {
        let mut mem = SparseMemoryImage::new();
        write_fpreg_f(&mut mem, 1, 1.5);
        write_fpreg_f(&mut mem, 2, 2.5);

        let state = run_f_program(vec![fadd_f(0, 1, 2), terminate()], mem);

        let result = read_fpreg_f(&state, 0);
        assert_eq!(result, 4.0, "FADD.S in F extension mode: 1.5 + 2.5");
    }

    #[test]
    fn test_f_ext_chained() {
        let mut mem = SparseMemoryImage::new();
        write_fpreg_f(&mut mem, 1, 3.0);
        write_fpreg_f(&mut mem, 2, 4.0);
        write_fpreg_f(&mut mem, 3, 5.0);

        let state = run_f_program(
            vec![
                fmul_f(0, 1, 2), // f0 = 12.0
                fadd_f(4, 0, 3), // f4 = 17.0
                terminate(),
            ],
            mem,
        );

        assert_eq!(read_fpreg_f(&state, 0), 12.0);
        assert_eq!(read_fpreg_f(&state, 4), 17.0);
    }

    /// fclass.s in F mode: read FP reg (AS 5), write integer mask (AS 1).
    fn fclass_f(rd: u32, rs1: u32) -> Instruction<F> {
        Instruction::new(
            VmOpcode::from_usize(FpOpcode::FCLASS_S.global_opcode_usize()),
            F::from_usize(4 * rd as usize),
            F::from_usize(4 * rs1 as usize),
            F::ZERO,
            F::from_u32(RV32_REGISTER_AS), // d: integer register AS
            F::from_u32(F_AS),             // e: FP register AS
            F::ZERO,
            F::ZERO,
        )
    }

    /// fcvt.w.s in F mode: read FP reg (AS 5), write integer result (AS 1).
    fn fcvt_w_s_f(rd: u32, rs1: u32) -> Instruction<F> {
        Instruction::new(
            VmOpcode::from_usize(FpOpcode::FCVT_W_S.global_opcode_usize()),
            F::from_usize(4 * rd as usize),
            F::from_usize(4 * rs1 as usize),
            F::ZERO,
            F::from_u32(RV32_REGISTER_AS), // d: integer register AS
            F::from_u32(F_AS),             // e: FP register AS
            F::ZERO,
            F::ZERO,
        )
    }

    /// fcvt.s.w in F mode: read integer reg (AS 1), write FP result (AS 5).
    fn fcvt_s_w_f(rd: u32, rs1: u32) -> Instruction<F> {
        Instruction::new(
            VmOpcode::from_usize(FpOpcode::FCVT_S_W.global_opcode_usize()),
            F::from_usize(4 * rd as usize),
            F::from_usize(4 * rs1 as usize),
            F::ZERO,
            F::from_u32(F_AS),             // d: FP register AS
            F::from_u32(RV32_REGISTER_AS), // e: integer register AS
            F::ZERO,
            F::ZERO,
        )
    }

    #[test]
    fn test_f_ext_cross_as_unary() {
        let mut mem = SparseMemoryImage::new();
        write_fpreg_f(&mut mem, 1, 1.5);
        write_fpreg_f(&mut mem, 2, f32::INFINITY);
        write_int_reg(&mut mem, 3, (-42i32) as u32);

        let state = run_f_program(
            vec![
                fclass_f(0, 1),   // int r0 = FCLASS(1.5) = normal-positive (0x40)
                fclass_f(5, 2),   // int r5 = FCLASS(+inf) = positive infinity (0x10)
                fcvt_w_s_f(6, 1), // int r6 = trunc(1.5) = 1
                fcvt_s_w_f(7, 3), // f7 = float(-42) = -42.0
                terminate(),
            ],
            mem,
        );

        assert_eq!(read_int_reg_bits(&state, 0), 1 << 6); // positive normal
        assert_eq!(read_int_reg_bits(&state, 5), 1 << 7); // positive infinity
        assert_eq!(read_int_reg_bits(&state, 6), 1);
        assert_eq!(read_fpreg_f(&state, 7), -42.0);
    }

    #[test]
    fn test_f_ext_flw_fsw() {
        let mut mem = SparseMemoryImage::new();
        write_int_reg(&mut mem, 1, 0x1000);
        write_mem_bytes(&mut mem, 0x1000, 3.5f32.to_bits());
        write_fpreg_f(&mut mem, 2, -2.25);

        let state = run_f_program(
            vec![
                flw_f(0, 1, 0, F_AS), // f0 = load(0x1000) = 3.5
                fsw_f(1, 2, 0, F_AS), // store f2 (-2.25) to memory[0x1000]
                flw_f(3, 1, 0, F_AS), // f3 = load(0x1000) = -2.25
                terminate(),
            ],
            mem,
        );

        assert_eq!(read_fpreg_f(&state, 0), 3.5);
        assert_eq!(read_fpreg_f(&state, 3), -2.25);
        assert_eq!(read_mem_bytes(&state, 0x1000), (-2.25f32).to_bits());
    }

    #[test]
    fn test_f_ext_remaining_chips() {
        let mut mem = SparseMemoryImage::new();
        write_fpreg_f(&mut mem, 1, 7.0);
        write_fpreg_f(&mut mem, 2, 3.0);
        write_fpreg_f(&mut mem, 3, 5.0);
        write_fpreg_f(&mut mem, 4, f32::INFINITY);
        write_fpreg_f(&mut mem, 5, f32::NAN);

        let state = run_f_program(
            vec![
                fsub_f(0, 1, 2),     // f0 = 4.0
                fdiv_f(6, 1, 2),     // f6 = 7/3
                fsqrt_f(7, 3),       // f7 = sqrt(5)
                fmadd_f(8, 1, 2, 3), // f8 = 7*3+5 = 26
                fsgnj_f(9, 1, 2),    // f9 = sign(3)*|7| = 7
                fmin_f(10, 1, 2),    // f10 = 3.0
                fmax_f(11, 2, 4),    // f11 = inf
                fle_f(12, 1, 2),     // int r12 = 7 <= 3 = 0
                flt_f(13, 2, 1),     // int r13 = 3 < 7 = 1
                terminate(),
            ],
            mem,
        );

        assert_eq!(read_fpreg_f(&state, 0), 4.0);
        assert_eq!(read_fpreg_f(&state, 6), 7.0 / 3.0);
        assert_eq!(read_fpreg_f(&state, 7), 5.0f32.sqrt());
        assert_eq!(read_fpreg_f(&state, 8), 26.0);
        assert_eq!(read_fpreg_f(&state, 9), 7.0);
        assert_eq!(read_fpreg_f(&state, 10), 3.0);
        assert_eq!(read_fpreg_f(&state, 11), f32::INFINITY);
        assert_eq!(read_int_reg_bits(&state, 12), 0);
        assert_eq!(read_int_reg_bits(&state, 13), 1);
    }

    #[cfg(feature = "proving")]
    #[test]
    fn test_prove_remaining_chips_f() {
        use openvm_circuit::utils::air_test;
        use openvm_rv32f_circuit::Rv32FCpuBuilder;

        let mut mem = SparseMemoryImage::new();
        write_fpreg_f(&mut mem, 1, 7.0);
        write_fpreg_f(&mut mem, 2, 3.0);
        write_fpreg_f(&mut mem, 3, 5.0);

        let program = Program::new_without_debug_infos(
            &vec![
                fsub_f(0, 1, 2),     // f0 = 4.0
                fdiv_f(6, 1, 2),     // f6 = 7/3
                fsqrt_f(7, 3),       // f7 = sqrt(5)
                fmadd_f(8, 1, 2, 3), // f8 = 26
                fsgnj_f(9, 1, 2),    // f9 = 7
                fmin_f(10, 1, 2),    // f10 = 3
                fmax_f(11, 2, 4),    // f11 = max(3, 0) = 3
                fle_f(12, 1, 2),     // int r12 = 0
                flt_f(13, 2, 1),     // int r13 = 1
                terminate(),
            ],
            0,
        );
        let exe = VmExe::new(program).with_init_memory(mem);
        air_test(Rv32FCpuBuilder, Rv32FConfig::new_f(), exe);
    }

    #[cfg(feature = "proving")]
    #[test]
    fn test_prove_cross_as_unary_f() {
        use openvm_circuit::utils::air_test;
        use openvm_rv32f_circuit::Rv32FCpuBuilder;

        let mut mem = SparseMemoryImage::new();
        write_fpreg_f(&mut mem, 1, 1.5);
        write_int_reg(&mut mem, 3, (-42i32) as u32);

        let program = Program::new_without_debug_infos(
            &vec![
                fclass_f(5, 1),   // int r5 = FCLASS(1.5)
                fcvt_w_s_f(6, 1), // int r6 = 1
                fcvt_s_w_f(7, 3), // f7 = -42.0
                terminate(),
            ],
            0,
        );
        let exe = VmExe::new(program).with_init_memory(mem);
        air_test(Rv32FCpuBuilder, Rv32FConfig::new_f(), exe);
    }

    #[cfg(feature = "proving")]
    #[test]
    fn test_prove_flw_fsw_f() {
        use openvm_circuit::utils::air_test;
        use openvm_rv32f_circuit::Rv32FCpuBuilder;

        let mut mem = SparseMemoryImage::new();
        write_int_reg(&mut mem, 1, 0x1000);
        write_mem_bytes(&mut mem, 0x1000, 3.5f32.to_bits());
        write_fpreg_f(&mut mem, 2, -2.25);

        let program = Program::new_without_debug_infos(
            &vec![
                flw_f(5, 1, 0, F_AS), // f5 = load(0x1000) = 3.5
                fsw_f(1, 2, 0, F_AS), // store f2 (-2.25) to memory[0x1000]
                flw_f(6, 1, 0, F_AS), // f6 = load(0x1000) = -2.25
                terminate(),
            ],
            0,
        );
        let exe = VmExe::new(program).with_init_memory(mem);
        air_test(Rv32FCpuBuilder, Rv32FConfig::new_f(), exe);
    }
}
