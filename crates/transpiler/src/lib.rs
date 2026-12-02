use openvm_instructions::{
    instruction::Instruction,
    riscv::{RV32_REGISTER_AS, RV32_REGISTER_NUM_LIMBS},
    LocalOpcode,
};
use openvm_rv32f_guest::{
    RoundingMode, FADD_S_FUNCT7, FCLASS_FUNCT3, FCLASS_S_FUNCT7, FCMP_S_FUNCT7, FCVT_RS2_W,
    FCVT_RS2_WU, FCVT_S_W_FUNCT7, FCVT_W_S_FUNCT7, FDIV_S_FUNCT7, FEQ_FUNCT3, FLE_FUNCT3,
    FLT_FUNCT3, FLW_FSW_FUNCT3, FMADD_S_OPCODE, FMAX_FUNCT3, FMIN_FUNCT3, FMIN_S_FUNCT7,
    FMSUB_S_OPCODE, FMUL_S_FUNCT7, FMV_S_X_FUNCT7, FMV_X_S_FUNCT3, FNMADD_S_OPCODE,
    FNMSUB_S_OPCODE, FSGNJN_FUNCT3, FSGNJX_FUNCT3, FSGNJ_FUNCT3, FSGNJ_S_FUNCT7, FSQRT_S_FUNCT7,
    FSUB_S_FUNCT7, RM_DYN, RM_RNE, RV32_FP_OPCODE, RV32_FP_REGISTER_AS, RV32_LOAD_FP_OPCODE,
    RV32_STORE_FP_OPCODE,
};
use openvm_stark_backend::p3_field::PrimeField32;
use openvm_transpiler::{TranspilerExtension, TranspilerOutput};
use rrs_lib::instruction_formats::{IType, RType, SType};

mod instructions;
pub use instructions::*;

#[cfg(test)]
mod tests;

/// Log and build the UNIMP (`TERMINATE` with exit code 2) that replaces an F
/// instruction whose rounding mode the AIR does not implement.
///
/// A silent exit-2 deep inside a guest is nearly undebuggable, so (like the
/// rv32im transpiler does for CSR/system instructions) say what was dropped.
fn unimp_rounding_mode<F: PrimeField32>(instruction_u32: u32, rm: u8) -> TranspilerOutput<F> {
    eprintln!(
        "openvm-rv32f: transpiling F instruction {instruction_u32:08x} (opcode = {:07b}, rm = {rm:03b}) to unimp: rounding mode not supported by the AIR",
        instruction_u32 & 0x7f
    );
    TranspilerOutput::one_to_one(openvm_transpiler::util::unimp())
}

/// Writes to the hardwired integer register `x0` (AS 1, offset 0) are
/// discarded, exactly as the rv32im transpiler does: the instruction becomes a
/// phantom nop. In Zfinx mode (`fp_register_as == 1`) this covers every FP
/// instruction with `rd = x0`; in F-extension mode it covers only the
/// integer-destination instructions (`feq/flt/fle`, `fclass`, `fcvt.w[u].s`,
/// `fmv.x.s`), since `f0` is an ordinary register. (`flw x0` in Zfinx therefore
/// performs no memory access; the only observable difference is a skipped
/// misaligned-address fault, which the VM reports as an error anyway.)
fn discard_x0_write<F: PrimeField32>(write_as: u32, rd: u32) -> Option<TranspilerOutput<F>> {
    if write_as == RV32_REGISTER_AS && rd == 0 {
        Some(TranspilerOutput::one_to_one(openvm_transpiler::util::nop()))
    } else {
        None
    }
}

/// Transpiler extension for RISC-V F / Zfinx single-precision floating-point instructions.
///
/// Recognizes OPC-FP (0x53) instructions and converts them to OpenVM opcodes.
/// Register operands (rd, rs1, rs2) are mapped to the configured address space:
/// - AS 1 (integer registers) for Zfinx mode — default
/// - AS 5 (FP registers) for F extension mode
///
/// Rounding-mode policy (must match what the AIR implements; others → UNIMP):
/// - fcvt.w[u].s and fcvt.s.w[u]: all five static modes (RNE / RTZ / RDN / RUP / RMM).
/// - Arithmetic / FMA / fsqrt: RNE or DYN only.
/// - DYN is treated as RNE everywhere: there is no FCSR, and the psABI fixes
///   `frm = RNE` at every call boundary, so a conformant guest observes RNE.
/// - Sign-inject / minmax / compare / fclass / fmv / flw / fsw: no rm field (funct3 is op).
pub struct Rv32FTranspilerExtension {
    /// Address space for FP register operands.
    /// 1 = Zfinx (integer registers), 5 = F extension (FP registers).
    pub fp_register_as: u32,
}

impl Default for Rv32FTranspilerExtension {
    fn default() -> Self {
        Self {
            fp_register_as: openvm_instructions::riscv::RV32_REGISTER_AS, // Zfinx
        }
    }
}

impl Rv32FTranspilerExtension {
    /// Create a transpiler for Zfinx mode (floats in integer registers).
    pub fn new_zfinx() -> Self {
        Self {
            fp_register_as: openvm_instructions::riscv::RV32_REGISTER_AS,
        }
    }

    /// Create a transpiler for F extension mode (separate FP registers).
    pub fn new_f() -> Self {
        Self {
            fp_register_as: RV32_FP_REGISTER_AS,
        }
    }
}

impl<F: PrimeField32> TranspilerExtension<F> for Rv32FTranspilerExtension {
    fn process_custom(&self, instruction_stream: &[u32]) -> Option<TranspilerOutput<F>> {
        if instruction_stream.is_empty() {
            return None;
        }
        let instruction_u32 = instruction_stream[0];

        let opcode = (instruction_u32 & 0x7f) as u8;

        // Fused multiply-add family (R4 format): rs3 in bits [31:27],
        // fmt in bits [26:25] (0b00 = single precision), funct3 = rm.
        let fused_opcode = match opcode {
            FMADD_S_OPCODE => Some(FpOpcode::FMADD_S),
            FMSUB_S_OPCODE => Some(FpOpcode::FMSUB_S),
            FNMSUB_S_OPCODE => Some(FpOpcode::FNMSUB_S),
            FNMADD_S_OPCODE => Some(FpOpcode::FNMADD_S),
            _ => None,
        };
        if let Some(opcode_out) = fused_opcode {
            let funct3 = ((instruction_u32 >> 12) & 0b111) as u8;
            let fmt = ((instruction_u32 >> 25) & 0b11) as u8;
            if fmt != 0b00 {
                return None; // not single-precision (e.g. fmadd.d)
            }
            if funct3 != RM_RNE && funct3 != RM_DYN {
                return Some(unimp_rounding_mode(instruction_u32, funct3));
            }
            let rd = ((instruction_u32 >> 7) & 0b11111) as usize;
            let rs1 = ((instruction_u32 >> 15) & 0b11111) as usize;
            let rs2 = ((instruction_u32 >> 20) & 0b11111) as usize;
            let rs3 = ((instruction_u32 >> 27) & 0b11111) as usize;
            if let Some(nop) = discard_x0_write::<F>(self.fp_register_as, rd as u32) {
                return Some(nop);
            }
            return Some(TranspilerOutput::one_to_one(Instruction::new(
                openvm_instructions::VmOpcode::from_usize(opcode_out.global_opcode_usize()),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * rd),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * rs1),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * rs2),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * rs3),
                F::from_u32(self.fp_register_as),
                F::ZERO,
                F::ZERO,
            )));
        }

        if opcode != RV32_FP_OPCODE {
            // flw: load float from memory to FP register
            if opcode == RV32_LOAD_FP_OPCODE {
                let dec_insn = IType::new(instruction_u32);
                let funct3 = ((instruction_u32 >> 12) & 0b111) as u8;
                if funct3 != FLW_FSW_FUNCT3 {
                    return None; // fld (double) not supported
                }
                if let Some(nop) = discard_x0_write::<F>(self.fp_register_as, dec_insn.rd as u32) {
                    return Some(nop);
                }
                return Some(TranspilerOutput::one_to_one(Instruction::new(
                    openvm_instructions::VmOpcode::from_usize(FpOpcode::FLW.global_opcode_usize()),
                    F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rd),
                    F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs1),
                    F::from_u32((dec_insn.imm as u32) & 0xFFFF),
                    F::from_u32(self.fp_register_as), // d: FP register AS
                    F::from_u32(2),                   // e: memory AS
                    F::ZERO,
                    F::ZERO,
                )));
            }
            // fsw: store float from FP register to memory
            if opcode == RV32_STORE_FP_OPCODE {
                let dec_insn = SType::new(instruction_u32);
                let funct3 = ((instruction_u32 >> 12) & 0b111) as u8;
                if funct3 != FLW_FSW_FUNCT3 {
                    return None;
                }
                return Some(TranspilerOutput::one_to_one(Instruction::new(
                    openvm_instructions::VmOpcode::from_usize(FpOpcode::FSW.global_opcode_usize()),
                    F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs1), // base addr reg
                    F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs2), // FP source reg
                    F::from_u32((dec_insn.imm as u32) & 0xFFFF),
                    F::from_u32(2),                   // d: memory AS (base addr)
                    F::from_u32(self.fp_register_as), // e: FP register AS (source)
                    F::ONE,                           // f: indicates store (a=base, b=src)
                    F::ZERO,
                )));
            }
            return None;
        }

        let dec_insn = RType::new(instruction_u32);
        let funct7 = dec_insn.funct7 as u8;
        let rm = ((instruction_u32 >> 12) & 0b111) as u8;

        // fmv.x.s: move FP bits to integer register (funct7=FCLASS_S_FUNCT7, funct3=000, rs2=0)
        if funct7 == FCLASS_S_FUNCT7 && rm == FMV_X_S_FUNCT3 && dec_insn.rs2 == 0 {
            if let Some(nop) = discard_x0_write::<F>(RV32_REGISTER_AS, dec_insn.rd as u32) {
                return Some(nop);
            }
            return Some(TranspilerOutput::one_to_one(Instruction::new(
                openvm_instructions::VmOpcode::from_usize(FpOpcode::FMV_X_S.global_opcode_usize()),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rd),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs1),
                F::ZERO,
                F::from_u32(RV32_REGISTER_AS), // d: integer register AS
                F::from_u32(self.fp_register_as), // e: FP register AS
                F::ZERO,
                F::ZERO,
            )));
        }

        // fmv.s.x: move integer bits to FP register (funct7=FMV_S_X_FUNCT7, funct3=000, rs2=0)
        if funct7 == FMV_S_X_FUNCT7 && rm == 0 && dec_insn.rs2 == 0 {
            if let Some(nop) = discard_x0_write::<F>(self.fp_register_as, dec_insn.rd as u32) {
                return Some(nop);
            }
            return Some(TranspilerOutput::one_to_one(Instruction::new(
                openvm_instructions::VmOpcode::from_usize(FpOpcode::FMV_S_X.global_opcode_usize()),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rd),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs1),
                F::ZERO,
                F::from_u32(self.fp_register_as), // d: FP register AS
                F::from_u32(RV32_REGISTER_AS),    // e: integer register AS
                F::ZERO,
                F::ZERO,
            )));
        }

        // Sign injection family: dispatch on funct3 (not rm), no rounding mode check
        if funct7 == FSGNJ_S_FUNCT7 {
            let opcode_out = match rm {
                FSGNJ_FUNCT3 => FpOpcode::FSGNJ_S,
                FSGNJN_FUNCT3 => FpOpcode::FSGNJN_S,
                FSGNJX_FUNCT3 => FpOpcode::FSGNJX_S,
                _ => return None,
            };
            if let Some(nop) = discard_x0_write::<F>(self.fp_register_as, dec_insn.rd as u32) {
                return Some(nop);
            }
            return Some(TranspilerOutput::one_to_one(Instruction::new(
                openvm_instructions::VmOpcode::from_usize(opcode_out.global_opcode_usize()),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rd),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs1),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs2),
                F::from_u32(self.fp_register_as),
                F::from_u32(self.fp_register_as),
                F::ZERO,
                F::ZERO,
            )));
        }

        // Min/max family: dispatch on funct3 (not rm), no rounding mode check
        if funct7 == FMIN_S_FUNCT7 {
            let opcode_out = match rm {
                FMIN_FUNCT3 => FpOpcode::FMIN_S,
                FMAX_FUNCT3 => FpOpcode::FMAX_S,
                _ => return None,
            };
            if let Some(nop) = discard_x0_write::<F>(self.fp_register_as, dec_insn.rd as u32) {
                return Some(nop);
            }
            return Some(TranspilerOutput::one_to_one(Instruction::new(
                openvm_instructions::VmOpcode::from_usize(opcode_out.global_opcode_usize()),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rd),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs1),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs2),
                F::from_u32(self.fp_register_as),
                F::from_u32(self.fp_register_as),
                F::ZERO,
                F::ZERO,
            )));
        }

        // Compare family: dispatch on funct3 (not rm), no rounding mode check.
        // rd is always an integer register (AS 1); rs1/rs2 are FP registers.
        if funct7 == FCMP_S_FUNCT7 {
            let opcode_out = match rm {
                FLE_FUNCT3 => FpOpcode::FLE_S,
                FLT_FUNCT3 => FpOpcode::FLT_S,
                FEQ_FUNCT3 => FpOpcode::FEQ_S,
                _ => return None,
            };
            if let Some(nop) = discard_x0_write::<F>(RV32_REGISTER_AS, dec_insn.rd as u32) {
                return Some(nop);
            }
            return Some(TranspilerOutput::one_to_one(Instruction::new(
                openvm_instructions::VmOpcode::from_usize(opcode_out.global_opcode_usize()),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rd),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs1),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs2),
                F::from_u32(RV32_REGISTER_AS),
                F::from_u32(self.fp_register_as),
                F::ZERO,
                F::ZERO,
            )));
        }

        // fclass.s: single FP source, rd is an integer register. funct3=001, rs2=0.
        if funct7 == FCLASS_S_FUNCT7 {
            if rm != FCLASS_FUNCT3 || dec_insn.rs2 != 0 {
                return None;
            }
            if let Some(nop) = discard_x0_write::<F>(RV32_REGISTER_AS, dec_insn.rd as u32) {
                return Some(nop);
            }
            return Some(TranspilerOutput::one_to_one(Instruction::new(
                openvm_instructions::VmOpcode::from_usize(FpOpcode::FCLASS_S.global_opcode_usize()),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rd),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs1),
                F::ZERO,
                F::from_u32(RV32_REGISTER_AS),
                F::from_u32(self.fp_register_as),
                F::ZERO,
                F::ZERO,
            )));
        }

        // fsqrt.s: single FP source, rd is an FP register. rs2 must be 0.
        // Only RNE and DYN rounding modes are supported.
        if funct7 == FSQRT_S_FUNCT7 {
            if dec_insn.rs2 != 0 {
                return None;
            }
            if rm != RM_RNE && rm != RM_DYN {
                return Some(unimp_rounding_mode(instruction_u32, rm));
            }
            if let Some(nop) = discard_x0_write::<F>(self.fp_register_as, dec_insn.rd as u32) {
                return Some(nop);
            }
            return Some(TranspilerOutput::one_to_one(Instruction::new(
                openvm_instructions::VmOpcode::from_usize(FpOpcode::FSQRT_S.global_opcode_usize()),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rd),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs1),
                F::ZERO,
                F::from_u32(self.fp_register_as),
                F::from_u32(self.fp_register_as),
                F::ZERO,
                F::ZERO,
            )));
        }

        // Conversion family: fcvt.w.s / fcvt.wu.s (float -> int) and
        // fcvt.s.w / fcvt.s.wu (int -> float). The rs2 field selects
        // the integer type.
        // RM policy matches the AIR (reject anything the circuit does not implement):
        // - fcvt.w[u].s: all five static modes; one opcode per (mode, w/wu)
        // - fcvt.s.w[u]: all five static modes; one opcode per (mode, w/wu)
        // - DYN -> RNE (no FCSR; psABI fixes frm = RNE); reserved encodings -> UNIMP
        if funct7 == FCVT_W_S_FUNCT7 || funct7 == FCVT_S_W_FUNCT7 {
            // rs2 selects the integer type; anything else (fcvt.l.s / fcvt.lu.s,
            // RV64-only) is not ours and falls through, whatever its rm.
            let is_wu = match dec_insn.rs2 as u8 {
                FCVT_RS2_W => false,
                FCVT_RS2_WU => true,
                _ => return None,
            };
            let Some(mode) = RoundingMode::from_rm(rm) else {
                return Some(unimp_rounding_mode(instruction_u32, rm));
            };
            let (opcode_out, read_as, write_as) = if funct7 == FCVT_W_S_FUNCT7 {
                (
                    FpOpcode::fcvt_f2i(mode, is_wu),
                    self.fp_register_as,
                    RV32_REGISTER_AS,
                )
            } else {
                (
                    FpOpcode::fcvt_i2f(mode, is_wu),
                    RV32_REGISTER_AS,
                    self.fp_register_as,
                )
            };
            if let Some(nop) = discard_x0_write::<F>(write_as, dec_insn.rd as u32) {
                return Some(nop);
            }
            return Some(TranspilerOutput::one_to_one(Instruction::new(
                openvm_instructions::VmOpcode::from_usize(opcode_out.global_opcode_usize()),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rd),
                F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs1),
                F::ZERO,
                F::from_u32(write_as),
                F::from_u32(read_as),
                F::ZERO,
                F::ZERO,
            )));
        }

        // Arithmetic instructions. Match funct7 first so that OPC-FP
        // instructions this extension does not know (fadd.d, Zfh, custom
        // extensions) fall through to later transpiler extensions instead of
        // being hijacked as UNIMP by a non-RNE funct3. Then the rounding-mode
        // policy: only RNE and DYN (treated as RNE) are supported.
        let opcode_out = match funct7 {
            FADD_S_FUNCT7 => FpOpcode::FADD_S,
            FSUB_S_FUNCT7 => FpOpcode::FSUB_S,
            FMUL_S_FUNCT7 => FpOpcode::FMUL_S,
            FDIV_S_FUNCT7 => FpOpcode::FDIV_S,
            _ => return None, // Not an F instruction we handle (e.g. fadd.d, fcvt.h.s)
        };
        if rm != RM_RNE && rm != RM_DYN {
            return Some(unimp_rounding_mode(instruction_u32, rm));
        }
        if let Some(nop) = discard_x0_write::<F>(self.fp_register_as, dec_insn.rd as u32) {
            return Some(nop);
        }

        let inst = Instruction::new(
            openvm_instructions::VmOpcode::from_usize(opcode_out.global_opcode_usize()),
            F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rd),
            F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs1),
            F::from_usize(RV32_REGISTER_NUM_LIMBS * dec_insn.rs2),
            F::from_u32(self.fp_register_as), // d: rd address space
            F::from_u32(self.fp_register_as), // e: rs2 address space
            F::ZERO,
            F::ZERO,
        );

        Some(TranspilerOutput::one_to_one(inst))
    }
}
