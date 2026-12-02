//! Coverage-guided fuzzing of the FP transpiler extension.
//!
//! Feeds arbitrary u32 words through `Rv32FTranspilerExtension::process_custom`
//! and cross-checks the decode against an independent re-derivation of the
//! encoding table (panics and decode mismatches are bugs).

#![no_main]

use libfuzzer_sys::fuzz_target;
use openvm_instructions::LocalOpcode;
use openvm_rv32f_guest::*;
use openvm_rv32f_transpiler::{FpOpcode, Rv32FTranspilerExtension};
use openvm_stark_sdk::{openvm_stark_backend::p3_field::PrimeField32, p3_baby_bear::BabyBear};
use openvm_transpiler::TranspilerExtension;

type F = BabyBear;

const RV32_FP_OPCODE: u8 = 0b1010011;

fn rm_ok(rm: u8) -> bool {
    rm == RM_RNE || rm == RM_DYN
}

/// Independent re-derivation of the transpiler's decode table.
/// Returns Some(Some(op)) if a valid FP instruction is expected,
/// Some(None) if UNIMP is expected (valid family, bad rounding mode),
/// None if the word should not be handled by this extension.
fn expected_decode(insn: u32) -> Option<Option<FpOpcode>> {
    let opcode = (insn & 0x7f) as u8;
    let rm = ((insn >> 12) & 0b111) as u8;

    // Fused multiply-add family (R4 format)
    let fused = match opcode {
        FMADD_S_OPCODE => Some(FpOpcode::FMADD_S),
        FMSUB_S_OPCODE => Some(FpOpcode::FMSUB_S),
        FNMSUB_S_OPCODE => Some(FpOpcode::FNMSUB_S),
        FNMADD_S_OPCODE => Some(FpOpcode::FNMADD_S),
        _ => None,
    };
    if let Some(op) = fused {
        let fmt = ((insn >> 25) & 0b11) as u8;
        if fmt != 0b00 {
            return None;
        }
        return Some(if rm_ok(rm) { Some(op) } else { None });
    }

    // flw / fsw: only the single-precision funct3 is ours (fld / fsd fall
    // through to later extensions).
    if opcode == RV32_LOAD_FP_OPCODE || opcode == RV32_STORE_FP_OPCODE {
        if rm != FLW_FSW_FUNCT3 {
            return None;
        }
        return Some(Some(if opcode == RV32_LOAD_FP_OPCODE {
            FpOpcode::FLW
        } else {
            FpOpcode::FSW
        }));
    }
    if opcode != RV32_FP_OPCODE {
        return None;
    }
    let funct7 = ((insn >> 25) & 0x7f) as u8;
    let rs2 = ((insn >> 20) & 0b11111) as u8;
    match funct7 {
        FADD_S_FUNCT7 => Some(if rm_ok(rm) {
            Some(FpOpcode::FADD_S)
        } else {
            None
        }),
        FSUB_S_FUNCT7 => Some(if rm_ok(rm) {
            Some(FpOpcode::FSUB_S)
        } else {
            None
        }),
        FMUL_S_FUNCT7 => Some(if rm_ok(rm) {
            Some(FpOpcode::FMUL_S)
        } else {
            None
        }),
        FDIV_S_FUNCT7 => Some(if rm_ok(rm) {
            Some(FpOpcode::FDIV_S)
        } else {
            None
        }),
        FSGNJ_S_FUNCT7 => match rm {
            FSGNJ_FUNCT3 => Some(Some(FpOpcode::FSGNJ_S)),
            FSGNJN_FUNCT3 => Some(Some(FpOpcode::FSGNJN_S)),
            FSGNJX_FUNCT3 => Some(Some(FpOpcode::FSGNJX_S)),
            _ => None,
        },
        FMIN_S_FUNCT7 => match rm {
            FMIN_FUNCT3 => Some(Some(FpOpcode::FMIN_S)),
            FMAX_FUNCT3 => Some(Some(FpOpcode::FMAX_S)),
            _ => None,
        },
        FCMP_S_FUNCT7 => match rm {
            FLE_FUNCT3 => Some(Some(FpOpcode::FLE_S)),
            FLT_FUNCT3 => Some(Some(FpOpcode::FLT_S)),
            FEQ_FUNCT3 => Some(Some(FpOpcode::FEQ_S)),
            _ => None,
        },
        FSQRT_S_FUNCT7 => {
            if rs2 != 0 {
                None
            } else {
                Some(if rm_ok(rm) {
                    Some(FpOpcode::FSQRT_S)
                } else {
                    None
                })
            }
        }
        // fclass.s (funct3 = 001) and fmv.x.s (funct3 = 000), both with rs2 = 0.
        FCLASS_S_FUNCT7 => match (rm, rs2) {
            (FCLASS_FUNCT3, 0) => Some(Some(FpOpcode::FCLASS_S)),
            (FMV_X_S_FUNCT3, 0) => Some(Some(FpOpcode::FMV_X_S)),
            _ => None,
        },
        // fmv.s.x: funct3 = 000, rs2 = 0.
        FMV_S_X_FUNCT7 => {
            if rm == FMV_X_S_FUNCT3 && rs2 == 0 {
                Some(Some(FpOpcode::FMV_S_X))
            } else {
                None
            }
        }
        // Conversions: every static mode has an opcode; DYN selects frm,
        // fixed to RNE by the psABI; the reserved encodings 101/110 are UNIMP.
        FCVT_W_S_FUNCT7 | FCVT_S_W_FUNCT7 => {
            let is_wu = match rs2 {
                FCVT_RS2_W => false,
                FCVT_RS2_WU => true,
                _ => return None, // fcvt.l.* are RV64-only
            };
            let mode = match rm {
                RM_RNE | RM_DYN => Some(RoundingMode::Rne),
                RM_RTZ => Some(RoundingMode::Rtz),
                RM_RDN => Some(RoundingMode::Rdn),
                RM_RUP => Some(RoundingMode::Rup),
                RM_RMM => Some(RoundingMode::Rmm),
                _ => None,
            };
            Some(match mode {
                Some(mode) => Some(if funct7 == FCVT_W_S_FUNCT7 {
                    FpOpcode::fcvt_f2i(mode, is_wu)
                } else {
                    FpOpcode::fcvt_i2f(mode, is_wu)
                }),
                None => None,
            })
        }
        _ => None,
    }
}

fuzz_target!(|data: &[u8]| {
    let transpiler = Rv32FTranspilerExtension::default();
    for word in data.chunks(4) {
        if word.len() < 4 {
            break;
        }
        let insn = u32::from_le_bytes(word.try_into().unwrap());
        let expected = expected_decode(insn);
        let out: Option<openvm_transpiler::TranspilerOutput<F>> =
            transpiler.process_custom(&[insn]);
        match (expected, out) {
            (Some(Some(op)), Some(output)) => {
                assert_eq!(output.instructions.len(), 1, "insn {insn:#010x}");
                let inst = output.instructions[0].as_ref().expect("instruction");
                // Operand pointers. fsw is S-type: bits 7..11 are imm[4:0]
                // (no rd), rs2 sits in bits 20..24 and lands in `b`.
                let rd = (insn >> 7) & 0b11111;
                let rs1 = (insn >> 15) & 0b11111;
                let rs2 = (insn >> 20) & 0b11111;
                let is_fsw = op == FpOpcode::FSW;
                let rd = if is_fsw { 1 } else { rd };
                if rd == 0 {
                    // The default extension is Zfinx: every FP instruction with
                    // rd = x0 discards its write and transpiles to a phantom nop.
                    let nop = openvm_transpiler::util::nop::<F>();
                    assert_eq!(
                        inst.opcode.as_usize(),
                        nop.opcode.as_usize(),
                        "insn {insn:#010x}: expected nop for rd = x0 (got {op:?})"
                    );
                } else {
                    assert_eq!(
                        inst.opcode.as_usize(),
                        op.global_opcode_usize(),
                        "insn {insn:#010x}: opcode mismatch (expected {op:?})"
                    );
                    if is_fsw {
                        assert_eq!(
                            inst.a.as_canonical_u32(),
                            4 * rs1,
                            "insn {insn:#010x}: base"
                        );
                        assert_eq!(inst.b.as_canonical_u32(), 4 * rs2, "insn {insn:#010x}: rs2");
                    } else {
                        assert_eq!(inst.a.as_canonical_u32(), 4 * rd, "insn {insn:#010x}: rd");
                        assert_eq!(inst.b.as_canonical_u32(), 4 * rs1, "insn {insn:#010x}: rs1");
                    }
                }
            }
            (Some(None), Some(output)) => {
                // UNIMP expected
                let unimp = openvm_transpiler::util::unimp::<F>();
                let inst = output.instructions[0].as_ref().expect("instruction");
                assert_eq!(
                    inst.opcode.as_usize(),
                    unimp.opcode.as_usize(),
                    "insn {insn:#010x}: expected UNIMP"
                );
            }
            (Some(Some(op)), None) => {
                panic!("insn {insn:#010x}: extension missed valid {op:?}");
            }
            (Some(None), None) => {
                panic!("insn {insn:#010x}: expected UNIMP, extension returned None");
            }
            (None, Some(_)) => {
                panic!("insn {insn:#010x}: extension claimed an instruction it must not handle");
            }
            (None, None) => {}
        }
    }
});
