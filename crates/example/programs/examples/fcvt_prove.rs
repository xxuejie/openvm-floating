//! FCLASS.S / FCVT test: classification and float <-> int conversions in
//! every rounding mode.
//!
//! Reveals 20 u32 results:
//!   0: fclass(1.5)             = 1 << 6 (+normal)
//!   1: fclass(-inf)            = 1 << 0 (-inf)
//!   2: fclass(qNaN)            = 1 << 9
//!   3: fcvt.w.s 3.7   rtz      = 3
//!   4: fcvt.w.s -3.7  rtz      = -3 = 0xFFFFFFFD
//!   5: fcvt.wu.s NaN  rtz      = 0xFFFFFFFF
//!   6: fcvt.s.w -42   rne      = -42.0 (bits)
//!   7: fcvt.s.wu 42   rne      = 42.0 (bits)
//!   8: fcvt.w.s -2.5  rdn      = -3
//!   9: fcvt.w.s -2.5  rup      = -2
//!  10: fcvt.w.s 2.5   rne      = 2 (tie to even)
//!  11: fcvt.w.s 2.5   rmm      = 3 (tie away from zero)
//!  12: fcvt.w.s 0.5   rdn      = 0
//!  13: fcvt.w.s 0.5   rup      = 1
//!  14: fcvt.wu.s 0.5  rmm      = 1
//!  15: fcvt.s.w 2^24+1 rmm     = 2^24+2 (bits)
//!  16: fcvt.s.w -(2^24+1) rdn  = -(2^24+2) (bits)
//!  17: fcvt.s.wu u32::MAX rtz  = 2^32-256 (bits)
//!  18: fcvt.s.wu u32::MAX rup  = 2^32 (bits)
//!  19: fcvt.s.wu u32::MAX rne  = 2^32 (bits)

#![no_main]
#![no_std]

openvm::entry!(main);

/// fclass.s: funct7 = 0b1110000, funct3 = 001, rs2 = x0.
macro_rules! fclass {
    ($a:expr, $slot:expr) => {{
        let result: u32;
        unsafe {
            core::arch::asm!(
                ".insn r 0x53, {f3}, {f7}, {rd}, {rs1}, x0",
                f3 = const openvm_rv32f_guest::FCLASS_FUNCT3,
                f7 = const openvm_rv32f_guest::FCLASS_S_FUNCT7,
                rd = out(reg) result,
                rs1 = in(reg) $a,
            );
        }
        openvm::io::reveal_u32(result, $slot);
    }};
}

/// fcvt: funct3 = rm. Every static mode is supported in both directions;
/// rs2 = x0 for W / x1 for WU.
macro_rules! fcvt {
    ($funct7:expr, $rm:expr, $rs2:tt, $a:expr, $slot:expr) => {{
        let result: u32;
        unsafe {
            core::arch::asm!(
                concat!(".insn r 0x53, {f3}, {f7}, {rd}, {rs1}, ", $rs2),
                f3 = const $rm,
                f7 = const $funct7,
                rd = out(reg) result,
                rs1 = in(reg) $a,
            );
        }
        openvm::io::reveal_u32(result, $slot);
    }};
}

pub fn main() {
    let pos1_5: u32 = 0x3FC00000; // 1.5
    let neg_inf: u32 = 0xFF800000; // -inf
    let qnan: u32 = 0x7FC00000; // canonical NaN
    let pos3_7: u32 = 0x40666666; // 3.7
    let neg3_7: u32 = 0xC0666666; // -3.7
    let neg42: u32 = (-42i32) as u32;
    let pos42: u32 = 42;

    fclass!(pos1_5, 0);
    fclass!(neg_inf, 1);
    fclass!(qnan, 2);
    // float → int: RTZ is the C cast
    fcvt!(
        openvm_rv32f_guest::FCVT_W_S_FUNCT7,
        openvm_rv32f_guest::RM_RTZ,
        "x0",
        pos3_7,
        3
    );
    fcvt!(
        openvm_rv32f_guest::FCVT_W_S_FUNCT7,
        openvm_rv32f_guest::RM_RTZ,
        "x0",
        neg3_7,
        4
    );
    fcvt!(
        openvm_rv32f_guest::FCVT_W_S_FUNCT7,
        openvm_rv32f_guest::RM_RTZ,
        "x1",
        qnan,
        5
    );
    // int → float: RNE is the C cast
    fcvt!(
        openvm_rv32f_guest::FCVT_S_W_FUNCT7,
        openvm_rv32f_guest::RM_RNE,
        "x0",
        neg42,
        6
    );
    fcvt!(
        openvm_rv32f_guest::FCVT_S_W_FUNCT7,
        openvm_rv32f_guest::RM_RNE,
        "x1",
        pos42,
        7
    );

    // ── Directed and ties-away modes ──────────────────────────────────
    let pos2_5: u32 = 0x40200000; // 2.5
    let neg2_5: u32 = 0xC0200000; // -2.5
    let pos_half: u32 = 0x3F000000; // 0.5
    let p2e24_p1: u32 = 0x01000001; // 2^24 + 1 (tie between 2^24 and 2^24 + 2)
    let neg2e24_p1: u32 = 0xFEFFFFFF; // -(2^24 + 1)
    let u32_max: u32 = 0xFFFFFFFF;

    fcvt!(
        openvm_rv32f_guest::FCVT_W_S_FUNCT7,
        openvm_rv32f_guest::RM_RDN,
        "x0",
        neg2_5,
        8
    );
    fcvt!(
        openvm_rv32f_guest::FCVT_W_S_FUNCT7,
        openvm_rv32f_guest::RM_RUP,
        "x0",
        neg2_5,
        9
    );
    fcvt!(
        openvm_rv32f_guest::FCVT_W_S_FUNCT7,
        openvm_rv32f_guest::RM_RNE,
        "x0",
        pos2_5,
        10
    );
    fcvt!(
        openvm_rv32f_guest::FCVT_W_S_FUNCT7,
        openvm_rv32f_guest::RM_RMM,
        "x0",
        pos2_5,
        11
    );
    fcvt!(
        openvm_rv32f_guest::FCVT_W_S_FUNCT7,
        openvm_rv32f_guest::RM_RDN,
        "x0",
        pos_half,
        12
    );
    fcvt!(
        openvm_rv32f_guest::FCVT_W_S_FUNCT7,
        openvm_rv32f_guest::RM_RUP,
        "x0",
        pos_half,
        13
    );
    fcvt!(
        openvm_rv32f_guest::FCVT_W_S_FUNCT7,
        openvm_rv32f_guest::RM_RMM,
        "x1",
        pos_half,
        14
    );

    fcvt!(
        openvm_rv32f_guest::FCVT_S_W_FUNCT7,
        openvm_rv32f_guest::RM_RMM,
        "x0",
        p2e24_p1,
        15
    );
    fcvt!(
        openvm_rv32f_guest::FCVT_S_W_FUNCT7,
        openvm_rv32f_guest::RM_RDN,
        "x0",
        neg2e24_p1,
        16
    );
    fcvt!(
        openvm_rv32f_guest::FCVT_S_W_FUNCT7,
        openvm_rv32f_guest::RM_RTZ,
        "x1",
        u32_max,
        17
    );
    fcvt!(
        openvm_rv32f_guest::FCVT_S_W_FUNCT7,
        openvm_rv32f_guest::RM_RUP,
        "x1",
        u32_max,
        18
    );
    fcvt!(
        openvm_rv32f_guest::FCVT_S_W_FUNCT7,
        openvm_rv32f_guest::RM_DYN,
        "x1",
        u32_max,
        19
    );
}
