use openvm_instructions::LocalOpcode;
use openvm_instructions_derive::LocalOpcode;
use openvm_rv32f_guest::RoundingMode;
use serde::{Deserialize, Serialize};
use strum::{EnumCount, EnumIter, FromRepr};

/// Opcodes for the RISC-V F (single-precision floating-point) extension.
///
/// The class offset 0x340 keeps the extension clear of rv32im (0x200-0x26x),
/// keccak256 (0x310) and sha2 (0x320). (The previous offset, 0x300, only
/// had 16 free slots below keccak256; the conversion opcodes alone now need
/// 20.) Everything in this crate refers to opcodes through
/// `global_opcode()`, so the numeric values are an internal detail.
///
/// Conversion layout: within each direction the variants are laid out as
/// `index = 2 * mode + is_wu`, so the chip's `expected_opcode` is a linear
/// combination of its one-hot mode flags and its `wu_flag`. The mode order
/// is the order in which the base (first) variant of the direction was
/// implemented: RTZ first for float→int, RNE first for int→float. `DYN` is
/// never an opcode of its own: it is transpiled to the RNE variant.
#[allow(non_camel_case_types)]
#[derive(
    Copy,
    Clone,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    EnumCount,
    EnumIter,
    FromRepr,
    LocalOpcode,
    Serialize,
    Deserialize,
)]
#[opcode_offset = 0x340]
#[repr(usize)]
pub enum FpOpcode {
    FADD_S,
    FSUB_S,
    FMUL_S,
    FDIV_S,
    FSGNJ_S,
    FSGNJN_S,
    FSGNJX_S,
    FMIN_S,
    FMAX_S,
    FLE_S,
    FLT_S,
    FEQ_S,
    FCLASS_S,
    // ── fcvt.w[u].s (float → int), mode order: RTZ, RNE, RDN, RUP, RMM ──
    FCVT_W_S,
    FCVT_WU_S,
    FCVT_W_S_RNE,
    FCVT_WU_S_RNE,
    FCVT_W_S_RDN,
    FCVT_WU_S_RDN,
    FCVT_W_S_RUP,
    FCVT_WU_S_RUP,
    FCVT_W_S_RMM,
    FCVT_WU_S_RMM,
    // ── fcvt.s.w[u] (int → float), mode order: RNE, RTZ, RDN, RUP, RMM ──
    FCVT_S_W,
    FCVT_S_WU,
    FCVT_S_W_RTZ,
    FCVT_S_WU_RTZ,
    FCVT_S_W_RDN,
    FCVT_S_WU_RDN,
    FCVT_S_W_RUP,
    FCVT_S_WU_RUP,
    FCVT_S_W_RMM,
    FCVT_S_WU_RMM,
    FMADD_S,
    FMSUB_S,
    FNMSUB_S,
    FNMADD_S,
    FSQRT_S,
    FLW,
    FSW,
    FMV_X_S,
    FMV_S_X,
}

/// Mode order of the float → int opcodes (`FCVT_W_S` = RTZ is index 0).
const F2I_MODES: [RoundingMode; 5] = [
    RoundingMode::Rtz,
    RoundingMode::Rne,
    RoundingMode::Rdn,
    RoundingMode::Rup,
    RoundingMode::Rmm,
];

/// Mode order of the int → float opcodes (`FCVT_S_W` = RNE is index 0).
const I2F_MODES: [RoundingMode; 5] = [
    RoundingMode::Rne,
    RoundingMode::Rtz,
    RoundingMode::Rdn,
    RoundingMode::Rup,
    RoundingMode::Rmm,
];

impl FpOpcode {
    /// The opcode of `fcvt.w.s` (`is_wu = false`) / `fcvt.wu.s` (`is_wu = true`)
    /// under the given static rounding mode.
    #[inline]
    pub fn fcvt_f2i(mode: RoundingMode, is_wu: bool) -> Self {
        let mode_idx = F2I_MODES.iter().position(|&m| m == mode).unwrap();
        Self::from_usize(Self::FCVT_W_S as usize + 2 * mode_idx + is_wu as usize)
    }

    /// The opcode of `fcvt.s.w` (`is_wu = false`) / `fcvt.s.wu` (`is_wu = true`)
    /// under the given static rounding mode.
    #[inline]
    pub fn fcvt_i2f(mode: RoundingMode, is_wu: bool) -> Self {
        let mode_idx = I2F_MODES.iter().position(|&m| m == mode).unwrap();
        Self::from_usize(Self::FCVT_S_W as usize + 2 * mode_idx + is_wu as usize)
    }

    /// `(is_wu, mode)` if this is an `fcvt.w[u].s` opcode.
    #[inline]
    pub fn as_fcvt_f2i(self) -> Option<(bool, RoundingMode)> {
        let idx = (self as usize).checked_sub(Self::FCVT_W_S as usize)?;
        if idx >= 2 * F2I_MODES.len() {
            return None;
        }
        Some((idx % 2 == 1, F2I_MODES[idx / 2]))
    }

    /// `(is_wu, mode)` if this is an `fcvt.s.w[u]` opcode.
    #[inline]
    pub fn as_fcvt_i2f(self) -> Option<(bool, RoundingMode)> {
        let idx = (self as usize).checked_sub(Self::FCVT_S_W as usize)?;
        if idx >= 2 * I2F_MODES.len() {
            return None;
        }
        Some((idx % 2 == 1, I2F_MODES[idx / 2]))
    }

    /// Every float → int opcode, in enum order.
    pub fn all_fcvt_f2i() -> impl Iterator<Item = Self> {
        (0..2 * F2I_MODES.len()).map(|i| Self::from_usize(Self::FCVT_W_S as usize + i))
    }

    /// Every int → float opcode, in enum order.
    pub fn all_fcvt_i2f() -> impl Iterator<Item = Self> {
        (0..2 * I2F_MODES.len()).map(|i| Self::from_usize(Self::FCVT_S_W as usize + i))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fcvt_opcode_layout_roundtrip() {
        for mode in RoundingMode::ALL {
            for is_wu in [false, true] {
                let f2i = FpOpcode::fcvt_f2i(mode, is_wu);
                assert_eq!(f2i.as_fcvt_f2i(), Some((is_wu, mode)));
                assert_eq!(f2i.as_fcvt_i2f(), None);
                let i2f = FpOpcode::fcvt_i2f(mode, is_wu);
                assert_eq!(i2f.as_fcvt_i2f(), Some((is_wu, mode)));
                assert_eq!(i2f.as_fcvt_f2i(), None);
            }
        }
        // The named variants must sit exactly where the helpers put them.
        assert_eq!(
            FpOpcode::fcvt_f2i(RoundingMode::Rne, false),
            FpOpcode::FCVT_W_S_RNE
        );
        assert_eq!(
            FpOpcode::fcvt_f2i(RoundingMode::Rdn, true),
            FpOpcode::FCVT_WU_S_RDN
        );
        assert_eq!(
            FpOpcode::fcvt_f2i(RoundingMode::Rup, true),
            FpOpcode::FCVT_WU_S_RUP
        );
        assert_eq!(
            FpOpcode::fcvt_f2i(RoundingMode::Rmm, false),
            FpOpcode::FCVT_W_S_RMM
        );
        assert_eq!(
            FpOpcode::fcvt_i2f(RoundingMode::Rtz, false),
            FpOpcode::FCVT_S_W_RTZ
        );
        assert_eq!(
            FpOpcode::fcvt_i2f(RoundingMode::Rdn, true),
            FpOpcode::FCVT_S_WU_RDN
        );
        assert_eq!(
            FpOpcode::fcvt_i2f(RoundingMode::Rup, false),
            FpOpcode::FCVT_S_W_RUP
        );
        assert_eq!(
            FpOpcode::fcvt_i2f(RoundingMode::Rmm, true),
            FpOpcode::FCVT_S_WU_RMM
        );
        assert_eq!(FpOpcode::all_fcvt_f2i().count(), 10);
        assert_eq!(FpOpcode::all_fcvt_i2f().count(), 10);
        // Non-conversion opcodes are not mistaken for conversions.
        assert_eq!(FpOpcode::FCLASS_S.as_fcvt_f2i(), None);
        assert_eq!(FpOpcode::FMADD_S.as_fcvt_i2f(), None);
        assert_eq!(FpOpcode::FCVT_S_W.as_fcvt_f2i(), None);
        assert_eq!(FpOpcode::FCVT_WU_S_RMM.as_fcvt_i2f(), None);
    }
}
