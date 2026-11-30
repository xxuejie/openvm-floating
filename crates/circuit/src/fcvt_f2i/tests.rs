//! Tests for the fcvt.w.s / fcvt.wu.s chip (float -> int conversions).

#![allow(dead_code)]

use super::*;
use openvm_rv32f_guest::RoundingMode;

#[inline]
fn fcvt_w_s_rtz(bits: u32) -> u32 {
    fcvt_f2i_result(bits, false, RoundingMode::Rtz)
}

#[inline]
fn fcvt_wu_s_rtz(bits: u32) -> u32 {
    fcvt_f2i_result(bits, true, RoundingMode::Rtz)
}

const CANON: u32 = 0x7FC0_0000;

#[test]
fn test_fcvt_w_s_basic() {
    assert_eq!(fcvt_w_s_rtz(3.7f32.to_bits()), 3); // truncation toward zero
    assert_eq!(fcvt_w_s_rtz((-3.7f32).to_bits()), (-3i32) as u32);
    assert_eq!(fcvt_w_s_rtz(0.0f32.to_bits()), 0);
    assert_eq!(fcvt_w_s_rtz((-0.0f32).to_bits()), 0);
}

#[test]
fn test_fcvt_w_s_rtz_rounding() {
    // truncation: 2.5 -> 2, 3.5 -> 3, -2.5 -> -2, -3.5 -> -3
    assert_eq!(fcvt_w_s_rtz(2.5f32.to_bits()), 2);
    assert_eq!(fcvt_w_s_rtz(3.5f32.to_bits()), 3);
    assert_eq!(fcvt_w_s_rtz((-2.5f32).to_bits()), (-2i32) as u32);
    assert_eq!(fcvt_w_s_rtz((-3.5f32).to_bits()), (-3i32) as u32);
    // non-integers truncate toward zero
    assert_eq!(fcvt_w_s_rtz(2.6f32.to_bits()), 2);
    assert_eq!(fcvt_w_s_rtz(2.4f32.to_bits()), 2);
    assert_eq!(fcvt_w_s_rtz(0.4f32.to_bits()), 0);
    assert_eq!(fcvt_w_s_rtz((-0.4f32).to_bits()), 0);
}

#[test]
fn test_fcvt_w_s_special() {
    assert_eq!(fcvt_w_s_rtz(CANON), i32::MAX as u32);
    assert_eq!(fcvt_w_s_rtz(0x7FA0_0001), i32::MAX as u32); // sNaN
    assert_eq!(fcvt_w_s_rtz(f32::INFINITY.to_bits()), i32::MAX as u32);
    assert_eq!(fcvt_w_s_rtz(f32::NEG_INFINITY.to_bits()), i32::MIN as u32);
    // out of range saturates
    assert_eq!(fcvt_w_s_rtz(3e9f32.to_bits()), i32::MAX as u32);
    assert_eq!(fcvt_w_s_rtz((-3e9f32).to_bits()), i32::MIN as u32);
    // boundaries: 2^31 saturates, -2^31 is in range
    assert_eq!(fcvt_w_s_rtz(2147483648.0f32.to_bits()), i32::MAX as u32);
    assert_eq!(fcvt_w_s_rtz((-2147483648.0f32).to_bits()), i32::MIN as u32);
    // just inside the boundary
    assert_eq!(
        fcvt_w_s_rtz((-2147483520.0f32).to_bits()),
        (-2147483520i32) as u32
    );
}

#[test]
fn test_fcvt_wu_s_basic() {
    assert_eq!(fcvt_wu_s_rtz(3.7f32.to_bits()), 3); // truncation toward zero
    assert_eq!(fcvt_wu_s_rtz(0.0f32.to_bits()), 0);
    assert_eq!(fcvt_wu_s_rtz(4294967040.0f32.to_bits()), 4294967040);
}

#[test]
fn test_fcvt_wu_s_negative_is_zero() {
    assert_eq!(fcvt_wu_s_rtz((-0.4f32).to_bits()), 0);
    assert_eq!(fcvt_wu_s_rtz((-0.5f32).to_bits()), 0); // RNE -> -0 -> 0
    assert_eq!(fcvt_wu_s_rtz((-3.0f32).to_bits()), 0);
    assert_eq!(fcvt_wu_s_rtz(f32::NEG_INFINITY.to_bits()), 0);
    assert_eq!(fcvt_wu_s_rtz((-3e9f32).to_bits()), 0);
}

#[test]
fn test_fcvt_wu_s_special() {
    assert_eq!(fcvt_wu_s_rtz(CANON), u32::MAX);
    assert_eq!(fcvt_wu_s_rtz(f32::INFINITY.to_bits()), u32::MAX);
    // 3e9 is in range for u32
    assert_eq!(fcvt_wu_s_rtz(3e9f32.to_bits()), 3000000000);
    // 5e9 saturates
    assert_eq!(fcvt_wu_s_rtz(5e9f32.to_bits()), u32::MAX);
}

#[test]
fn test_fcvt_f2i_result_dispatch() {
    assert_eq!(
        fcvt_f2i_result(3.7f32.to_bits(), false, RoundingMode::Rtz),
        3
    ); // truncation toward zero
    assert_eq!(
        fcvt_f2i_result((-3.7f32).to_bits(), true, RoundingMode::Rtz),
        0
    );
}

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

/// Property check (independent of the implementation): the result must be the
/// IEEE 754 rounding of the f64-exact input to an integer under `mode`,
/// clipped to the destination range; NaN gives the max value.
fn check_fcvt_f2i(bits: u32, is_wu: bool, mode: RoundingMode, result: u32) {
    let f = f32::from_bits(bits);
    let (min, max) = if is_wu {
        (0i64, u32::MAX as i64)
    } else {
        (i32::MIN as i64, i32::MAX as i64)
    };
    if f.is_nan() {
        assert_eq!(result as i64, max, "fcvt({bits:#010x}) is NaN");
        return;
    }
    let fd = f as f64;
    let r: i64 = if is_wu {
        result as i64
    } else {
        result as i32 as i64
    };
    if f.is_infinite() || fd < min as f64 || fd > max as f64 {
        // Out of range before rounding: clipped to the nearest end.
        let expect = if fd < min as f64 { min } else { max };
        assert_eq!(
            r, expect,
            "fcvt({f}) out of range, expected clip to {expect}"
        );
        return;
    }
    let r_f = r as f64;
    // Every f32 is exactly representable in f64, and so are the comparisons.
    match mode {
        // truncation: |r| <= |f| and |f - r| < 1
        RoundingMode::Rtz => assert!(
            r_f.abs() <= fd.abs() && (fd - r_f).abs() < 1.0,
            "fcvt.rtz({f}) = {r}: not a truncation"
        ),
        // floor: r <= f < r + 1
        RoundingMode::Rdn => assert!(
            r_f <= fd && fd < r_f + 1.0,
            "fcvt.rdn({f}) = {r}: not the floor"
        ),
        // ceiling: r - 1 < f <= r
        RoundingMode::Rup => assert!(
            r_f - 1.0 < fd && fd <= r_f,
            "fcvt.rup({f}) = {r}: not the ceiling"
        ),
        RoundingMode::Rne | RoundingMode::Rmm => {
            let err = (fd - r_f).abs();
            assert!(
                err <= 0.5,
                "fcvt({f}) = {r}: not a nearest integer (err {err})"
            );
            if err == 0.5 {
                match mode {
                    RoundingMode::Rne => {
                        assert_eq!(r & 1, 0, "fcvt.rne({f}) = {r}: tie not to even")
                    }
                    RoundingMode::Rmm => assert!(
                        r_f.abs() > fd.abs(),
                        "fcvt.rmm({f}) = {r}: tie not away from zero"
                    ),
                    _ => unreachable!(),
                }
            }
        }
    }
}

#[test]
fn fuzz_fcvt_f2i() {
    let mut rng = XorShift64::new(0xFC77_2025_000B);
    // Interesting boundaries: saturation thresholds, tie points, small values.
    let specials = [
        0x0000_0000,
        0x8000_0000,
        CANON,
        0x7FA0_0001,
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        2147483648.0f32.to_bits(),
        (-2147483648.0f32).to_bits(),
        2147483520.0f32.to_bits(),
        (-2147483520.0f32).to_bits(),
        4294967040.0f32.to_bits(),
        4294967296.0f32.to_bits(),
        0.5f32.to_bits(),
        (-0.5f32).to_bits(),
        1.5f32.to_bits(),
        (-1.5f32).to_bits(),
        2.5f32.to_bits(),
        (-2.5f32).to_bits(),
        3.5f32.to_bits(),
        (-3.5f32).to_bits(),
        0.49999997f32.to_bits(),
        (-0.49999997f32).to_bits(),
        0.50000006f32.to_bits(),
        (-0.50000006f32).to_bits(),
        1.0000001f32.to_bits(),
        (-1.0000001f32).to_bits(),
        4194304.5f32.to_bits(),
        (-4194304.5f32).to_bits(),
        8388607.5f32.to_bits(),
        (-8388607.5f32).to_bits(),
        1e-20f32.to_bits(),
        (-1e-20f32).to_bits(),
        1e-40f32.to_bits(),
        (-1e-40f32).to_bits(),
        3e9f32.to_bits(),
        (-3e9f32).to_bits(),
        5e9f32.to_bits(),
    ];
    for i in 0..200_000 {
        let bits = if i % 4 == 0 {
            specials[(rng.next_u32() as usize) % specials.len()]
        } else {
            rng.next_u32()
        };
        for is_wu in [false, true] {
            for mode in RoundingMode::ALL {
                check_fcvt_f2i(bits, is_wu, mode, fcvt_f2i_result(bits, is_wu, mode));
            }
        }
        // The legacy RTZ wrappers.
        check_fcvt_f2i(bits, false, RoundingMode::Rtz, fcvt_w_s_rtz(bits));
        check_fcvt_f2i(bits, true, RoundingMode::Rtz, fcvt_wu_s_rtz(bits));
    }
}

// ── Directed / nearest modes ─────────────────────────────────────────────

#[test]
fn test_fcvt_w_s_floor_ceiling() {
    let (rdn, rup) = (RoundingMode::Rdn, RoundingMode::Rup);
    assert_eq!(fcvt_f2i_result(2.5f32.to_bits(), false, rdn), 2);
    assert_eq!(fcvt_f2i_result(2.5f32.to_bits(), false, rup), 3);
    assert_eq!(
        fcvt_f2i_result((-2.5f32).to_bits(), false, rdn),
        (-3i32) as u32
    );
    assert_eq!(
        fcvt_f2i_result((-2.5f32).to_bits(), false, rup),
        (-2i32) as u32
    );
    assert_eq!(fcvt_f2i_result(3.7f32.to_bits(), false, rdn), 3);
    assert_eq!(fcvt_f2i_result(3.7f32.to_bits(), false, rup), 4);
    assert_eq!(
        fcvt_f2i_result((-3.7f32).to_bits(), false, rdn),
        (-4i32) as u32
    );
    assert_eq!(
        fcvt_f2i_result((-3.7f32).to_bits(), false, rup),
        (-3i32) as u32
    );
    // |x| < 1 (the shift gadget does not run on these rows)
    assert_eq!(fcvt_f2i_result(0.5f32.to_bits(), false, rdn), 0);
    assert_eq!(fcvt_f2i_result(0.5f32.to_bits(), false, rup), 1);
    assert_eq!(
        fcvt_f2i_result((-0.5f32).to_bits(), false, rdn),
        (-1i32) as u32
    );
    assert_eq!(fcvt_f2i_result((-0.5f32).to_bits(), false, rup), 0);
    assert_eq!(fcvt_f2i_result(1e-40f32.to_bits(), false, rdn), 0);
    assert_eq!(fcvt_f2i_result(1e-40f32.to_bits(), false, rup), 1);
    assert_eq!(
        fcvt_f2i_result((-1e-40f32).to_bits(), false, rdn),
        (-1i32) as u32
    );
    assert_eq!(fcvt_f2i_result((-1e-40f32).to_bits(), false, rup), 0);
    assert_eq!(fcvt_f2i_result(0.0f32.to_bits(), false, rup), 0);
    assert_eq!(fcvt_f2i_result((-0.0f32).to_bits(), false, rdn), 0);
    // Integers are unchanged in every mode.
    for mode in RoundingMode::ALL {
        assert_eq!(
            fcvt_f2i_result((-2147483520.0f32).to_bits(), false, mode),
            (-2147483520i32) as u32
        );
        assert_eq!(
            fcvt_f2i_result(8388608.0f32.to_bits(), false, mode),
            8388608
        );
        assert_eq!(fcvt_f2i_result(1.0f32.to_bits(), false, mode), 1);
    }
}

#[test]
fn test_fcvt_w_s_nearest_modes() {
    let (rne, rmm) = (RoundingMode::Rne, RoundingMode::Rmm);
    // ties: RNE to even, RMM away from zero
    for (x, even, away) in [
        (0.5f32, 0, 1),
        (1.5, 2, 2),
        (2.5, 2, 3),
        (3.5, 4, 4),
        (-0.5, 0, -1),
        (-1.5, -2, -2),
        (-2.5, -2, -3),
        (-3.5, -4, -4),
    ] {
        assert_eq!(
            fcvt_f2i_result(x.to_bits(), false, rne) as i32,
            even,
            "rne({x})"
        );
        assert_eq!(
            fcvt_f2i_result(x.to_bits(), false, rmm) as i32,
            away,
            "rmm({x})"
        );
    }
    // non-ties agree
    for x in [
        0.49999997f32,
        0.50000006f32,
        std::f32::consts::E,
        -0.49999997f32,
        -0.50000006f32,
        -std::f32::consts::E,
        4194304.5f32,
        8388607.5f32,
    ] {
        let expected = (x as f64).round_ties_even() as i32;
        assert_eq!(
            fcvt_f2i_result(x.to_bits(), false, rne) as i32,
            expected,
            "rne({x})"
        );
        if (x as f64).abs().fract() != 0.5 {
            assert_eq!(
                fcvt_f2i_result(x.to_bits(), false, rmm) as i32,
                expected,
                "rmm({x})"
            );
        }
    }
    // 4194304.5 = 2^22 + 0.5: tie with even truncation -> RNE keeps, RMM goes up
    assert_eq!(fcvt_f2i_result(4194304.5f32.to_bits(), false, rne), 4194304);
    assert_eq!(fcvt_f2i_result(4194304.5f32.to_bits(), false, rmm), 4194305);
    assert_eq!(fcvt_f2i_result(8388607.5f32.to_bits(), false, rne), 8388608);
    assert_eq!(fcvt_f2i_result(8388607.5f32.to_bits(), false, rmm), 8388608);
}

#[test]
fn test_fcvt_wu_s_modes() {
    // .wu: negative inputs give 0 in every mode (clipped after rounding).
    for mode in RoundingMode::ALL {
        assert_eq!(fcvt_f2i_result((-0.5f32).to_bits(), true, mode), 0);
        assert_eq!(fcvt_f2i_result((-3.7f32).to_bits(), true, mode), 0);
        assert_eq!(fcvt_f2i_result(f32::NEG_INFINITY.to_bits(), true, mode), 0);
        assert_eq!(fcvt_f2i_result(CANON, true, mode), u32::MAX);
        assert_eq!(
            fcvt_f2i_result(f32::INFINITY.to_bits(), true, mode),
            u32::MAX
        );
        assert_eq!(
            fcvt_f2i_result(4294967296.0f32.to_bits(), true, mode),
            u32::MAX
        );
        assert_eq!(
            fcvt_f2i_result(4294967040.0f32.to_bits(), true, mode),
            4294967040
        );
    }
    assert_eq!(
        fcvt_f2i_result(3.7f32.to_bits(), true, RoundingMode::Rdn),
        3
    );
    assert_eq!(
        fcvt_f2i_result(3.7f32.to_bits(), true, RoundingMode::Rup),
        4
    );
    assert_eq!(
        fcvt_f2i_result(0.5f32.to_bits(), true, RoundingMode::Rup),
        1
    );
    assert_eq!(
        fcvt_f2i_result(0.5f32.to_bits(), true, RoundingMode::Rne),
        0
    );
    assert_eq!(
        fcvt_f2i_result(0.5f32.to_bits(), true, RoundingMode::Rmm),
        1
    );
}

#[test]
fn test_fcvt_w_s_special_all_modes() {
    // The special classes are rounding-mode independent (ISA manual, table
    // "Domains of float-to-integer conversions").
    for mode in RoundingMode::ALL {
        assert_eq!(fcvt_f2i_result(CANON, false, mode), i32::MAX as u32);
        assert_eq!(fcvt_f2i_result(0x7FA0_0001, false, mode), i32::MAX as u32);
        assert_eq!(
            fcvt_f2i_result(f32::INFINITY.to_bits(), false, mode),
            i32::MAX as u32
        );
        assert_eq!(
            fcvt_f2i_result(f32::NEG_INFINITY.to_bits(), false, mode),
            i32::MIN as u32
        );
        assert_eq!(
            fcvt_f2i_result(3e9f32.to_bits(), false, mode),
            i32::MAX as u32
        );
        assert_eq!(
            fcvt_f2i_result((-3e9f32).to_bits(), false, mode),
            i32::MIN as u32
        );
        assert_eq!(
            fcvt_f2i_result(2147483648.0f32.to_bits(), false, mode),
            i32::MAX as u32
        );
        assert_eq!(
            fcvt_f2i_result((-2147483648.0f32).to_bits(), false, mode),
            i32::MIN as u32
        );
        assert_eq!(
            fcvt_f2i_result((-2147483904.0f32).to_bits(), false, mode),
            i32::MIN as u32
        );
    }
}
