//! Tests for the fcvt.s.w / fcvt.s.wu chip (int -> float conversions).

#![allow(dead_code)]

use super::*;
use openvm_rv32f_guest::RoundingMode;

#[inline]
fn fcvt_s_w_rne(x: u32) -> u32 {
    fcvt_i2f_result(x, false, RoundingMode::Rne)
}

#[inline]
fn fcvt_s_wu_rne(x: u32) -> u32 {
    fcvt_i2f_result(x, true, RoundingMode::Rne)
}

#[test]
fn test_fcvt_s_w_basic() {
    assert_eq!(fcvt_s_w_rne(0), 0.0f32.to_bits());
    assert_eq!(fcvt_s_w_rne(42), 42.0f32.to_bits());
    assert_eq!(fcvt_s_w_rne((-42i32) as u32), (-42.0f32).to_bits());
    assert_eq!(fcvt_s_w_rne(1), 1.0f32.to_bits());
    assert_eq!(fcvt_s_w_rne(i32::MAX as u32), 2147483648.0f32.to_bits());
    assert_eq!(fcvt_s_w_rne(i32::MIN as u32), (-2147483648.0f32).to_bits());
}

#[test]
fn test_fcvt_s_w_rne_rounding() {
    // 2^24 + 1 is exactly between 2^24 and 2^24 + 2; RNE ties-to-even -> 2^24
    assert_eq!(fcvt_s_w_rne(0x0100_0001), 16777216.0f32.to_bits());
    // 2^24 + 3 rounds to 2^24 + 4 (2^24+3 is the midpoint of +2 and +4)
    assert_eq!(fcvt_s_w_rne(0x0100_0003), 16777220.0f32.to_bits());
    // negative: -(2^24 + 1) -> -(2^24) (ties to even)
    assert_eq!(
        fcvt_s_w_rne((-16777217i32) as u32),
        (-16777216.0f32).to_bits()
    );
}

#[test]
fn test_fcvt_s_wu_basic() {
    assert_eq!(fcvt_s_wu_rne(0), 0.0f32.to_bits());
    assert_eq!(fcvt_s_wu_rne(42), 42.0f32.to_bits());
    // 2^32 - 1 rounds up to 2^32
    assert_eq!(fcvt_s_wu_rne(u32::MAX), 4294967296.0f32.to_bits());
    assert_eq!(fcvt_s_wu_rne(0x8000_0000), 2147483648.0f32.to_bits());
}

#[test]
fn test_fcvt_s_wu_rne_rounding() {
    assert_eq!(fcvt_s_wu_rne(0x0100_0001), 16777216.0f32.to_bits());
    assert_eq!(fcvt_s_wu_rne(0x0100_0003), 16777220.0f32.to_bits());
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

/// Neighbors of a nonzero finite f32 in value order (toward +inf / toward -inf).
fn f32_neighbors(bits: u32) -> (f32, f32) {
    debug_assert!(bits != 0);
    let (up, down) = if bits & 0x8000_0000 == 0 {
        (bits + 1, bits - 1)
    } else {
        (bits - 1, bits + 1)
    };
    (f32::from_bits(up), f32::from_bits(down))
}

/// Property check (independent of the implementation): the result must be the
/// f32 selected by `mode` from the two f32 neighbours bracketing the exact
/// (f64) integer value. All comparisons are done in f64, which is exact here.
fn check_fcvt_i2f(x: u32, is_wu: bool, mode: RoundingMode, result_bits: u32) {
    let xd = if is_wu { x as f64 } else { (x as i32) as f64 };
    let y = f32::from_bits(result_bits);
    assert!(!y.is_nan() && !y.is_infinite(), "fcvt({x:#010x}) -> {y}");
    if xd == 0.0 {
        assert_eq!(result_bits, 0, "fcvt(0) must be +0.0");
        return;
    }
    assert_eq!(y.is_sign_negative(), xd < 0.0, "fcvt({x:#010x}) sign");
    let err = (y as f64 - xd).abs();
    let (up, down) = f32_neighbors(result_bits);
    let up_err = (up as f64 - xd).abs();
    let down_err = (xd - down as f64).abs();
    let yd = y as f64;
    match mode {
        RoundingMode::Rne => {
            assert!(
                err <= up_err && err <= down_err,
                "fcvt.rne({x:#010x}) = {y}: not a nearest f32 (up {up}, down {down})"
            );
            if err == up_err || err == down_err {
                assert_eq!(
                    result_bits & 1,
                    0,
                    "fcvt.rne({x:#010x}) = {y}: midpoint tie not to even mantissa"
                );
            }
        }
        RoundingMode::Rmm => {
            assert!(
                err <= up_err && err <= down_err,
                "fcvt.rmm({x:#010x}) = {y}: not a nearest f32 (up {up}, down {down})"
            );
            if err == up_err || err == down_err {
                assert!(
                    yd.abs() > xd.abs(),
                    "fcvt.rmm({x:#010x}) = {y}: midpoint tie not away from zero"
                );
            }
        }
        RoundingMode::Rtz => {
            assert!(
                yd.abs() <= xd.abs(),
                "fcvt.rtz({x:#010x}) = {y}: magnitude grew"
            );
            let away = if yd < 0.0 { down } else { up };
            assert!(
                (away as f64).abs() > xd.abs(),
                "fcvt.rtz({x:#010x}) = {y}: a neighbour closer to |x| was discarded"
            );
        }
        RoundingMode::Rdn => {
            assert!(yd <= xd, "fcvt.rdn({x:#010x}) = {y}: above the value");
            assert!(
                (up as f64) > xd,
                "fcvt.rdn({x:#010x}) = {y}: a larger f32 still fits"
            );
        }
        RoundingMode::Rup => {
            assert!(yd >= xd, "fcvt.rup({x:#010x}) = {y}: below the value");
            assert!(
                (down as f64) < xd,
                "fcvt.rup({x:#010x}) = {y}: a smaller f32 still fits"
            );
        }
    }
}

#[test]
fn fuzz_fcvt_i2f() {
    let mut rng = XorShift64::new(0x12F0_2025_000C);
    let specials = [
        0,
        1,
        u32::MAX,
        i32::MIN as u32,
        i32::MAX as u32,
        0x0100_0001, // 2^24 + 1 (tie)
        0x0100_0003, // 2^24 + 3 (tie)
        (-16777217i32) as u32,
        (-16777219i32) as u32,
        0x0080_0001, // 2^23 + 1 (exact)
        0x00FF_FFFF,
        0xFFFF_FF00,
        0x8000_0001, // -(2^31 + 1)
        0x7FFF_FF01,
    ];
    for i in 0..200_000 {
        let x = if i % 4 == 0 {
            specials[(rng.next_u32() as usize) % specials.len()]
        } else {
            rng.next_u32()
        };
        for is_wu in [false, true] {
            for mode in RoundingMode::ALL {
                check_fcvt_i2f(x, is_wu, mode, fcvt_i2f_result(x, is_wu, mode));
            }
        }
        check_fcvt_i2f(x, false, RoundingMode::Rne, fcvt_s_w_rne(x));
        check_fcvt_i2f(x, true, RoundingMode::Rne, fcvt_s_wu_rne(x));
    }
}

#[test]
fn test_fcvt_i2f_directed_modes() {
    let (rtz, rdn, rup, rmm) = (
        RoundingMode::Rtz,
        RoundingMode::Rdn,
        RoundingMode::Rup,
        RoundingMode::Rmm,
    );
    // 2^24 + 1 is a tie: RNE -> 2^24 (even), RMM -> 2^24 + 2, RTZ -> 2^24.
    assert_eq!(
        fcvt_i2f_result(0x0100_0001, false, rtz),
        16777216.0f32.to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(0x0100_0001, false, rmm),
        16777218.0f32.to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(0x0100_0001, false, rdn),
        16777216.0f32.to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(0x0100_0001, false, rup),
        16777218.0f32.to_bits()
    );
    // negative tie: -(2^24 + 1): RDN -> -(2^24 + 2), RUP -> -2^24.
    assert_eq!(
        fcvt_i2f_result(0xFEFF_FFFF, false, rdn),
        (-16777218.0f32).to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(0xFEFF_FFFF, false, rup),
        (-16777216.0f32).to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(0xFEFF_FFFF, false, rtz),
        (-16777216.0f32).to_bits()
    );
    // i32::MIN + 1 lies between -2^31 and -(2^31 - 128): RDN -> -2^31, RUP / RTZ -> -(2^31 - 128).
    assert_eq!(
        fcvt_i2f_result(0x8000_0001, false, rdn),
        (-2147483648.0f32).to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(0x8000_0001, false, rup),
        (-2147483520.0f32).to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(0x8000_0001, false, rtz),
        (-2147483520.0f32).to_bits()
    );
    // the same bits as u32 (2^31 + 1): RUP -> 2^31 + 256, RTZ / RDN -> 2^31.
    assert_eq!(
        fcvt_i2f_result(0x8000_0001, true, rup),
        2147483904.0f32.to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(0x8000_0001, true, rtz),
        2147483648.0f32.to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(0x8000_0001, true, rdn),
        2147483648.0f32.to_bits()
    );
    // Around the 2^31 / (2^31 + 256) midpoint (2^31 + 128) as u32:
    // 2^31 + 127 rounds down in every mode but RUP; 2^31 + 129 rounds up in
    // every mode but RDN / RTZ; the exact tie goes to even (RNE) or away (RMM).
    assert_eq!(
        fcvt_i2f_result(0x8000_007F, true, rmm),
        2147483648.0f32.to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(0x8000_007F, true, rup),
        2147483904.0f32.to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(0x8000_0081, true, rmm),
        2147483904.0f32.to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(0x8000_0081, true, rdn),
        2147483648.0f32.to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(0x8000_0080, true, RoundingMode::Rne),
        2147483648.0f32.to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(0x8000_0080, true, rmm),
        2147483904.0f32.to_bits()
    );
    // u32::MAX: RUP / RMM -> 2^32 (carry into the exponent), RTZ / RDN -> 2^32 - 256.
    assert_eq!(
        fcvt_i2f_result(u32::MAX, true, rup),
        4294967296.0f32.to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(u32::MAX, true, rmm),
        4294967296.0f32.to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(u32::MAX, true, rtz),
        4294967040.0f32.to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(u32::MAX, true, rdn),
        4294967040.0f32.to_bits()
    );
    // i32::MAX: RTZ -> 2^31 - 128, RUP -> 2^31.
    assert_eq!(
        fcvt_i2f_result(i32::MAX as u32, false, rtz),
        2147483520.0f32.to_bits()
    );
    assert_eq!(
        fcvt_i2f_result(i32::MAX as u32, false, rup),
        2147483648.0f32.to_bits()
    );
    // Exact values are unchanged in every mode; zero is +0.
    for mode in RoundingMode::ALL {
        assert_eq!(fcvt_i2f_result(0, false, mode), 0);
        assert_eq!(
            fcvt_i2f_result(0x0100_0002, false, mode),
            16777218.0f32.to_bits()
        );
        assert_eq!(
            fcvt_i2f_result(i32::MIN as u32, false, mode),
            (-2147483648.0f32).to_bits()
        );
        assert_eq!(
            fcvt_i2f_result(0xFFFF_FF00, true, mode),
            4294967040.0f32.to_bits()
        );
        assert_eq!(fcvt_i2f_result(123456, false, mode), 123456.0f32.to_bits());
    }
}
