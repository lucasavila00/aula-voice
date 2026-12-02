//! expf, logf, powf and log as AssemblyScript computes them (std/assembly/math.ts with its lookup
//! tables, from musl), so this engine gives the same bytes as the AssemblyScript engine. sin, cos,
//! sqrt and floor come from `libm`: they already give the same bytes.

use crate::tables::{EXP2F_DATA_TAB, LOG_DATA_TAB1, LOG_DATA_TAB2, LOG2F_DATA_TAB, LOGF_DATA_TAB};

const EXP2F_TABLE_BITS: u32 = 5;

/// e^x (AssemblyScript `Mathf.exp`, musl `expf`).
pub fn expf(x: f32) -> f32 {
    const N: f64 = (1 << EXP2F_TABLE_BITS) as f64;
    const N_MASK: u64 = (1 << EXP2F_TABLE_BITS) - 1;
    let shift = f64::from_bits(0x4338000000000000);
    let inv_ln2n = f64::from_bits(0x3FF71547652B82FE) * N;
    let c0 = f64::from_bits(0x3FAC6AF84B912394) / N / N / N;
    let c1 = f64::from_bits(0x3FCEBFCE50FAC4F3) / N / N;
    let c2 = f64::from_bits(0x3FE62E42FF0C52D6) / N;
    let xd = x as f64;
    let ix = x.to_bits();
    let ux = (ix >> 20) & 0x7FF;
    if ux >= 0x42B {
        if ix == 0xFF800000 {
            return 0.0;
        }
        if ux >= 0x7F8 {
            return x + x;
        }
        if x > f32::from_bits(0x42B17217) {
            return x * f32::from_bits(0x7F000000);
        }
        if x < f32::from_bits(0xC2CFF1B4) {
            return 0.0;
        }
    }
    let z = inv_ln2n * xd;
    let kd = z + shift;
    let ki = kd.to_bits();
    let r = z - (kd - shift);
    let mut t = EXP2F_DATA_TAB[(ki & N_MASK) as usize];
    t = t.wrapping_add(ki << (52 - EXP2F_TABLE_BITS));
    let s = f64::from_bits(t);
    let z = c0 * r + c1;
    let mut y = c2 * r + 1.0;
    y += z * (r * r);
    y *= s;
    y as f32
}

/// ln x (AssemblyScript `Mathf.log`, musl `logf`).
pub fn logf(x: f32) -> f32 {
    const N_MASK: u32 = (1 << 4) - 1;
    let ln2 = f64::from_bits(0x3FE62E42FEFA39EF);
    let a0 = f64::from_bits(0xBFD00EA348B88334);
    let a1 = f64::from_bits(0x3FD5575B0BE00B6A);
    let a2 = f64::from_bits(0xBFDFFFFEF20A4123);
    let mut ux = x.to_bits();
    if ux.wrapping_sub(0x00800000) >= 0x7F800000 - 0x00800000 {
        if (ux << 1) == 0 {
            return f32::NEG_INFINITY;
        }
        if ux == 0x7F800000 {
            return x;
        }
        if (ux >> 31) != 0 || (ux << 1) >= 0xFF000000 {
            return (x - x) / (x - x);
        }
        ux = (x * f32::from_bits(0x4B000000)).to_bits();
        ux = ux.wrapping_sub(23 << 23);
    }
    let tmp = ux.wrapping_sub(0x3F330000);
    let i = ((tmp >> (23 - 4)) & N_MASK) as usize;
    let k = (tmp as i32) >> 23;
    let iz = ux.wrapping_sub(tmp & (0x1FF << 23));
    let invc = f64::from_bits(LOGF_DATA_TAB[2 * i]);
    let logc = f64::from_bits(LOGF_DATA_TAB[2 * i + 1]);
    let z = f32::from_bits(iz) as f64;
    let r = z * invc - 1.0;
    let y0 = logc + k as f64 * ln2;
    let r2 = r * r;
    let mut y = a1 * r + a2;
    y += a0 * r2;
    y = y * r2 + (y0 + r);
    y as f32
}

fn checkintf(iy: u32) -> i32 {
    let e = (iy >> 23) & 0xFF;
    if e < 0x7F {
        return 0;
    }
    if e > 0x7F + 23 {
        return 2;
    }
    let e = 1u32 << (0x7F + 23 - e);
    if iy & (e - 1) != 0 {
        return 0;
    }
    if iy & e != 0 {
        return 1;
    }
    2
}

fn zeroinfnanf(ux: u32) -> bool {
    (ux << 1).wrapping_sub(1) >= (0x7f800000u32 << 1) - 1
}

fn log2f_inline(ux: u32) -> f64 {
    const N_MASK: u32 = (1 << 4) - 1;
    let a0 = f64::from_bits(0x3FD27616C9496E0B);
    let a1 = f64::from_bits(0xBFD71969A075C67A);
    let a2 = f64::from_bits(0x3FDEC70A6CA7BADD);
    let a3 = f64::from_bits(0xBFE7154748BEF6C8);
    let a4 = f64::from_bits(0x3FF71547652AB82B);
    let tmp = ux.wrapping_sub(0x3F330000);
    let i = ((tmp >> (23 - 4)) & N_MASK) as usize;
    let top = tmp & 0xFF800000;
    let uz = ux.wrapping_sub(top);
    let k = (top as i32) >> 23;
    let invc = f64::from_bits(LOG2F_DATA_TAB[2 * i]);
    let logc = f64::from_bits(LOG2F_DATA_TAB[2 * i + 1]);
    let z = f32::from_bits(uz) as f64;
    let mut r = z * invc - 1.0;
    let y0 = logc + k as f64;
    let mut y = a0 * r + a1;
    let p = a2 * r + a3;
    let mut q = a4 * r + y0;
    r *= r;
    q += p * r;
    y = y * (r * r) + q;
    y
}

fn exp2f_inline(xd: f64, sign_bias: u32) -> f32 {
    const N: f64 = (1 << EXP2F_TABLE_BITS) as f64;
    const N_MASK: u64 = (1 << EXP2F_TABLE_BITS) - 1;
    let shift = f64::from_bits(0x4338000000000000) / N;
    let c0 = f64::from_bits(0x3FAC6AF84B912394);
    let c1 = f64::from_bits(0x3FCEBFCE50FAC4F3);
    let c2 = f64::from_bits(0x3FE62E42FF0C52D6);
    let kd = xd + shift;
    let ki = kd.to_bits();
    let r = xd - (kd - shift);
    let mut t = EXP2F_DATA_TAB[(ki & N_MASK) as usize];
    t = t.wrapping_add(ki.wrapping_add(sign_bias as u64) << (52 - EXP2F_TABLE_BITS));
    let s = f64::from_bits(t);
    let z = c0 * r + c1;
    let mut y = c2 * r + 1.0;
    y += z * (r * r);
    y *= s;
    y as f32
}

/// x^y (AssemblyScript `Mathf.pow`: its fast paths, then musl `powf`).
pub fn powf(x: f32, y: f32) -> f32 {
    if y.abs() <= 2.0 {
        if y == 2.0 {
            return x * x;
        }
        if y == 0.5 {
            return if x != f32::NEG_INFINITY { libm::sqrtf(x).abs() } else { f32::INFINITY };
        }
        if y == -1.0 {
            return 1.0 / x;
        }
        if y == 1.0 {
            return x;
        }
        if y == 0.0 {
            return 1.0;
        }
    }
    let upper = f64::from_bits(0x405FFFFFFFD1D571);
    let lower = -150.0;
    const SIGN_BIAS: u32 = 1 << (EXP2F_TABLE_BITS + 11);
    let mut sign_bias = 0u32;
    let mut ix = x.to_bits();
    let iy = y.to_bits();
    let ny = zeroinfnanf(iy);
    if ix.wrapping_sub(0x00800000) >= 0x7f800000 - 0x00800000 || ny {
        if ny {
            if (iy << 1) == 0 {
                return 1.0;
            }
            if ix == 0x3F800000 {
                return f32::NAN;
            }
            if (ix << 1) > (0x7F800000u32 << 1) || (iy << 1) > (0x7F800000u32 << 1) {
                return x + y;
            }
            if (ix << 1) == (0x3F800000u32 << 1) {
                return f32::NAN;
            }
            if ((ix << 1) < (0x3F800000u32 << 1)) == ((iy >> 31) == 0) {
                return 0.0;
            }
            return y * y;
        }
        if zeroinfnanf(ix) {
            let mut x2 = x * x;
            if (ix >> 31) != 0 && checkintf(iy) == 1 {
                x2 = -x2;
            }
            return if (iy as i32) < 0 { 1.0 / x2 } else { x2 };
        }
        if (ix as i32) < 0 {
            let yint = checkintf(iy);
            if yint == 0 {
                return (x - x) / (x - x);
            }
            if yint == 1 {
                sign_bias = SIGN_BIAS;
            }
            ix &= 0x7FFFFFFF;
        }
        if ix < 0x00800000 {
            ix = (x * f32::from_bits(0x4B000000)).to_bits();
            ix &= 0x7FFFFFFF;
            ix = ix.wrapping_sub(23 << 23);
        }
    }
    let logx = log2f_inline(ix);
    let ylogx = y as f64 * logx;
    if ((ylogx.to_bits() >> 47) & 0xFFFF) >= 0x80BF {
        let sign = |t: f32| if sign_bias != 0 { -t } else { t } * t;
        if ylogx > upper {
            return sign(f32::from_bits(0x70000000));
        }
        if ylogx <= lower {
            return sign(f32::from_bits(0x10000000));
        }
    }
    exp2f_inline(ylogx, sign_bias)
}

/// ln x in f64 (AssemblyScript `Math.log`, musl `log`).
pub fn log(x: f64) -> f64 {
    const N_MASK: u64 = (1 << 7) - 1;
    let b = [0xBFE0000000000000u64, 0x3FD5555555555577, 0xBFCFFFFFFFFFFDCB, 0x3FC999999995DD0C, 0xBFC55555556745A7,
        0x3FC24924A344DE30, 0xBFBFFFFFA4423D65, 0x3FBC7184282AD6CA, 0xBFB999EB43B068FF, 0x3FB78182F7AFD085,
        0xBFB5521375D145CD].map(f64::from_bits);
    let a = [0xBFE0000000000001u64, 0x3FD555555551305B, 0xBFCFFFFFFFEB4590, 0x3FC999B324F10111, 0xBFC55575E506C89F]
        .map(f64::from_bits);
    const LO: u64 = 0x3FEE000000000000;
    const HI: u64 = 0x3FF1090000000000;
    let ln2hi = f64::from_bits(0x3FE62E42FEFA3800);
    let ln2lo = f64::from_bits(0x3D2EF35793C76730);
    let ox1p27 = f64::from_bits(0x41A0000000000000);
    let ox1p52 = f64::from_bits(0x4330000000000000);
    let mut ix = x.to_bits();
    if ix.wrapping_sub(LO) < HI - LO {
        let r = x - 1.0;
        let r2 = r * r;
        let r3 = r2 * r;
        let y = r3
            * (b[1] + r * b[2] + r2 * b[3] + r3 * (b[4] + r * b[5] + r2 * b[6] + r3 * (b[7] + r * b[8] + r2 * b[9] + r3 * b[10])));
        let mut w = r * ox1p27;
        let rhi = r + w - w;
        let rlo = r - rhi;
        w = rhi * rhi * b[0];
        let hi = r + w;
        let mut lo = r - hi + w;
        lo += b[0] * rlo * (rhi + r);
        return y + lo + hi;
    }
    let top = (ix >> 48) as u32;
    if top.wrapping_sub(0x0010) >= 0x7FF0 - 0x0010 {
        if (ix << 1) == 0 {
            return -1.0 / (x * x);
        }
        if ix == f64::INFINITY.to_bits() {
            return x;
        }
        if (top & 0x8000) != 0 || (top & 0x7FF0) == 0x7FF0 {
            return (x - x) / (x - x);
        }
        ix = (x * ox1p52).to_bits();
        ix = ix.wrapping_sub(52u64 << 52);
    }
    let tmp = ix.wrapping_sub(0x3FE6000000000000);
    let i = ((tmp >> (52 - 7)) & N_MASK) as usize;
    let k = (tmp as i64) >> 52;
    let iz = ix.wrapping_sub(tmp & (0xFFFu64 << 52));
    let invc = f64::from_bits(LOG_DATA_TAB1[2 * i]);
    let logc = f64::from_bits(LOG_DATA_TAB1[2 * i + 1]);
    let z = f64::from_bits(iz);
    let chi = f64::from_bits(LOG_DATA_TAB2[2 * i]);
    let clo = f64::from_bits(LOG_DATA_TAB2[2 * i + 1]);
    let r = (z - chi - clo) * invc;
    let kd = k as f64;
    let w = kd * ln2hi + logc;
    let hi = w + r;
    let lo = w - hi + r + kd * ln2lo;
    let r2 = r * r;
    lo + r2 * a[0] + r * r2 * (a[1] + r * a[2] + r2 * (a[3] + r * a[4])) + hi
}
