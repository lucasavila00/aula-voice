//! ln x in float32 and float64, as musl computes them (its lookup-table versions). AssemblyScript's
//! `Mathf.log` and `Math.log`, and ONNX Runtime's Log op in WebAssembly, are the same code. sin, cos
//! and sqrt come from `libm` (also musl).

use crate::tables::{LOG_DATA_TAB1, LOG_DATA_TAB2, LOGF_DATA_TAB};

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
            return f32::NAN; // musl: (x - x) / (x - x)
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

/// ln x in f64 (AssemblyScript `Math.log`, musl `log`).
pub fn log(x: f64) -> f64 {
    const N_MASK: u64 = (1 << 7) - 1;
    let b = [
        0xBFE0000000000000u64,
        0x3FD5555555555577,
        0xBFCFFFFFFFFFFDCB,
        0x3FC999999995DD0C,
        0xBFC55555556745A7,
        0x3FC24924A344DE30,
        0xBFBFFFFFA4423D65,
        0x3FBC7184282AD6CA,
        0xBFB999EB43B068FF,
        0x3FB78182F7AFD085,
        0xBFB5521375D145CD,
    ]
    .map(f64::from_bits);
    let a = [
        0xBFE0000000000001u64,
        0x3FD555555551305B,
        0xBFCFFFFFFFEB4590,
        0x3FC999B324F10111,
        0xBFC55575E506C89F,
    ]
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
            * (b[1]
                + r * b[2]
                + r2 * b[3]
                + r3 * (b[4]
                    + r * b[5]
                    + r2 * b[6]
                    + r3 * (b[7] + r * b[8] + r2 * b[9] + r3 * b[10])));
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
            return f64::NAN; // musl: (x - x) / (x - x)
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
