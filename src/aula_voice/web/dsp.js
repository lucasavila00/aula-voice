// The math of the player panel (web/panel.js): spectrogram (STFT), pitch (YIN) and level (RMS).
// Plain JavaScript with no dependencies. The pages inline this file; tests/test_play_dsp.py runs it in Node.
const DSP = (() => {
  const FMIN = 30, FMAX = 12000;        // the frequency axis of the spectrogram (log scale)
  const DB_MIN = -100, DB_MAX = -20;    // the color range of the spectrogram, in dB re full scale
  const F0_MIN = 28, F0_MAX = 600;      // the pitch search range: down to 28 Hz for a quiet low tail
  const F0_GATE = -65;                  // frames quieter than this (dBFS) get no pitch
  const YIN_THRESHOLD = 0.2;

  function nextPow2(n) { let p = 1; while (p < n) p *= 2; return p; }

  // In-place radix-2 FFT of (re, im). Length is a power of 2.
  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (let len = 2; len <= n; len *= 2) {
      const a = -2 * Math.PI / len, wr = Math.cos(a), wi = Math.sin(a);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) {
          const p = i + k, q = p + len / 2;
          const tr = re[q] * cr - im[q] * ci, ti = re[q] * ci + im[q] * cr;
          re[q] = re[p] - tr; im[q] = im[p] - ti; re[p] += tr; im[p] += ti;
          const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
        }
      }
    }
  }

  // Short-time Fourier transform in dB re full scale: a full-scale sine reads about 0 dB.
  // Frame k is centered at time k * hop / sr. Only the bins up to FMAX are kept.
  function stft(x, sr) {
    const n = nextPow2(Math.round(0.064 * sr)), hop = Math.max(1, Math.round(0.005 * sr));
    const bins = Math.min(n / 2 + 1, Math.floor(FMAX * n / sr) + 2);
    const frames = Math.max(1, Math.ceil(x.length / hop));
    const w = new Float32Array(n);
    let wsum = 0;
    for (let i = 0; i < n; i++) { w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n); wsum += w[i]; }
    const db = new Float32Array(frames * bins), re = new Float64Array(n), im = new Float64Array(n);
    for (let k = 0; k < frames; k++) {
      const start = k * hop - n / 2;
      for (let i = 0; i < n; i++) {
        const j = start + i;
        re[i] = j >= 0 && j < x.length ? x[j] * w[i] : 0;
        im[i] = 0;
      }
      fft(re, im);
      for (let b = 0; b < bins; b++) {
        const mag = 2 * Math.hypot(re[b], im[b]) / wsum;
        db[k * bins + b] = 20 * Math.log10(mag + 1e-12);
      }
    }
    return { db, frames, bins, n, hop, sr, dt: hop / sr, df: sr / n };
  }

  // The dB of a spectrogram at time t and frequency f (nearest frame and bin), or null.
  function stftAt(s, t, f) {
    const k = Math.round(t / s.dt), b = Math.round(f / s.df);
    if (k < 0 || k >= s.frames || b < 0 || b >= s.bins) return null;
    return s.db[k * s.bins + b];
  }

  // Low-pass and decimate x to about 8 kHz, for the pitch search.
  function downsample(x, sr) {
    const d = Math.max(1, Math.floor(sr / 8000));
    if (d === 1) return { y: x, rate: sr };
    const taps = 63, h = new Float64Array(taps), fc = 0.45 / d, m = (taps - 1) / 2;
    let sum = 0;
    for (let i = 0; i < taps; i++) {
      const k = i - m, sinc = k === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * k) / (Math.PI * k);
      h[i] = sinc * (0.54 - 0.46 * Math.cos(2 * Math.PI * i / (taps - 1)));
      sum += h[i];
    }
    const y = new Float32Array(Math.floor(x.length / d));
    for (let o = 0; o < y.length; o++) {
      const c = o * d;
      let acc = 0;
      for (let i = 0; i < taps; i++) { const j = c + i - m; if (j >= 0 && j < x.length) acc += h[i] * x[j]; }
      y[o] = acc / sum;
    }
    return { y, rate: sr / d };
  }

  // Level in dBFS (RMS of a 30 ms window) every 10 ms. Value k is at time k * dt.
  function rms(x, sr) {
    const hop = Math.round(0.01 * sr), half = Math.round(0.015 * sr);
    const count = Math.max(1, Math.ceil(x.length / hop)), out = new Float32Array(count);
    for (let k = 0; k < count; k++) {
      const c = k * hop, a = Math.max(0, c - half), b = Math.min(x.length, c + half);
      let s = 0;
      for (let i = a; i < b; i++) s += x[i] * x[i];
      out[k] = 10 * Math.log10(s / Math.max(1, b - a) + 1e-12);
    }
    return { db: out, dt: hop / sr };
  }

  // Pitch by YIN every 10 ms, from F0_MIN to F0_MAX Hz. Value k is at time k * dt; 0 means no pitch.
  function pitch(x, sr) {
    const low = downsample(x, sr), rate = low.rate;
    const tauMax = Math.ceil(rate / F0_MIN), tauMin = Math.floor(rate / F0_MAX), win = tauMax;
    const hop = 0.01, count = Math.max(1, Math.ceil(x.length / sr / hop));
    // Zero padding, so that the frames at the start and at the end get a pitch too.
    const pad = win + tauMax + 2, y = new Float32Array(low.y.length + 2 * pad);
    y.set(low.y, pad);
    const f0 = new Float32Array(count), d = new Float64Array(tauMax + 2), cm = new Float64Array(tauMax + 2);
    for (let k = 0; k < count; k++) {
      const start = pad + Math.round(k * hop * rate) - Math.round((win + tauMax) / 2);
      let energy = 0;
      for (let j = 0; j < win; j++) energy += y[start + j] * y[start + j];
      if (10 * Math.log10(energy / win + 1e-12) < F0_GATE) continue;
      let run = 0;
      cm[0] = 1;
      for (let tau = 1; tau <= tauMax + 1; tau++) {
        let s = 0;
        for (let j = 0; j < win; j++) { const v = y[start + j] - y[start + j + tau]; s += v * v; }
        d[tau] = s; run += s;
        cm[tau] = run > 0 ? s * tau / run : 1;
      }
      let tau = -1;
      for (let t = Math.max(2, tauMin); t <= tauMax; t++) {
        if (cm[t] < YIN_THRESHOLD) {
          while (t + 1 <= tauMax && cm[t + 1] < cm[t]) t++;
          tau = t;
          break;
        }
      }
      if (tau < 0) continue;
      const a = cm[tau - 1], b = cm[tau], c = cm[tau + 1], den = a - 2 * b + c;
      const shift = den > 0 ? Math.max(-1, Math.min(1, 0.5 * (a - c) / den)) : 0;
      f0[k] = rate / (tau + shift);
    }
    return { f0, dt: hop };
  }

  // The value of a series ({values, dt}) at time t (nearest point), or null.
  function seriesAt(values, dt, t) {
    const k = Math.round(t / dt);
    return k >= 0 && k < values.length ? values[k] : null;
  }

  // The log frequency axis: y = 0 at FMAX (top), y = 1 at FMIN (bottom).
  function freqToY(f) { return 1 - Math.log(f / FMIN) / Math.log(FMAX / FMIN); }
  function yToFreq(y) { return FMIN * Math.pow(FMAX / FMIN, 1 - y); }

  // A box on the spectrogram: from two corners in pixels (x right, y down, in a view of W x H pixels that shows
  // the times start to end) to { t0, t1, f0, f1 }: the time span in seconds and the band in Hz, each in order
  // and inside the view.
  function boxFromPixels(xa, ya, xb, yb, W, H, start, end) {
    const cx = x => Math.max(0, Math.min(W, x)), cy = y => Math.max(0, Math.min(H, y));
    const t = x => start + cx(x) / W * (end - start), f = y => yToFreq(cy(y) / H);
    return { t0: Math.min(t(xa), t(xb)), t1: Math.max(t(xa), t(xb)), f0: Math.min(f(ya), f(yb)), f1: Math.max(f(ya), f(yb)) };
  }

  // The filters of a band f0 to f1 Hz: a list of paths in parallel (their outputs are mixed), each path a list
  // of biquads in series. 'keep' plays only the band: high-pass at f0, then low-pass at f1. 'remove' cuts the
  // band: a low-pass at f0 in one path and a high-pass at f1 in the other. A biquad falls by 12 dB/octave, so
  // FILTER_ORDER of them in series fall by 36 dB/octave. A band edge at the edge of the axis (or above the
  // Nyquist frequency) gets no filter, so a box of the full height has no filter: an empty list.
  const FILTER_ORDER = 3, EDGE = 1.03;
  function bandFilters(f0, f1, mode, sr) {
    const low = f0 > FMIN * EDGE, high = f1 < Math.min(FMAX, sr / 2) / EDGE;
    if (!low && !high) return [];
    const chain = (type, frequency) => Array.from({ length: FILTER_ORDER }, () => ({ type, frequency }));
    if (mode === 'remove') {
      const paths = [];
      if (low) paths.push(chain('lowpass', f0));
      if (high) paths.push(chain('highpass', f1));
      return paths;
    }
    return [[...(low ? chain('highpass', f0) : []), ...(high ? chain('lowpass', f1) : [])]];
  }

  return { FMIN, FMAX, DB_MIN, DB_MAX, F0_MIN, F0_MAX, F0_GATE, FILTER_ORDER, fft, stft, stftAt, rms, pitch,
    downsample, seriesAt, freqToY, yToFreq, boxFromPixels, bandFilters };
})();
if (typeof module !== 'undefined') module.exports = DSP;
