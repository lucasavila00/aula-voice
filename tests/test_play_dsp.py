"""The math of the play page (src/aula_voice/play_dsp.js), run in Node on synthetic sines."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from aula_voice import play

DSP = Path(play.__file__).parent / "play_dsp.js"

SCRIPT = r"""
const DSP = require(process.argv[1]);
const sine = (f, sr, sec, a) => Float32Array.from({ length: Math.round(sr * sec) }, (_, i) => a * Math.sin(2 * Math.PI * f * i / sr));
const median = v => { const s = [...v].sort((a, b) => a - b); return s.length ? s[s.length >> 1] : null; };
const out = { pitch: [], stft: [], rms: null, silence: null };
for (const sr of [16000, 24000, 44100]) for (const f of [40, 100, 220]) {
  const p = DSP.pitch(sine(f, sr, 1, 0.3), sr), voiced = [...p.f0].filter(x => x > 0);
  out.pitch.push({ sr, f, median: median(voiced), share: voiced.length / p.f0.length,
    worst: Math.max(...voiced.map(x => Math.abs(x - f))) });
}
for (const [sr, f] of [[24000, 1000], [44100, 100], [24000, 5000]]) {
  const s = DSP.stft(sine(f, sr, 1, 0.5), sr), k = Math.floor(s.frames / 2);
  let best = 0;
  for (let b = 0; b < s.bins; b++) if (s.db[k * s.bins + b] > s.db[k * s.bins + best]) best = b;
  out.stft.push({ sr, f, peak: best * s.df, db: s.db[k * s.bins + best], df: s.df, top: (s.bins - 1) * s.df });
}
{ // a quiet low tail: 45 Hz at -40 dBFS
  const p = DSP.pitch(sine(45, 24000, 0.5, 0.01), 24000), voiced = [...p.f0].filter(x => x > 0);
  out.quiet = { median: median(voiced), share: voiced.length / p.f0.length };
}
out.rms = DSP.rms(sine(100, 24000, 1, 1), 24000).db[50];
out.silence = [...DSP.pitch(new Float32Array(24000), 24000).f0].filter(x => x > 0).length;
out.axis = [DSP.freqToY(DSP.FMIN), DSP.freqToY(DSP.FMAX), DSP.yToFreq(DSP.freqToY(440))];
out.consts = [DSP.DB_MIN, DSP.DB_MAX, DSP.F0_MIN, DSP.F0_MAX];
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def result():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    run = subprocess.run([node, "-e", SCRIPT, str(DSP)], capture_output=True, text=True, check=True)
    return json.loads(run.stdout)


def test_pitch_of_a_sine_within_3_hz_down_to_40_hz(result):
    for r in result["pitch"]:
        assert r["median"] == pytest.approx(r["f"], abs=3), r
        assert r["worst"] < 3, r
        assert r["share"] > 0.9, r


def test_pitch_of_a_quiet_low_tail(result):
    assert result["quiet"]["median"] == pytest.approx(45, abs=3)
    assert result["quiet"]["share"] > 0.8


def test_silence_has_no_pitch(result):
    assert result["silence"] == 0


def test_stft_peak_at_the_sine_and_level_in_dbfs(result):
    for r in result["stft"]:
        assert abs(r["peak"] - r["f"]) <= r["df"], r
        assert r["db"] == pytest.approx(-6.0, abs=1.5), r  # amplitude 0.5 is -6 dB re full scale
        assert r["top"] >= 12000 or r["top"] >= r["sr"] / 2 - r["df"], r


def test_rms_of_a_full_scale_sine_is_minus_3_db(result):
    assert result["rms"] == pytest.approx(-3.01, abs=0.1)


def test_frequency_axis(result):
    bottom, top, back = result["axis"]
    assert bottom == pytest.approx(1)
    assert top == pytest.approx(0)
    assert back == pytest.approx(440)


def test_page_text_uses_the_scales_of_the_js(result):
    assert result["consts"] == [play.DB_MIN, play.DB_MAX, play.F0_MIN, play.F0_MAX]


def test_the_page_inlines_the_js(tmp_path):
    text = play.page(tmp_path)
    assert "const DSP = " in text
    assert re.search(r"function pitch\(x, sr\)", text)
    assert "decodeAudioData" in text
