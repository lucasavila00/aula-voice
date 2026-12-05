import { defineChapter, m, say, show } from "@beff/aula";

import {
  BG,
  type Box,
  DIM,
  ENERGY,
  FAINT,
  INK,
  PITCH,
  VOICE,
  WAVE,
  energyCurve,
  frameX,
  frames,
  paragraph,
  pitchCurve,
  sample,
  voicingBar,
  waveShape,
} from "./kit.ts";

const plain = sample("main-plain");
const N = frames(plain);

/** The head, a schematic box: input end, eight blocks, output end. */
const HEAD: Box = { left: -2.6, right: 0.2, bottom: -1.25, top: 1.25 };
const INPUT_END = 0.4;
const OUTPUT_END = 0.7;
const BLOCKS = 8;

/** The three curves of main-plain, each in its own plot, on the left. */
const PITCH_BOX: Box = { left: -6.6, right: -3.5, bottom: 0.7, top: 1.5 };
const VOICE_BOX: Box = { left: -6.6, right: -3.5, bottom: -0.45, top: -0.1 };
const ENERGY_BOX: Box = { left: -6.6, right: -3.5, bottom: -1.9, top: -1.15 };

/** The axis of the wave, on the right: the wave of main-plain is drawn in it. */
const AXIS: Box = { left: 2.1, right: 6.9, bottom: -1.1, top: 1.1 };
const FRAME_W = (AXIS.right - AXIS.left) / N;

/** The enlarged strip: the first ZOOM_FRAMES frames of the axis. */
const ZOOM_START = 0;
const ZOOM_FRAMES = 10;
const STRIP: Box = { left: 0.9, right: 6.9, bottom: -3.55, top: -1.65 };
const STRIP_PER_FRAME = (STRIP.right - STRIP.left) / ZOOM_FRAMES;
const STRIP_MID = -2.4;

const frac = (x: number) => x - Math.floor(x);
const noise = (j: number, k: number) => frac(Math.sin(j * 12.9898 + k * 78.233) * 43758.5453);

const point = (x: number, y: number): m.Point => [x, y];

/** A sine wave from x0 to x1 around the height y, `cycles` times. */
function sinePoints(x0: number, x1: number, y: number, amp: number, cycles: number, phase = 0, n = 120): m.Point[] {
  const out: m.Point[] = [];
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    out.push(point(x0 + (x1 - x0) * t, y + amp * Math.sin(2 * Math.PI * cycles * t + phase)));
  }
  return out;
}

/** The window of a piece: 0 at its ends, 1 in the middle. */
const hann = (u: number) => (0.5 * (1 + Math.cos(Math.PI * u))) ** 1.5;

/** One piece of wave: a sine with a soft window, `halfWidth` each side of `cx`. Points outside `clip` are cut. */
function piece(
  cx: number,
  halfWidth: number,
  y: number,
  amp: number,
  cycles: number,
  phase: number,
  clip: [number, number] | null,
  n: number,
  color: m.Color,
  width: number,
  opacity: number,
): m.Mobject {
  const points: m.Point[] = [];
  for (let i = 0; i <= n; i++) {
    const u = -1 + (2 * i) / n;
    const x = cx + halfWidth * u;
    if (clip !== null && (x < clip[0] || x > clip[1])) continue;
    if (hann(u) < 0.02) continue;
    points.push(point(x, y + amp * hann(u) * Math.sin(Math.PI * cycles * u + phase)));
  }
  return m.Polyline(...points).setStroke(color, { width, opacity });
}

const BIG_CENTER = HEAD.right + 0.92;
const COPY_HEIGHTS = [0.95, 0.5, -0.5, -0.95];
const COPY_SPEEDS = [1.5, 2, 4.5, 6];
const COPY_OPACITY = [0.35, 0.7, 0.7, 0.35];

/** The soft edges of a piece, as a faint tile behind its wave: the window drawn around the middle line of the piece. */
function tile(cx: number, halfWidth: number, y: number, amp: number, clip: [number, number], color: m.Color): m.Mobject {
  const upper: m.Point[] = [];
  const lower: m.Point[] = [];
  const n = 40;
  for (let i = 0; i <= n; i++) {
    const u = -1 + (2 * i) / n;
    const x = cx + halfWidth * u;
    if (x < clip[0] || x > clip[1]) continue;
    upper.push(point(x, y + amp * hann(u)));
    lower.push(point(x, y - amp * hann(u)));
  }
  return m.Polygon(...upper, ...lower.reverse()).setStroke(color, { width: 0, opacity: 0 }).setFill(color, { opacity: 0.12 });
}

/** The look of the grey parts of the head. */
const part = (x0: number, x1: number): m.Mobject =>
  m
    .Rectangle({ width: x1 - x0, height: HEAD.top - HEAD.bottom })
    .setStroke(DIM, { width: 2, opacity: 1 })
    .setFill(FAINT, { opacity: 0.5 })
    .moveTo([(x0 + x1) / 2, (HEAD.top + HEAD.bottom) / 2]);

const label = (text: string, color: m.Color, fontSize = 20): m.Mobject => m.Text(text, { fontSize, color });

const arrow = (from: m.Point, to: m.Point): m.Mobject => m.Arrow(from, to, { buff: 0, color: DIM, strokeWidth: 3 });

/** The amplitude (height) of the band piece of frame `j`: schematic, it follows the peak of the wave. */
const bandAmp = (j: number) => 0.9 * (AXIS.top - AXIS.bottom) * 0.5 * Math.min(plain.peak[j]! * 2, 1) * (0.85 + 0.3 * noise(j, 1));

/** The band piece of frame `j`: four frames wide on the axis, a step higher than its neighbour in a cycle of four. */
const bandPiece = (j: number): m.Mobject =>
  piece(
    frameX(AXIS, N, j + 0.5),
    2 * FRAME_W,
    (((j % 4) - 1.5) * 0.1),
    Math.max(bandAmp(j), 0.04),
    2 + noise(j, 2),
    noise(j, 3) * 2 * Math.PI,
    null,
    14,
    DIM,
    1,
    0.85,
  );

/** The enlarged piece of frame `j`, clipped to the strip. */
const stripX = (frame: number) => STRIP.left + STRIP_PER_FRAME * (frame - ZOOM_START);
const stripAmp = (j: number) => 0.24 + 0.08 * noise(j, 4);
const stripCycles = (j: number) => 2 + 0.6 * noise(j, 5);
const stripPhase = (j: number) => 2 * Math.PI * noise(j, 6);
const stripPiece = (j: number): m.Mobject | null => {
  const clip: [number, number] = [STRIP.left, STRIP.right];
  const cx = stripX(j + 0.5);
  const lane = ((j % 4) - 1.5) * 0.3;
  const inside = [cx - 2 * STRIP_PER_FRAME, cx + 2 * STRIP_PER_FRAME].some((x) => x > clip[0] && x < clip[1]) || (cx > clip[0] && cx < clip[1]);
  if (!inside) return null;
  const color = DIM;
  return m.VGroup(
    tile(cx, 2 * STRIP_PER_FRAME, STRIP_MID + lane, stripAmp(j), clip, color),
    piece(cx, 2 * STRIP_PER_FRAME, STRIP_MID + lane, stripAmp(j), stripCycles(j), stripPhase(j), clip, 60, color, 2.5, 1),
  );
};
const STRIP_PIECES = (() => {
  const out: number[] = [];
  for (let j = Math.max(0, ZOOM_START - 4); j <= ZOOM_START + ZOOM_FRAMES + 3; j++) if (stripPiece(j) !== null) out.push(j);
  return out;
})();

/** The sum of the enlarged pieces: a thin green line under them. */
function stripSum(): m.Mobject {
  const points: m.Point[] = [];
  const steps = 240;
  for (let i = 0; i <= steps; i++) {
    const x = STRIP.left + ((STRIP.right - STRIP.left) * i) / steps;
    let y = 0;
    for (const j of STRIP_PIECES) {
      const cx = stripX(j + 0.5);
      const u = (x - cx) / (2 * STRIP_PER_FRAME);
      if (u < -1 || u > 1) continue;
      y += stripAmp(j) * hann(u) * Math.sin(Math.PI * stripCycles(j) * u + stripPhase(j));
    }
    points.push(point(x, STRIP.bottom + 0.28 + y * 0.35));
  }
  return m.Polyline(...points).setStroke(WAVE, { width: 3, opacity: 1 });
}


export default defineChapter({
  heading: "The head",
  metaphor:
    "a roof laid with overlapping tiles: a state and three curves go in on the left, and each frame lays one tile on the right. The tiles overlap, and together they make the wave.",
  rows: () => {
    let headBox: m.Mobject;
    let headLabel: m.Mobject;
    let stateBlock: m.Mobject;
    let stateLabel: m.Mobject;
    let stateArrow: m.Mobject;
    let curves: m.Mobject;
    let curveArrows: m.Mobject;
    let sine: m.Mobject;
    let copies: m.Mobject[];
    let count: m.Mobject;
    let axis: m.Mobject;
    let firstPiece: m.Mobject;
    let guide: m.Mobject;
    let bracket: m.Mobject;
    let connectors: m.Mobject;
    let strip: m.Mobject;
    let stripPieces: m.Mobject[];
    let sumLine: m.Mobject;
    let band: m.Mobject;
    let cover: m.Mobject;

    return [
    paragraph`The head takes the state of frame transformer B and the three values, and it gives the wave.`({
      sources: [
        "01-how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../docs/model.md",
      ],
    }),
    say`The head is the part that makes the wave.`,
    show`A plain grey box with the text "head" appears at the left of the middle of the picture. It is a schematic block, with nothing else on screen.``25%`((s) => {
        headBox = part(HEAD.left, HEAD.right);
        headLabel = label("head", INK, 24).moveTo([(HEAD.left + HEAD.right) / 2, 0]);
        s.play(m.FadeIn(headBox), m.FadeIn(headLabel));
    }),
    say`It gets the state of frame transformer B, the one just before the head.`,
    show`A small grey block "state of B" appears on the left of the head box, with space under it for the three curves, and an arrow goes from it into the head box.``25%`((s) => {
        stateBlock = m
          .Rectangle({ width: 2.0, height: 0.55 })
          .setStroke(DIM, { width: 2, opacity: 1 })
          .setFill(FAINT, { opacity: 0.5 })
          .moveTo([-5.55, 2.5]);
        stateLabel = label("state of B", INK, 20).moveTo([-5.55, 2.5]);
        stateArrow = arrow([-4.55, 2.5], [HEAD.left - 0.02, 1.0]);
        s.play(m.FadeIn(stateBlock), m.FadeIn(stateLabel));
        s.play(m.Create(stateArrow));
    }),
    say`It also gets a pitch, a voicing and an energy for every frame.`,
    show`The three curves of main-plain fade in from the left and stack on the left under the state block, on one time axis: the amber pitch curve, the teal voicing bar and the blue energy curve, each with its one word name. An arrow goes from each into the head box.``25%`((s) => {
        const names = [
          label("pitch", PITCH, 20).moveTo([PITCH_BOX.left + 0.3, PITCH_BOX.top + 0.3]),
          label("voicing", VOICE, 20).moveTo([VOICE_BOX.left + 0.4, VOICE_BOX.top + 0.3]),
          label("energy", ENERGY, 20).moveTo([ENERGY_BOX.left + 0.4, ENERGY_BOX.top + 0.3]),
        ];
        curves = m.VGroup(
          pitchCurve(plain.hz, PITCH_BOX, N),
          voicingBar(plain.voiced, VOICE_BOX, N),
          energyCurve(plain.energy, ENERGY_BOX, N),
          ...names,
        );
        curveArrows = m.VGroup(
          arrow([PITCH_BOX.right + 0.05, 1.1], [HEAD.left - 0.02, 0.5]),
          arrow([VOICE_BOX.right + 0.05, -0.28], [HEAD.left - 0.02, 0.0]),
          arrow([ENERGY_BOX.right + 0.05, -1.5], [HEAD.left - 0.02, -0.5]),
        );
        s.play(m.FadeIn(curves, { shift: m.RIGHT }));
        s.play(m.Create(curveArrows));
    }),

    paragraph`For each frame, the head gives a magnitude and a phase for each of 601 sine waves, its frequencies.`({
      sources: [
        "01-how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
        "../docs/model.md",
      ],
    }),
    say`Inside, the head has eight blocks. They turn those inputs into numbers.`,
    show`The head box splits into three parts: a small input end where the arrows go in, a row of eight thin blocks, and a small output end on the right. The arrows stay.``25%`((s) => {
        const x0 = HEAD.left;
        const blockLeft = x0 + INPUT_END + 0.05;
        const blockPitch = (HEAD.right - OUTPUT_END - 0.05 - blockLeft) / BLOCKS;
        const parts = m.VGroup(
          part(x0, x0 + INPUT_END),
          ...Array.from({ length: BLOCKS }, (_, i) => part(blockLeft + blockPitch * i + 0.015, blockLeft + blockPitch * (i + 1) - 0.015)),
          part(HEAD.right - OUTPUT_END, HEAD.right),
        );
        s.play(m.Transform(headBox, parts), headLabel.animate.moveTo([(HEAD.left + HEAD.right) / 2, HEAD.top + 0.3]));
    }),
    say`It holds about three point eight million parameters.`,
    say`A sine wave is a smooth wave that repeats.`,
    show`A thick dashed grey sine wave comes out of the right edge of the head box, the output end of the head. It is a schematic drawing and not data.``25%`((s) => {
        sine = m.DashedVMobject(m.Polyline(...sinePoints(HEAD.right, HEAD.right + 1.6, 0, 0.4, 3)).setStroke(DIM, { width: 4, opacity: 1 }), {
          numDashes: 30,
          dashedRatio: 0.6,
        });
        s.play(m.Create(sine));
    }),
    say`For each frame, the head gives six hundred and one of them, from slow to fast. Their speeds are the frequencies.`,
    show`A few faint dashed grey copies of the sine, of other speeds, appear stacked behind it, the top and bottom copies the faintest, and the text "601 frequencies" is written beside the stack.``25%`((s) => {
        copies = COPY_HEIGHTS.map((y, i) =>
          m.DashedVMobject(m.Polyline(...sinePoints(HEAD.right, HEAD.right + 1.6, y, 0.15, COPY_SPEEDS[i]!)).setStroke(DIM, { width: 3, opacity: COPY_OPACITY[i]! }), {
            numDashes: 30,
            dashedRatio: 0.6,
          }),
        );
        count = label("601 frequencies", INK, 20).moveTo([HEAD.right + 0.8, HEAD.top + 0.3]);
        s.play(m.FadeIn(...copies, { shift: [-0.4, 0] }), m.FadeIn(count));
    }),
    say`Each one has a magnitude. It says how strong the sine is.`,
    show`The dashed sine wave grows taller, around its middle line.``25%`((s) => {
        s.play(sine.animate.stretch(1.7, 1));
    }),
    say`Each one has a phase. It says where its cycle starts.`,
    show`The dashed sine wave changes its phase: the wave slides along inside its place, with its left end still at the head, and keeps its height.``25%`((s) => {
        s.play(
          m.Transform(
            sine,
            m.DashedVMobject(
              m.Polyline(...sinePoints(HEAD.right, HEAD.right + 1.6, 0, 0.4 * 1.7, 3, Math.PI * 0.6)).setStroke(DIM, { width: 4, opacity: 1 }),
              { numDashes: 30, dashedRatio: 0.6 },
            ),
          ),
        );
    }),

    paragraph`An inverse STFT adds the sines of each frame into one piece of wave, and the overlapping pieces add up to the wave, with no random part added.`({
      sources: [
        "01-how-speech-is-made/notes.md",
        "../src/aula_voice/model.py",
        "../src/aula_voice/config.py",
        "../docs/model.md",
      ],
    }),
    say`At its end, the head runs an inverse short-time Fourier transform, or inverse STFT.`,
    show`To the right of the head box, the axis of the wave appears: a faint ruler over the whole axis, with no tick for each frame.``25%`((s) => {
        const axisLine = m.Line([AXIS.left, 0], [AXIS.right, 0]).setStroke(FAINT, { width: 2, opacity: 1 });
        const ruler = m.VGroup(
          ...Array.from({ length: Math.floor(N / 20) + 1 }, (_, i) =>
            m.Line([frameX(AXIS, N, i * 20), -0.07], [frameX(AXIS, N, i * 20), 0.07]).setStroke(FAINT, { width: 2, opacity: 1 }),
          ),
        );
        axis = m.VGroup(axisLine, ruler);
        s.play(m.FadeIn(axis));
    }),
    say`For each frame, it adds the sines up into one piece of wave.`,
    show`The addition happens at the output end of the head: the faint sines slide onto the dashed one there and add up into a single solid grey piece of wave with fading edges, which are the window. The piece is held next to the head. Then a grey arrow is drawn from the output end of the head to the first frame of the axis, and the piece slides along it, centred on that first frame. The arrow fades when the piece has arrived. It is a schematic piece, not data.``100%`((s) => {
        guide = arrow([HEAD.right + 0.05, 0], [AXIS.left - 0.05, 0]);
        const bigPiece = piece(BIG_CENTER, 0.8, 0, 0.8, 3.5, 0, null, 120, DIM, 3, 1);
        firstPiece = m.VGroup(sine, ...copies);
        s.play(...copies.map((c, i) => c.animate.shift([0, -COPY_HEIGHTS[i]!])), m.FadeOut(count), { runTime: 0.8 });
        s.play(m.Transform(firstPiece, bigPiece), { runTime: 1.2 });
        s.wait(1.5);
        s.play(m.Create(guide), { runTime: 0.5 });
        s.play(firstPiece.animate.shift([frameX(AXIS, N, 0.5) - BIG_CENTER, 0]), { runTime: 1.2 });
        s.play(m.FadeOut(guide), { runTime: 0.4 });
    }),
    say`The head has no noise input, so it adds no random part.`,
    say`Each piece is four frames long, and the next starts one frame later. They overlap, like roof tiles. Here is an enlarged stretch of the axis. The pieces are schematic.`,
    show`The piece on the axis shrinks to its real width, four frames, and is a thin sliver. A bracket over the first ten frames of the axis, where the sliver is, opens into an enlarged strip of that stretch: a schematic zoom, with a tick for each frame, drawn only inside the strip. The sliver is copied into the strip, enlarged, and the copy slides one frame to the right. Each new piece comes from the first one in the same way, thin and solid, a little different in height and phase, and each one a step higher than the one before in a cycle of four steps, like roof tiles, so that the overlap can be read. The pieces at both ends of the strip are clipped (the first piece begins before the first frame), so that up to four pieces overlap in each place.``75%`((s) => {
        const x0 = frameX(AXIS, N, ZOOM_START);
        const x1 = frameX(AXIS, N, ZOOM_START + ZOOM_FRAMES);
        bracket = m.Polyline([x0, 0.15], [x0, 0.3], [x1, 0.3], [x1, 0.15]).setStroke(DIM, { width: 2, opacity: 1 });
        connectors = m.VGroup(
          m.Line([x0, 0.0], [STRIP.left, STRIP.top]).setStroke(FAINT, { width: 2, opacity: 1 }),
          m.Line([x1, 0.0], [STRIP.right, STRIP.top]).setStroke(FAINT, { width: 2, opacity: 1 }),
        );
        const ticks = m.VGroup(
          ...Array.from({ length: ZOOM_FRAMES + 1 }, (_, i) =>
            m.Line([STRIP.left + STRIP_PER_FRAME * i, STRIP.top], [STRIP.left + STRIP_PER_FRAME * i, STRIP.top - 0.12]).setStroke(DIM, { width: 2, opacity: 1 }),
          ),
        );
        const stripLine = m.Line([STRIP.left, STRIP.top], [STRIP.right, STRIP.top]).setStroke(FAINT, { width: 2, opacity: 1 });
        strip = m.VGroup(stripLine, ticks);
        s.play(m.Transform(firstPiece, bandPiece(0)), { runTime: 1 });
        s.play(m.Create(bracket));
        s.play(m.Create(connectors), m.FadeIn(strip));
        const middle = STRIP_PIECES[0]!;
        const seed = firstPiece.copy();
        stripPieces = [];
        const first = stripPiece(middle)!;
        s.add(seed);
        s.play(m.Transform(seed, first));
        stripPieces.push(seed);
        const rest = STRIP_PIECES.filter((j) => j !== middle);
        const copiesOfFirst = rest.map(() => seed.copy());
        s.add(...copiesOfFirst);
        s.play(
          m.LaggedStart(...rest.map((j, i) => m.Transform(copiesOfFirst[i]!, stripPiece(j)!)), { lagRatio: 0.3 }),
          { runTime: 3 },
        );
        stripPieces.push(...copiesOfFirst);
    }),
    say`The green line is their sum.`,
    show`A thin green line is drawn under the overlapping pieces, left to right across the strip. It is the sum of the pieces.``25%`((s) => {
        sumLine = stripSum();
        s.play(m.Create(sumLine));
    }),
    say`There is one piece for each frame. Their height is schematic.`,
    show`The zoom closes. The row of pieces runs across the whole axis of the wave as a dense band, each piece still four frames wide. Only the height of a piece is schematic.``25%`((s) => {
        band = m.VGroup(firstPiece, ...Array.from({ length: N - 1 }, (_, i) => bandPiece(i + 1)));
        const target = bracket.getCenter();
        s.play(
          m.FadeOut(m.VGroup(...stripPieces), sumLine, strip, connectors, bracket, { targetPosition: target, scale: 0.1 }),
          m.LaggedStart(...band.submobjects.slice(1).map((p) => m.FadeIn(p)), { lagRatio: 0.02 }),
        );
    }),
    say`The pieces add up to the wave.`,
    show`The dense band collapses into the green outline of the wave of main-plain: the outline is the sum of the pieces, drawn from left to right as the band passes. Then no piece is left.``100%`((s) => {
        const wave = waveShape(plain.peak, AXIS, N);
        cover = m
          .Rectangle({ width: AXIS.right - AXIS.left + 0.4, height: AXIS.top - AXIS.bottom + 0.8 })
          .setStroke(BG, { width: 0 })
          .setFill(BG, { opacity: 1 })
          .moveTo([(AXIS.left + AXIS.right) / 2 + 0.0, 0]);
        wave.setZIndex(1);
        cover.setZIndex(3);
        band.setZIndex(5);
        axis.setZIndex(4);
        s.add(wave, cover);
        const chunks = 20;
        const per = Math.ceil(N / chunks);
        const groups = Array.from({ length: chunks }, (_, c) => m.VGroup(...band.submobjects.slice(c * per, (c + 1) * per)));
        s.play(
          m.LaggedStart(...groups.map((g) => g.animate.stretch(0.02, 1).setOpacity(0)), { lagRatio: 0.5 }),
          cover.animate({ rateFunc: m.linear }).shift([AXIS.right - AXIS.left + 0.5, 0]),
        );
        s.remove(band, cover);
    }),
    ];
  },
});
