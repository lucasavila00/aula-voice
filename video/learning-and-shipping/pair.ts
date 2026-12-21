import { type Box, TEACHER, WAVE } from "../shared/look.ts";
import { kokoro, student, wave } from "../shared/speech.ts";

/** The frames of the sentence that the pictures show. After them both waves are silent. */
export const SHOWN = 184;
export const TOP: Box = { left: -6.2, right: 6.2, bottom: 0.7, top: 2.0 };
export const LOW: Box = { left: -6.2, right: 6.2, bottom: -1.6, top: -0.3 };
export const teacherWave = (box: Box, total = SHOWN) => wave(kokoro.peak, box, TEACHER, total);
export const studentWave = (box: Box, total = SHOWN) => wave(student.peak, box, WAVE, total);
