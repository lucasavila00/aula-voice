import { AulaThumbnail, m } from "@beff/aula";

import { studentWave, teacherWave } from "./pair.ts";

export default AulaThumbnail(() =>
  m.VGroup(
    teacherWave({ left: -6, right: 6, bottom: 0.3, top: 3 }),
    studentWave({ left: -6, right: 6, bottom: -3, top: -0.3 }),
  ),
);
