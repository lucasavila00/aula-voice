import { AulaThumbnail, m } from "@beff/aula";

import { columns, stateValues, TILE_ROW, tiles } from "./columns.ts";

export default AulaThumbnail(() =>
  m.VGroup(tiles(TILE_ROW), columns(stateValues, { left: -4, right: 4, bottom: -2.8, top: 1.7 })).moveTo([0, 0]),
);
