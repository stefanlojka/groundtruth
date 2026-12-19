// Runs demo/geo.js on the cases in a JSON file for tests/test_demo_geo.py: converts each point,
// and maps each pixel through each georeference, reporting errors as { error } entries.
import { readFileSync } from "node:fs";
import { georeference, lonLat, pixelSizeM, toLonLat, toMap } from "../../demo/geo.js";

const c = JSON.parse(readFileSync(process.argv[2], "utf8"));
const points = c.points.map(([epsg, x, y]) => lonLat(epsg, x, y));
const references = c.references.map(({ tags, pixel: [col, row] }) => {
  try {
    const reference = georeference(tags);
    if (!reference) return null;
    return {
      epsg: reference.epsg,
      map: toMap(reference, col, row),
      lonLat: toLonLat(reference, col, row),
      pixelSizeM: pixelSizeM(reference, col, row),
    };
  } catch (error) {
    return { error: error.message };
  }
});
process.stdout.write(JSON.stringify({ points, references }));
