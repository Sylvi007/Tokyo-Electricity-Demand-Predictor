/*
 * Checks that the web engine (engine.js) gives the same predictions as the Python app.
 * Usage: node parity.js cases.json      (cases.json is written by test_predictor.py)
 */
const fs = require("fs");
const { makeEngine } = require("./engine.js");

const D = JSON.parse(fs.readFileSync(__dirname + "/data.json"));
const M = JSON.parse(fs.readFileSync(__dirname + "/model_trees.json"));
const cases = JSON.parse(fs.readFileSync(process.argv[2]));
const E = makeEngine(D, M);

let worst = 0, failures = 0;
for (const c of cases) {
  try {
    const r = E.predict(c.day, c.weather);
    if (c.error) { failures++; console.log("expected an error for", c.day, c.weather); continue; }
    r.hourly.forEach((h, i) => { worst = Math.max(worst, Math.abs(h.predicted - c.predicted[i])); });
    if (r.grid_status !== c.grid_status || r.warnings.length !== c.warnings) { failures++; console.log("mismatch", c.day); }
  } catch (e) {
    if (!c.error || e.message !== c.error) { failures++; console.log("error mismatch", c.day, e.message, "|", c.error); }
  }
}
const check = E.selfCheck();
console.log(JSON.stringify({ cases: cases.length, worst_gw_difference: worst, failures, self_check: check }));
process.exit(failures === 0 && worst < 1e-6 && check.ok ? 0 : 1);
