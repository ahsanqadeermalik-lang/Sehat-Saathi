// node tests/parity.js  -> replays the Python dialogues with the JS engine and compares every step
const fs = require('fs'), path = require('path');
const E = require('../app/static/engine.js');
E.init(JSON.parse(fs.readFileSync(path.join(__dirname, '../app/static/model.json'), 'utf8')));
const cases = JSON.parse(fs.readFileSync(path.join(__dirname, 'parity_cases.json'), 'utf8'));
let bad = 0, qdiff = 0;
cases.forEach((c, n) => {
  let r = E.step(null, { text: c.text }), got = [], g = 0;
  while ((r.type === 'question' || r.type === 'safety') && g++ < 30) {
    got.push([r.type, r.symptom || null]);
    if (r.type === 'safety') { r = E.step(r.state, { safety: 'no' }); continue; }
    r = E.step(r.state, { answer: { symptom: r.symptom, value: c.truth.includes(r.symptom) ? 'yes' : 'no' } });
  }
  const preds = r.predictions || [];
  got.push([r.type, preds.map(p => p.label), preds.map(p => p.confidence), r.state.present]);
  const a = JSON.stringify(c.trace.slice(0, -1).map(x => [x[0], x[1]])), b = JSON.stringify(got.slice(0, -1));
  const last = c.trace[c.trace.length - 1], gl = got[got.length - 1];
  const sameFinal = last[0] === gl[0] && JSON.stringify(last[1].slice(0, 2)) === JSON.stringify(gl[1].slice(0, 2)) && JSON.stringify(last[3]) === JSON.stringify(gl[3]) &&
    last[2].slice(0, 2).every((x, i) => Math.abs(x - gl[2][i]) < 0.0015);
  if (a !== b) qdiff++;
  if (a !== b || !sameFinal) { bad++; if (bad <= 4) console.log('MISMATCH', n, c.text, '\n py', a, JSON.stringify(last), '\n js', b, JSON.stringify(gl)); }
});
console.log(`parity: ${cases.length - bad}/${cases.length} dialogues identical (same questions in the same order, same top-2 diseases and probabilities) (question order differences: ${qdiff})`);
process.exit(bad ? 1 : 0);
