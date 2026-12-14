const assert = require('node:assert/strict');
const { probability, champions } = require('../space/math.js');
const matchups = [];
for (let a = 0; a < 4; a++) for (let b = a + 1; b < 4; b++) {
  const matrix = Array.from({length: 6}, (_, i) => Array.from({length: 6}, (_, j) => i === 1 && j === 2 ? 0.8 : 0.5));
  matchups.push({a, b, p: {'1': matrix, '3': matrix, '5': matrix}});
}
const data = {matchups};
assert.equal(probability(data, 0, 1, [1, 2, 0, 0], '1'), 0.8);
assert.ok(Math.abs(probability(data, 1, 0, [1, 2, 0, 0], '1') - 0.2) < 1e-12);
assert.deepEqual(champions(data, [0, 1, 2, 3], [0, 0, 0, 0], '5'), [0.25, 0.25, 0.25, 0.25]);
for (const match of matchups) for (const row of match.p['1']) row.fill(1);
assert.deepEqual(champions(data, [3, 2, 1, 0], [0, 0, 0, 0], '1'), [1, 0, 0, 0]);
// Asymmetric semifinals and finals expose seed-order and side-orientation errors.
const pairProbabilities = [0.8, 0.7, 0.4, 0.3, 0.2, 0.6];
const asymmetric = {
  matchups: matchups.map((match, i) => ({
    ...match,
    p: { '3': Array.from({ length: 6 }, () => Array(6).fill(pairProbabilities[i])) },
  })),
};
const close = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-12, `${actual} != ${expected}`);
const expected = [0.464, 0.052, 0.228, 0.256];
champions(asymmetric, [0, 1, 2, 3], [0, 0, 0, 0], '3').forEach((p, i) => close(p, expected[i]));
champions(asymmetric, [3, 2, 1, 0], [0, 0, 0, 0], '3').forEach((p, i) => close(p, expected[i]));
assert.notDeepEqual(
  champions(asymmetric, [0, 2, 1, 3], [0, 0, 0, 0], '3'),
  champions(asymmetric, [0, 1, 2, 3], [0, 0, 0, 0], '3'),
);

const scenarios = require('../space/scenarios.json');
for (const bo of ['1', '3', '5']) {
  for (const { a, b, p } of scenarios.matchups) {
    for (let left = 0; left < 6; left++) for (let right = 0; right < 6; right++) {
      const lineups = [0, 0, 0, 0];
      lineups[a] = left;
      lineups[b] = right;
      const expected = p[bo][left][right];
      assert.ok(Number.isFinite(expected) && expected >= 0 && expected <= 1);
      close(probability(scenarios, a, b, lineups, bo), expected);
      close(probability(scenarios, b, a, lineups, bo), 1 - expected);
    }
  }
  for (let a = 0; a < 6; a++) for (let b = 0; b < 6; b++)
    for (let c = 0; c < 6; c++) for (let d = 0; d < 6; d++) {
      const distribution = champions(scenarios, [2, 0, 3, 1], [a, b, c, d], bo);
      close(distribution.reduce((sum, p) => sum + p, 0), 1);
      assert.ok(distribution.every((p) => Number.isFinite(p) && p >= 0 && p <= 1));
    }
}

// Exercise the browser's actual export validator without fetching or rendering.
const fs = require('node:fs');
const vm = require('node:vm');
const context = vm.createContext({
  document: {
    getElementById: () => ({ addEventListener() {} }),
    querySelectorAll: () => [],
  },
  fetch: () => new Promise(() => {}),
});
vm.runInContext(fs.readFileSync(require.resolve('../space/app.js'), 'utf8'), context);
const validExport = vm.runInContext('validExport', context);
assert.equal(validExport(scenarios), true);
for (const mutate of [
  (value) => { [value.matchups[0].a, value.matchups[0].b] = [value.matchups[0].b, value.matchups[0].a]; },
  (value) => { value.matchups[1] = structuredClone(value.matchups[0]); },
  (value) => { value.matchups[0].p['3'][1][2] = 1.01; },
  (value) => { value.matchups[0].p['5'][0][0] = NaN; },
  (value) => { value.matchups[0].p['1'][0].pop(); },
  (value) => { delete value.matchups[0].p['3']; },
  (value) => { value.calibration.bins[0].n += 1; },
  (value) => { value.calibration.bins[0].mean = -0.1; },
  (value) => { value.teams[1].name = value.teams[0].name; },
  (value) => { delete value.teams[0].name; },
  (value) => { value.teams[0].name = '  '; },
  (value) => { delete value.teams[0].players; },
  (value) => { delete value.teams[0].alternates; },
  (value) => { delete value.teams[0].alternateTeam; },
  (value) => { value.teams[0].players.pop(); },
  (value) => { value.teams[0].alternates.pop(); },
  (value) => { value.teams[0].players[0] = ''; },
  (value) => { value.teams[0].alternates[0] = '  '; },
  (value) => { value.teams[0].players[0] = null; },
  (value) => { value.teams[0].alternates[0] = value.teams[0].players[0]; },
  (value) => { value.teams[0].players[1] = value.teams[0].players[0]; },
  (value) => { value.teams[0].alternates[1] = value.teams[0].alternates[0]; },
  (value) => { value.teams[1].players[0] = value.teams[0].players[0]; },
  (value) => { value.teams[1].alternates[0] = value.teams[0].players[0]; },
  (value) => { value.teams[1].alternates[0] = value.teams[0].alternates[0]; },
  (value) => { value.teams[0].alternateTeam = '  '; },
  (value) => { value.teams[0].alternateTeam = value.teams[0].name; },
  (value) => { value.teams[0].alternateTeam = value.teams[1].name; },
  (value) => { value.teams[1].alternateTeam = value.teams[0].alternateTeam; },
]) {
  const malformed = structuredClone(scenarios);
  mutate(malformed);
  assert.equal(validExport(malformed), false);
}
const stale = structuredClone(scenarios);
stale.teams = stale.teams.map(({ name }) => ({ name }));
assert.equal(validExport(stale), false);
console.log('portfolio space numerical and export cases passed');
