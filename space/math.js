"use strict";

// The exported matrices are already series probabilities, not map probabilities.
function probability(data, first, second, lineups, bo) {
  const a = Math.min(first, second),
    b = Math.max(first, second);
  const pair = data.matchups.find((item) => item.a === a && item.b === b);
  const p = pair.p[String(bo)][lineups[a]][lineups[b]];
  return first === a ? p : 1 - p;
}

// Fixed semifinals: seed 1 v 2 and seed 3 v 4. Enumerate both semifinal winners.
function champions(data, seeds, lineups, bo) {
  const result = Array(4).fill(0);
  const [a, b, c, d] = seeds;
  const left = probability(data, a, b, lineups, bo);
  const right = probability(data, c, d, lineups, bo);
  for (const [x, px] of [
    [a, left],
    [b, 1 - left],
  ]) {
    for (const [y, py] of [
      [c, right],
      [d, 1 - right],
    ]) {
      const weight = px * py;
      const final = probability(data, x, y, lineups, bo);
      result[x] += weight * final;
      result[y] += weight * (1 - final);
    }
  }
  return result;
}
if (typeof module !== "undefined") module.exports = { probability, champions };
