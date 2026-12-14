"use strict";

const $ = (id) => document.getElementById(id);
const pct = (n) => `${(n * 100).toFixed(1)}%`;
const state = {
  teams: [0, 1],
  lineups: [0, 0, 0, 0],
  seeds: [0, 1, 2, 3],
  bo: "3",
  bin: 0,
};
let data;

function option(value, label) {
  const node = document.createElement("option");
  node.value = value;
  node.textContent = label;
  return node;
}
function teamOptions(select, selected) {
  if (!select.options.length)
    select.replaceChildren(
      ...data.teams.map((team, i) => option(i, team.name)),
    );
  select.value = String(selected);
}
const roles = ["Top", "Jungle", "Mid", "Bot", "Support"];
function renderMatch() {
  const [a, b] = state.teams;
  teamOptions($("team-a"), a);
  teamOptions($("team-b"), b);
  const p = probability(data, a, b, state.lineups, state.bo);
  $("name-a").textContent = data.teams[a].name;
  $("name-b").textContent = data.teams[b].name;
  $("prob-a").textContent = pct(p);
  $("prob-b").textContent = pct(1 - p);
  $("result-format").textContent = `Best of ${state.bo}`;
  $("split-a").style.width = `${p * 100}%`;
  $("split-b").style.width = `${(1 - p) * 100}%`;
  $("split").setAttribute(
    "aria-label",
    `${data.teams[a].name} ${pct(p)}, ${data.teams[b].name} ${pct(1 - p)} chance to win the series`,
  );
}
function renderLineups() {
  const container = $("lineups");
  data.teams.forEach((team, i) => {
    let card = container.children[i];
    if (!card) {
      card = document.createElement("div");
      card.className = "lineup-card";
      const title = document.createElement("div");
      title.className = "lineup-title";
      const name = document.createElement("h4");
      name.textContent = team.name;
      const tag = document.createElement("span");
      title.append(name, tag);
      const label = document.createElement("label");
      label.textContent = `Lineup for ${team.name}`;
      const select = document.createElement("select");
      select.append(option(0, "Last recorded five"));
      roles.forEach((role, j) =>
        select.append(
          option(j + 1, `${role}: ${team.players[j]} → ${team.alternates[j]}`),
        ),
      );
      select.addEventListener("change", () => {
        state.lineups[i] = Number(select.value);
        render();
      });
      label.append(select);
      // Keep the control visible while retaining its explicit accessible label.
      label.className = "lineup-select";
      const players = document.createElement("div");
      players.className = "players";
      roles.forEach(() => {
        const player = document.createElement("div");
        const role = document.createElement("span");
        const handle = document.createElement("strong");
        player.append(role, handle);
        players.append(player);
      });
      const guest = document.createElement("p");
      guest.className = "guest-note";
      card.append(title, label, players, guest);
      container.append(card);
    }
    card.querySelector(".lineup-title span").textContent =
      state.teams[0] === i
        ? "Left side"
        : state.teams[1] === i
          ? "Right side"
          : "Bracket";
    card.querySelector("select").value = String(state.lineups[i]);
    card.querySelectorAll(".players > div").forEach((player, index) => {
      const changed = state.lineups[i] === index + 1;
      player.classList.toggle("subbed", changed);
      player.firstElementChild.textContent = roles[index];
      player.lastElementChild.textContent = changed
        ? `${team.alternates[index]} (guest)`
        : team.players[index];
    });
    const selected = state.lineups[i] - 1;
    card.querySelector(".guest-note").textContent =
      selected < 0
        ? "Recorded five before 8 Sep 2026"
        : `Hypothetical guest: ${team.alternates[selected]} from ${team.alternateTeam}. Not a signed substitution.`;
  });
}
function renderBracket() {
  const seeds = $("seeds");
  state.seeds.forEach((team, i) => {
    if (seeds.children[i]) {
      seeds.children[i].querySelector("select").value = String(team);
      return;
    }
    const label = document.createElement("label");
    label.textContent = `Seed ${i + 1}`;
    const select = document.createElement("select");
    teamOptions(select, team);
    select.addEventListener("change", () => {
      const next = Number(select.value);
      const other = state.seeds.indexOf(next);
      [state.seeds[i], state.seeds[other]] = [
        state.seeds[other],
        state.seeds[i],
      ];
      renderBracket();
    });
    label.append(select);
    seeds.append(label);
  });
  const values = champions(data, state.seeds, state.lineups, state.bo);
  const list = $("champion-list");
  list.replaceChildren();
  [...values.keys()]
    .sort((a, b) => values[b] - values[a] || a - b)
    .forEach((i) => {
      const row = document.createElement("div");
      row.className = "champion-row";
      const header = document.createElement("div");
      const name = document.createElement("span");
      name.textContent = data.teams[i].name;
      const value = document.createElement("strong");
      value.textContent = pct(values[i]);
      header.append(name, value);
      const track = document.createElement("div");
      track.className = "champion-track";
      const bar = document.createElement("span");
      bar.style.width = `${values[i] * 100}%`;
      track.append(bar);
      row.append(header, track);
      list.append(row);
    });
}
function render() {
  renderMatch();
  renderLineups();
  renderBracket();
}
function renderCalibration() {
  const c = data.calibration;
  const chart = $("chart");
  c.bins.forEach((bin, i) => {
    if (chart.children[i]) {
      chart.children[i].classList.toggle("selected", i === state.bin);
      chart.children[i].setAttribute("aria-pressed", String(i === state.bin));
      return;
    }
    const button = document.createElement("button");
    button.type = "button";
    button.className = "bin" + (i === state.bin ? " selected" : "");
    button.setAttribute("aria-pressed", String(i === state.bin));
    button.setAttribute(
      "aria-label",
      `${pct(bin.lower)} to ${pct(bin.upper)} favorite forecast; ${bin.n.toLocaleString()} series; mean predicted ${pct(bin.mean)}; observed favorite wins ${pct(bin.observed)}`,
    );
    const bars = document.createElement("span");
    bars.className = "bin-bars";
    const predicted = document.createElement("span");
    predicted.className = "predicted";
    predicted.style.height = `${bin.mean * 100}%`;
    const observed = document.createElement("span");
    observed.className = "observed";
    observed.style.height = `${bin.observed * 100}%`;
    bars.append(predicted, observed);
    const tick = document.createElement("span");
    tick.className = "bin-tick";
    tick.textContent = `${Math.round(bin.lower * 100)}%`;
    button.append(bars, tick);
    button.addEventListener("click", () => {
      state.bin = i;
      renderCalibration();
    });
    chart.append(button);
  });
  const bin = c.bins[state.bin];
  $("bin-range").textContent = `${pct(bin.lower)} – ${pct(bin.upper)}`;
  const details = $("bin-details");
  details.replaceChildren();
  for (const [label, value] of [
    ["Series", bin.n.toLocaleString()],
    ["Mean predicted", pct(bin.mean)],
    ["Observed wins", pct(bin.observed)],
  ]) {
    const row = document.createElement("div");
    const key = document.createElement("span");
    const result = document.createElement("strong");
    key.textContent = label;
    result.textContent = value;
    row.append(key, result);
    details.append(row);
  }
  $("cohort").textContent =
    `These results cover ${c.n.toLocaleString()} supported series from February to 8 September 2026. January was used to warm up the model; 14 series without regional data were excluded.`;
  $("score").textContent =
    "The predicted favorite is the team the model thought was more likely to win. Bins group series by that predicted chance.";
  $("source").textContent =
    "These are historical research results, not a test of forecasts made in advance.";
}
$("team-a").addEventListener("change", (event) => {
  const next = Number(event.target.value);
  if (next === state.teams[1]) state.teams[1] = state.teams[0];
  state.teams[0] = next;
  render();
});
$("team-b").addEventListener("change", (event) => {
  const next = Number(event.target.value);
  if (next === state.teams[0]) state.teams[0] = state.teams[1];
  state.teams[1] = next;
  render();
});
document.querySelectorAll('input[name="bo"]').forEach((input) =>
  input.addEventListener("change", () => {
    state.bo = input.value;
    render();
  }),
);
function validExport(value) {
  const probabilityValue = (x) =>
    typeof x === "number" && Number.isFinite(x) && x >= 0 && x <= 1;
  const count = (x) => Number.isSafeInteger(x) && x > 0;
  const nonblank = (x) => typeof x === "string" && x.trim().length > 0;
  if (
    !value ||
    value.cutoff !== "2026-09-08" ||
    !Array.isArray(value.teams) ||
    value.teams.length !== 4 ||
    !value.teams.every(
      (team) =>
        team &&
        nonblank(team.name) &&
        nonblank(team.alternateTeam) &&
        Array.isArray(team.players) &&
        team.players.length === 5 &&
        Array.isArray(team.alternates) &&
        team.alternates.length === 5 &&
        team.players.every(nonblank) &&
        team.alternates.every(nonblank),
    ) ||
    new Set(value.teams.map((team) => team.name.trim().toLowerCase())).size !==
      4 ||
    new Set(value.teams.map((team) => team.alternateTeam.trim().toLowerCase()))
      .size !== 4 ||
    value.teams.some((team) =>
      value.teams.some(
        (other) =>
          team.alternateTeam.trim().toLowerCase() ===
          other.name.trim().toLowerCase(),
      ),
    ) ||
    new Set(
      value.teams.flatMap((team) =>
        [...team.players, ...team.alternates].map((name) =>
          name.trim().toLowerCase(),
        ),
      ),
    ).size !== 40 ||
    !Array.isArray(value.matchups) ||
    value.matchups.length !== 6
  )
    return false;
  const pairs = new Set();
  for (const match of value.matchups) {
    if (
      !match ||
      !Number.isInteger(match.a) ||
      !Number.isInteger(match.b) ||
      match.a < 0 ||
      match.b >= 4 ||
      match.a >= match.b ||
      !match.p
    )
      return false;
    pairs.add(`${match.a},${match.b}`);
    for (const bo of ["1", "3", "5"]) {
      const matrix = match.p[bo];
      if (
        !Array.isArray(matrix) ||
        matrix.length !== 6 ||
        !matrix.every(
          (row) =>
            Array.isArray(row) &&
            row.length === 6 &&
            row.every(probabilityValue),
        )
      )
        return false;
    }
  }
  const c = value.calibration;
  return (
    pairs.size === 6 &&
    c &&
    count(c.n) &&
    ["cohort", "score", "source"].every(
      (key) => typeof c[key] === "string" && c[key].length > 0,
    ) &&
    Array.isArray(c.bins) &&
    c.bins.length > 0 &&
    c.bins.reduce((sum, bin) => sum + (bin?.n || 0), 0) === c.n &&
    c.bins.every(
      (bin) =>
        bin &&
        count(bin.n) &&
        ["lower", "upper", "mean", "observed"].every((key) =>
          probabilityValue(bin[key]),
        ) &&
        bin.lower < bin.upper &&
        bin.mean >= bin.lower &&
        bin.mean <= bin.upper,
    )
  );
}
fetch("scenarios.json")
  .then((response) => {
    if (!response.ok) throw new Error("Scenario export unavailable");
    return response.json();
  })
  .then((exported) => {
    if (!validExport(exported)) throw new Error("Invalid scenario export");
    data = exported;
    const preferredBin = data.calibration.bins.findIndex(
      (bin) => bin.lower === 0.8 && bin.upper === 0.9,
    );
    state.bin = preferredBin < 0 ? 0 : preferredBin;
    render();
    renderCalibration();
    $("status").textContent =
      "C20G · 8 Sep 2026 · Historical lineups and hypothetical guests · Not live";
    $("status").classList.add("ready");
    $("experience").hidden = false;
  })
  .catch(() => {
    $("experience").hidden = true;
    $("status").textContent =
      "We couldn’t load the matchup data. No probabilities are shown.";
    $("status").classList.remove("ready");
    $("status").classList.add("unavailable");
  });
