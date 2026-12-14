# LoL-Breaker

**Before either team picks a champion, how likely is each team to win?**

LoL-Breaker estimates each team's chance of winning a League of Legends series. It uses player histories, ratings and past opponents, not bookmaker odds.

[**Explore the historical forecast**](https://huggingface.co/spaces/Melzak/lol-breaker) · [C20G results](docs/C20G.md) · [How it works](docs/PROJECT_ARCHITECTURE.md#how-c20g-works) · [Replay](#recreate-the-numbers-above)

[![Historical forecasting demo showing a matchup scenario](docs/assets/forecast-demo.png)](https://huggingface.co/spaces/Melzak/lol-breaker)

**Try T1 vs. Gen.G.** Switch from best of three to best of five. Then swap a player and see how each team's chances of winning the tournament change.

The demo uses each team's last recorded lineup in Korea's LCK before 8 September 2026. The lineups are real. The swaps are hypothetical. C20G calculated the forecasts in advance using player history, without factoring in which organization they play for.

## Evidence at a glance

The local app uses C20R. C20G adds a graph showing who played against whom.

C20G picked the winner in **73% of 2,722 series**, the same as C20R. So what did adding the opponent graph change?

A model that gives the winner a 51% chance and one that gives it a 90% chance both get the pick right. Log loss and Brier score tell us how well those probabilities held up across all matches. Lower scores are better.

| Forecast | Log loss ↓ | Brier ↓ |
|---|---:|---:|
| Annual A0 baseline | 0.536788 | 0.181222 |
| C20R | 0.531484 | 0.179002 |
| C20G | 0.530957 | 0.178653 |

C20G scored slightly better here. We could not tell whether the graph helped more than simply adjusting how confident the original model was. Required checks on smaller groups failed, and these historical matches have been studied repeatedly. This is not proof of an improvement or future performance. See [C20G evidence](docs/C20G.md) for the full results and limits. The underlying graph-study records are not in the public Space or v4 replay; the older C20R scores below cover a different set of matches.

<details>
<summary>Which matches counted?</summary>

The historical dataset contains **41,915 series across 69,370 maps**. The model's 40,636 target series are split into 36,205 for training, 1,328 for calibration and 3,103 for the 2026 assessment. The table uses the same **2,722 series** from February through 8 September 2026 for each model. January is used for warmup, and matches without regional information are left out rather than filled in. Bookmaker studies use different sets of matches.

</details>

Hybrid-50 separately blends C20R with market prices, and annual A0 is the baseline. None has been proven to give a live betting edge or reliable expected-value estimates within ±2 percentage points. The manual betting application does **not** place bets automatically.

## Explore locally

From a clone, serve the static explorer with Python 3 and open `http://127.0.0.1:8000`:

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory space
```

The [scenario guide](space/README.md) explains the precomputed data and bracket assumptions. The [bracket calculation](space/math.js) has [tests](tests/portfolio_space.test.cjs) that run with Node.js 22:

```bash
node tests/portfolio_space.test.cjs
```

For the application, see the [architecture](docs/PROJECT_ARCHITECTURE.md) and [setup guide](betting_app/README.md). For historical evidence, use the [C20G scorecard](docs/C20G.md), [earlier C20R report](docs/PROJECT_REPORT.md), and [reports index](reports/README.md). The anonymous v4 replay below reproduces older C20R results, not C20G.

## Quick start: synthetic portfolio scenario

From a fresh clone, with Python 3.11+:

```bash
git clone https://github.com/melzak252/Lol-breaker.git
cd Lol-breaker
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[demo]'
python scripts/run_unified_betting_evaluation.py --demo
```

This repeatable example runs in memory without research files, a database, network access or model training. Its output is marked `SYNTHETIC_SCENARIO_NOT_MODEL_EVIDENCE`. It shows when the system declines a bet, applies tax and reserves funds for overlapping bets. It does not demonstrate sports performance or a trading edge. The research replay below needs separate data.

## What the project contains

- **Forecasting:** player histories, ratings and regional context help estimate chances before a best-of-one, best-of-three or best-of-five series.
- **Market review:** compare forecasts with recorded bookmaker prices, including a separate fixed 50/50 blend.
- **Manual betting records:** review offers and track manually entered bets, wallet activity and settlements.
- **Tournament simulation:** exact and sampled methods estimate tournament outcomes. Match accuracy alone does not prove those estimates are reliable.
- **Draft research:** predict champion picks and outcomes after the draft. Post-draft forecasts require locked-in champions and are not pre-match forecasts.
- **Additional research:** historical distributions for first-map kills, first-map duration and series length. These are not live forecasts or combined bet probabilities.

Research results are separate from the application. C20R is configured locally; that does not mean it has been deployed.

**Stack:** Python and PyTorch for modeling, FastAPI and React/TypeScript for the application, PostgreSQL/TimescaleDB for storage, and DVC for the historical replay.

<details>
<summary>Show the prior v4 scorecards and market diagnostics</summary>

## Match-model evidence

The locally configured C20R model combines `fresh20` with regional information. Its version is `c0-native-fresh20-2026-10-21-v1-regional-v1`. The table covers **3,083 historical 2026 series** with regional information. Another 20 of the 3,103 assessment series lack that information and are not filled in.

| Model | Series | Log loss ↓ | Brier ↓ | ECE-10 |
|---|---:|---:|---:|---:|
| Annual A0 | 3,083 | 0.5382 | 0.1821 | 2.3% |
| Historical C0 | 3,083 | 0.5369 | 0.1816 | 2.3% |
| Fresh20 without regional | 3,083 | 0.5354 | 0.1809 | 2.1% |
| **C20R** (fresh20 + regional) | **3,083** | **0.5330** | **0.1800** | **1.9%** |

These matches were available during development. C20R failed required checks for best-of-five matches and the LPL league and is **not adopted**. A lower overall loss does not establish a general improvement.

## Model versus bookmaker prices

Each comparison uses the same matches, results and team order. A negative difference in log loss favors the sports model. “First observed” and “last retained” are recorded prices, not verified market opening or closing prices.

| Source | Endpoint | Fixtures | Sports LL | Market LL | Sports − market ΔLL CI |
|---|---|---:|---:|---:|---:|
| OddsPortal | First observed | 9,132 | 0.5834 | 0.5870 | [-0.0085, +0.0014] |
| OddsPortal | Last retained | 9,805 | 0.5826 | 0.5779 | [+0.0009, +0.0085] |
| Pinnacle | First observed | 1,040 | 0.5588 | 0.5789 | [-0.0424, +0.0013] |
| Pinnacle | Last retained | 993 | 0.5606 | 0.5487 | [-0.0171, +0.0312] |

OddsPortal intervals use 95% confidence; Pinnacle intervals use 98.75% to account for four main comparisons. The prices are historical observations, not verified opening or closing prices.

### Bookmaker scores by lead time

For this table, the Polish leave-one-out (LOO) consensus combines fair probabilities from at least two other bookmakers observed within 300 seconds, averaging on the log-odds scale. It excludes the bookmaker being compared. Each row uses a different set of historical matches, so the differences do not prove that earlier timing causes better forecasts or offers a reliable advantage.

| Time before start | Fixtures | LOO consensus LL | C20R LL | Hybrid-50 LL |
|---|---:|---:|---:|---:|
| 0–2h | 291 | 0.5916 | 0.5902 | 0.5859 |
| 2–6h | 325 | 0.5821 | 0.5826 | 0.5768 |
| 6–12h | 328 | 0.5769 | 0.5781 | 0.5718 |
| 12–24h | 304 | 0.5684 | 0.5728 | 0.5645 |
| 24–48h | 249 | 0.5758 | 0.5945 | 0.5789 |
| 48–96h | 230 | 0.5755 | 0.5864 | 0.5745 |
| 96h+ | 169 | 0.5631 | 0.5652 | 0.5571 |

Across the full 400-fixture panel, fixed 50/50 logit shrinkage scores **0.5762 LL** versus **0.5803** for LOO consensus. The fixture-weighted 95% ΔLL interval is **[-0.0160, +0.0029]** and crosses zero; the equal-month interval is **[-0.0173, -0.0021]**. This is mixed historical evidence, not an adopted blend or a profitability result.

### Recorded-price CLV diagnostics

In 12,000 sampled timestamp checks, the fixed policy produced **451 recorded recommendations across 74 fixtures**. Recorded-price references on those recommendations:

| Reference | Covered | Mean | 95% interval |
|---|---:|---:|---:|
| Same-book recorded price move | 421 / 451 | +6.4% | [+5.5%, +7.6%] |
| Other-book fair-price reference | 451 / 451 | -0.3% | [-1.5%, +1.1%] |

These are conditional historical diagnostics, not verified execution. References use the latest recorded pre-start quote; the same-entry quote is allowed. They are **not authenticated official closes or actual fills**, and repeated recommendations share fixtures.

</details>

## Repository map

| Path | Purpose |
|---|---|
| `src/` | Research models, causal feature banks, tournament engines, and analysis |
| `space/` | Static historical scenario explorer and precomputed probabilities |
| `betting_app/` | FastAPI app, model worker, persistence, quote gates, wallets, scrapers, scheduler, and tests |
| `client/` | React interface |
| `scripts/` | Research CLIs, saved-evidence replay, and verification tools |
| `conf/` | Serving and benchmark contracts |
| `data/` | Local study inputs, model artifacts, outputs, and receipts; usually gitignored |
| `docs/` and `reports/` | Research status, quantitative summaries, reproducibility requirements, and dated evidence |

The DVC pipeline is a retained historical workflow; it is not the entry point for every current study.

## Recreate the numbers above

The older **v4** scorecards above come from `scripts/reproduce_project_results.py`. This replay does not contain the newer C20G results. It reads the required local research files, checks their hashes against saved references and writes a new `project_summary.json` and replay receipt. It does **not** train models, run neural inference, scrape, access a database or use the network.

From the repository root with Python 3.11+:

```bash
set -e
python -m venv .venv
.venv/bin/python -m pip install -e '.[replay]'
.venv/bin/dvc pull --with-deps project_results_replay_v4
.venv/bin/python scripts/reproduce_project_results.py \
  --output-dir "$(mktemp -d)/result"
```

<details>
<summary>Where to find these results in the JSON file</summary>

The tables come from `model_scores.regional_supported_3083`, `bookmaker_comparisons.{oddsportal,pinnacle}.endpoints`, `bookmaker_comparisons.polish.by_lead_bin`, and `production_opportunities.snapshot_weighted.recorded_close_clv` in the replay output.

</details>

The required study files live under `data/`; not all are in Git, and the script does not download them. `docs/results/project_summary.json` is the checked-in reference, not a fallback input. The replay checks consistency with saved results; it cannot verify source timestamps, when forecasts were issued, market closes, actual bets or future performance.

The replay data downloads anonymously from a public Hugging Face dataset through a commit-pinned, read-only DVC HTTP remote. No account, Google login, or ZIP extraction is required. Both `main` and `dev` contain this workflow. The GitHub Release remains a backup.

Original source code is MIT-licensed. Third-party data and files remain subject to their own terms. This project is for research and education, not financial advice. LoL-Breaker is not endorsed by Riot Games.
