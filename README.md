# LoL-Breaker

LoL-Breaker estimates each team's chance of winning a League of Legends series before the first pick, using player histories, ratings and a graph of past opponents—not bookmaker odds.

[**Explore the historical forecast**](https://huggingface.co/spaces/Melzak/lol-breaker) · [C20G results](docs/C20G.md) · [How it works](docs/PROJECT_ARCHITECTURE.md#how-c20g-works) · [Replay](#recreate-the-numbers-above)

[![Historical forecasting demo showing a matchup scenario](docs/assets/forecast-demo.png)](https://huggingface.co/spaces/Melzak/lol-breaker)

The interactive explorer uses **precomputed historical C20G probabilities**, not live inference. Choose four fictional lineups—Kestrel, Ember, Harbor and Quartz—with five player slots and one supported substitution per team. Compare best-of-one, best-of-three and best-of-five scenarios, a four-team bracket and historical calibration. These are not real organizations' rosters.

## Evidence at a glance

The frozen source history contains **41,915 series across 69,370 maps**. The sports-model split has 40,636 target series: 36,205 for training, 1,328 for calibration and 3,103 for historical 2026 assessment. The C20G scorecard covers **2,722 regional-supported series** from February through 8 September 2026; January is warmup, and unsupported rows are not imputed. Market studies use different cohorts.

| Forecast | Log loss ↓ | Brier ↓ |
|---|---:|---:|
| Annual A0 baseline | 0.536788 | 0.181222 |
| C20R | 0.531484 | 0.179002 |
| C20G | 0.530957 | 0.178653 |

C20G picked the winner **73% of the time**, the same accuracy as C20R, on those historical series. Log loss and Brier score evaluate probabilities as well as which team was favored; lower scores are better. Against its temperature-only control, the graph's corrected monthly interval crossed zero and subgroup guards failed. These repeatedly explored results do **not** prove an improvement or future performance. See [C20G evidence](docs/C20G.md) for the full scorecard and limits: its underlying graph-study ledger is not in the public Space or v4 replay. The older C20R scores below cover a different cohort.

C20G is a sports research reference; C20R is the separately configured local sports model, Hybrid-50 a fixed sports/market blend, and annual A0 the canonical annual baseline. No model is prospectively certified, and neither a live betting edge nor reliable ±2 percentage-point EV calibration has been established. The manual betting application does **not** place bets automatically.

## Explore locally

From a clone, serve the static explorer with Python 3 and open `http://127.0.0.1:8000`:

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory space
```

Its [scenario guide](space/README.md) explains the precomputed data and bracket assumptions; exercise the [bracket arithmetic](space/math.js) with Node.js 22:

```bash
node tests/portfolio_space.test.cjs
```

For the application, see the [architecture](docs/PROJECT_ARCHITECTURE.md) and [setup guide](betting_app/README.md). For historical evidence, use the [C20G scorecard](docs/C20G.md), [earlier C20R report](docs/PROJECT_REPORT.md), and [reports index](reports/README.md). The anonymous v4 replay below is a **prior C20R aggregate**, not a C20G replay.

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

This deterministic in-memory example needs no research artifacts, database, network, or model fitting. Its output is marked `SYNTHETIC_SCENARIO_NOT_MODEL_EVIDENCE`; it demonstrates abstentions, tax, overlapping reservations, and a portfolio trace—not sports performance or a trading edge. Study replays below require separate local research data.

## What the project contains

- **Pre-match forecasting:** sports-only BO1/BO3/BO5 series probabilities from player history and regional context.
- **Market review:** compare forecasts with timestamped or archived bookmaker prices; fixed 50/50 logit shrinkage is evaluated as a separate candidate.
- **Manual betting records:** review offers and track manually entered bets, wallet activity, and settlements.
- **Tournament simulation:** exact, hybrid, and Monte Carlo methods support different tournament formats; match accuracy does not certify tournament distributions.
- **Draft research:** predict champion picks and post-draft outcomes. Post-draft forecasts require locked-in draft information; they are not pre-match forecasts.
- **Standalone props research:** historical distributions for Map 1 kills, Map 1 duration, and series map count. These are not live feature adapters or joint/parlay probability models.

Research results are kept separate from application-serving identities. C20R is a locally configured research identity, not a claim about a deployed model.

**Stack:** Python and PyTorch for modeling, FastAPI and React/TypeScript for the application, PostgreSQL/TimescaleDB for storage, and DVC for the historical replay.

<details>
<summary>Show the prior v4 scorecards and market diagnostics</summary>

## Match-model evidence

C20R is the locally configured `fresh20 + regional` identity, version `c0-native-fresh20-2026-10-21-v1-regional-v1`. The table scores a historical 2026 assessment on **3,083 regional-supported series**; 20 of 3,103 assessment rows lack regional support and are not imputed.

| Model | Series | Log loss ↓ | Brier ↓ | ECE-10 |
|---|---:|---:|---:|---:|
| Annual A0 | 3,083 | 0.5382 | 0.1821 | 2.3% |
| Historical C0 | 3,083 | 0.5369 | 0.1816 | 2.3% |
| Fresh20 without regional | 3,083 | 0.5354 | 0.1809 | 2.1% |
| **C20R** (fresh20 + regional) | **3,083** | **0.5330** | **0.1800** | **1.9%** |

This is an exposed historical development comparison. C20R failed required BO5/LPL replacement guards and is **not adopted**; lower aggregate loss does not establish a general improvement.

## Model versus bookmaker prices

Matched fixtures, labels, and orientations. Negative ΔLL favors the sports model. “First observed” and “last retained” are recorded endpoints—not authenticated market open/close prices.

| Source | Endpoint | Fixtures | Sports LL | Market LL | Sports − market ΔLL CI |
|---|---|---:|---:|---:|---:|
| OddsPortal | First observed | 9,132 | 0.5834 | 0.5870 | [-0.0085, +0.0014] |
| OddsPortal | Last retained | 9,805 | 0.5826 | 0.5779 | [+0.0009, +0.0085] |
| Pinnacle | First observed | 1,040 | 0.5588 | 0.5789 | [-0.0424, +0.0013] |
| Pinnacle | Last retained | 993 | 0.5606 | 0.5487 | [-0.0171, +0.0312] |

OddsPortal intervals are nominal 95%; Pinnacle intervals are 98.75% family-adjusted for four primary contrasts. These are historical endpoint comparisons, not authenticated open/close evaluations.

### Bookmaker scores by lead time

For the lead-time scorecard, we use the Polish leave-one-out (LOO) consensus: it excludes the focal book and requires at least two distinct other books within 300 seconds. The broader individual-book comparison answers a different question; LOO eligibility depends on quote availability. Each row is a separate historical cohort, so differences are descriptive, not causal timing effects or evidence of a reliable long-lead advantage.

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

The older **v4** scorecards above come from `scripts/reproduce_project_results.py`; the newer C20G scorecard is not in this aggregate. The script reads bound local artifacts, checks their hashes and saved reference results, and writes a new `project_summary.json` plus a replay receipt. It does **not** fit models, run neural inference, scrape, access a database, or use the network.

From the repository root with Python 3.11+:

```bash
set -e
python -m venv .venv
.venv/bin/python -m pip install -e '.[replay]'
.venv/bin/dvc pull --with-deps project_results_replay_v4
.venv/bin/python scripts/reproduce_project_results.py \
  --output-dir "$(mktemp -d)/result"
```

The README tables use `model_scores.regional_supported_3083`, `bookmaker_comparisons.{oddsportal,pinnacle}.endpoints`, `bookmaker_comparisons.polish.by_lead_bin`, and `production_opportunities.snapshot_weighted.recorded_close_clv` in the replay output. Reproduction requires bound local study artifacts under `data/`; they are not all in Git or downloaded by the script. `docs/results/project_summary.json` is the checked-in reference snapshot, not a fallback input. Reproduction checks saved-output consistency; it does not authenticate source clocks, forecast issuance, market closes, fills, or prospective performance.

The replay data downloads anonymously from a public Hugging Face dataset through a commit-pinned, read-only DVC HTTP remote. No account, Google login, or ZIP extraction is required. Both `main` and `dev` contain this workflow. The GitHub Release remains a backup.

MIT-licensed original source; third-party data and artifacts remain subject to their source terms and are not granted under this license. Research and education only; not financial advice. LoL-Breaker is not endorsed by Riot Games.
