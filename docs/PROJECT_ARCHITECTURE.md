# Architecture

LoL-Breaker studies historical match predictions and provides a local app for reviewing matches and bets. The app does **not** place bets automatically. A local setting does not mean the model is deployed or profitable.

## How C20G works

C20G is an odds-free historical research model. Its player history includes the **16 most recent maps**, three longer-term summaries (90, 180 and 365 days), and one learned token. Ratings and regional context also help form a sports estimate. Four graph signals summarize connections from past competitions: **SpringRank, Bradley–Terry, PageRank and SyncRank**. A connector fitted each month combines those signals with the sports estimate to produce a series probability.

For example, two players can have identical win rates against very different opponents. The graph adds information about those connections, but it does not guarantee a better forecast. Historical lineup and release scenarios are not verified live forecasts. See the [scorecard and failed checks](C20G.md).

```mermaid
flowchart LR
    H["Player history and ratings"] --> S["C20R sports estimate"]
    R["Prior regional context"] --> S
    G["Past-opponent graph signals"] --> C["Monthly connector"]
    S --> C
    C --> P["C20G series probability"]
```

## Interactive explorer

The [static explorer](../space/README.md) reads precomputed C20G probabilities for real historical LCK fives from before September 8, 2026. The comparisons use real players without organization effects, and role-matched swaps between teams are hypothetical. These scenarios are separate from the 2,722-series assessment. The explorer does not load a model or call a prediction API. You can compare best-of-one, best-of-three and best-of-five matchups and explore historical calibration, which compares predicted probabilities with outcomes. The bracket calculates every path through fixed semifinals and a final. It assumes match outcomes are independent for the selected scenarios and does not model shared team uncertainty. See [bracket arithmetic](../space/math.js) and its [numerical cases](../tests/portfolio_space.test.cjs). Accurate match predictions do not certify tournament probabilities.

```mermaid
flowchart LR
    J["Precomputed scenario data"] --> UI["Static matchup and calibration views"]
    J --> B["Fixed-bracket enumeration"]
    B --> UI
```

## Model and decision flow

```mermaid
flowchart LR
    H[Released player history] --> C[C20R]
    R[Prior regional state] --> C
    C --> P[Series win probability]
    P --> B[Hybrid-50]
    Q[Fresh consensus from at least two other books] --> B
    B --> F[Offer qualification]
    F --> D[Human decision]
    D --> W[Manual wallet records]
```

Missing lineups, times or model files can prevent a prediction. C20R is a name used in the documentation, not a runtime selector; see the [serving configuration](../conf/base/c0_serving.json). A comparison with current market prices is not closing-line value, which compares an entry price with a later reference. Qualifying an offer does not prove it will be profitable.

See the [model catalog](MODEL_CATALOG.md) and [application guide](../betting_app/README.md) for identities, feature modes, operational prerequisites and policy limitations. Historical same-book shrinkage scenarios are not this application's two-other-book hybrid.

## Code map

| Area | Entry points | Purpose |
|---|---|---|
| Historical explorer | [Scenario guide](../space/README.md), [bracket arithmetic](../space/math.js), [tests](../tests/portfolio_space.test.cjs) | Static matchup, bracket and calibration views |
| Native model | [Serving configuration](../conf/base/c0_serving.json), [registry](../betting_app/core/models/registry.py), [native adapter](../betting_app/core/models/native_c0.py) | Model identity, local configuration and native inference |
| Inference | [Inference service](../betting_app/services/c0_inference.py), [worker](../betting_app/services/c0_worker.py) | Isolated model worker and prediction requests |
| Market and policy | [Quote service](../betting_app/services/prematch_quote_service.py), [qualification service](../betting_app/services/bet_qualification_service.py) | Quote context, consensus and eligibility |
| API and interface | [API](../betting_app/api/), [client](../client/) | FastAPI backend and React interface |
| Research | [Models](../src/models/), [analysis](../src/analysis/), [scripts](../scripts/README.md) | Historical experiments, benchmarks and reproducibility interfaces |
| Data | [Data catalog](DATA_CATALOG.md), [DVC pipeline](../dvc.yaml) | Source contracts and retained research pipeline |

## Data and operational boundaries

Model checkpoints, history caches, source data and generated receipts under `data/` are local artifacts, not generally GitHub files. Follow the [reproduction guide](REPRODUCING.md) for dependencies and data access. Retained outputs and frozen study directories should not be overwritten.

A local model setting does not verify source permissions, lineup or quote times, forecast issuance, execution prices or a deployed server. The app setup guide explains database and Compose precautions. For evidence about each group of matches and failed checks, use the [project report](PROJECT_REPORT.md) and dated [research journal](RESEARCH.md). Read older research in the context of when it was written.
