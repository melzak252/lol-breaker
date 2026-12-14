# Architecture

LoL-Breaker combines historical modeling and evaluation with a local application for manual match and betting analysis. The application does **not** place bets automatically. Local configuration is not evidence of a deployment or financial performance.

## How C20G works

C20G is an odds-free historical research reference. Its player-history inputs include the **16 most recent maps**, three longer-term summaries (90, 180 and 365 days), and one learned token. Ratings and regional context also contribute to the sports estimate. Four graph signals—**SpringRank, Bradley–Terry, PageRank and SyncRank**—summarize prior competition connections. An expanding monthly connector combines the sports estimate and graph signals into a series probability.

For example, two players can have identical win rates against very different opponents. The graph captures information about those connections; it does not guarantee a better forecast. Historical roster and release scenarios are not authenticated live forecasts; see the [scorecard and failed guards](C20G.md).

```mermaid
flowchart LR
    H["Player history and ratings"] --> S["C20R sports estimate"]
    R["Prior regional context"] --> S
    G["Past-opponent graph signals"] --> C["Monthly connector"]
    S --> C
    C --> P["C20G series probability"]
```

## Interactive explorer

The [static explorer](../space/README.md) reads precomputed C20G probabilities for fictional lineups, rather than loading a model or calling a prediction API. It displays best-of-one, best-of-three and best-of-five matchups and a historical calibration view. Its bracket enumerates fixed semifinals and a final exactly; it assumes match outcomes are independent given the selected scenarios, and does not model shared team uncertainty. See [bracket arithmetic](../space/math.js) and its [numerical cases](../tests/portfolio_space.test.cjs). Match accuracy does not certify tournament probabilities.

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

Missing rosters, clocks or artifacts can prevent a prediction. C20R is a documentation name, not a runtime selector; see the [serving configuration](../conf/base/c0_serving.json). A current market comparison is not closing-line value, and qualification is not proof of profitability.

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

A local model setting does not verify live source permissions, authentic roster or quote clocks, forecast issuance, execution prices or a deployed server. The app setup guide describes database and Compose precautions. For cohort-specific evidence and failed guards, use the [project report](PROJECT_REPORT.md) and dated [research journal](RESEARCH.md); archived architecture and research claims should be read in their original temporal context.
