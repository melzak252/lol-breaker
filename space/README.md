---
title: LoL-Breaker Scorebook
emoji: 📊
colorFrom: gray
colorTo: gray
sdk: static
pinned: false
---

# LoL-Breaker Scorebook

Explore historical League of Legends win probabilities for four LCK teams. Change the series length, try a guest player, rearrange a four-team bracket, and compare predictions with past results.

## What the choices mean

Each lineup comes from the team's last available LCK map before 8 September 2026, not its current roster. Each guest comes from the same role on the named donor team. Guest swaps are hypothetical, not signed substitutions. One guest can be chosen per team.

The chances were calculated for this demo by the C20G research model. This page does not run the model or call a prediction API. The bracket adds up every possible path through fixed semifinals and a final. It assumes matches are independent and does not model uncertainty shared across matches.

## How the model works

C20G uses players' recent games and longer-term history, ratings and league context. It also looks at who each player has faced. It combines these signals each month without bookmaker odds. Team organization is excluded for these hypothetical lineups.

## What the results mean

In 2,722 supported series from February through 8 September 2026, C20G recorded log loss 0.530957, Brier 0.178653, ECE-10 2.06%, and accuracy 73.00%. Log loss and Brier measure the quality of predicted probabilities; lower is better. ECE-10 summarizes how closely predictions match results across ten groups. The chart uses a different view, comparing predicted favorite chances with actual favorite wins, and does not reproduce that ECE-10.

Researchers had already explored this period while developing the model. The results are not verified forecasts made in advance, and the study did not meet its tests for improvement across groups. They do not prove a betting edge, live readiness, or that C20G is the best model. The four-team demo is separate from the historical results.

The [project repository](https://github.com/melzak252/lol-breaker) contains more about the project. The [older v4 replay](https://huggingface.co/datasets/Melzak/lol-breaker-replay) concerns C20R, a different model. Original project source is MIT licensed; third-party data remain subject to their own terms. Research and education only, not financial advice. LoL-Breaker is not endorsed by Riot Games.
