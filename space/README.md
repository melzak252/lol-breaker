---
title: LoL-Breaker Scorebook
emoji: 📊
colorFrom: gray
colorTo: gray
sdk: static
pinned: false
---

# LoL-Breaker Scorebook

A compact, static explorer for precomputed historical C20G series probabilities. Select aliased teams and lineups, compare BO1/BO3/BO5, rearrange a four-team bracket, and inspect historical favorite calibration. The bracket enumerates all paths exactly under independent match outcomes and fixed semifinals; it does not model shared team uncertainty.
 
## How the research model works
 
C20G builds on player histories with 16 recent maps, three longer-term summaries (90, 180 and 365 days), and one learned token, alongside rating and MLP experts, competition-region context, and SpringRank, Bradley–Terry, PageRank and SyncRank graph signals. An expanding monthly connector combines sports signals without odds. Organization is excluded for these hypothetical rosters. Each numbered player has their own distinct alternate; one substitution per team can be selected. This Space reads a separately reviewed `scenarios.json` export; it does not perform live inference or call a prediction API.
 
## Evidence and limits
 
On 2,722 regional-supported series from February through 8 September 2026, C20G recorded log loss 0.530957, Brier 0.178653, ECE-10 2.06%, and accuracy 73.00%. The favorite-win chart does not reproduce the published ECE-10. This is development-exposed historical evidence, not authenticated issued forecasts or prospective verification. Point scores do not prove a ranking; the study failed its joint success and subgroup guards. The fictional scenario menu is not the historical evaluation cohort.
 
The [project repository](https://github.com/melzak252/lol-breaker) contains the project. Its [older v4 replay](https://huggingface.co/datasets/Melzak/lol-breaker-replay) concerns C20R, not C20G. Original project source is MIT licensed; third-party data remain subject to their own terms. Research and education only; not financial advice or a live forecast. LoL-Breaker is not endorsed by Riot Games.
