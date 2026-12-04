# undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rixa/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rixa/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

**Breakout Radar** — an offline forecaster for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty ($500 in USDC). It reads one JSON snapshot of Roblox game records and writes a ranked shortlist of at most 10 game ids (all under 25,000 total visits) that are most likely to pass 100,000 visits within the following 30 days.

## How it works

- **Features** per game: recent daily-visit level and growth (log-linear slope over the post-launch tail, last-3 vs previous-3 momentum), spike shape (a single-day spike that fades is penalized), staying-power signals (favorites ratio, average session length), age, a mechanistic 30-day projection (growth sustained for a staying-power-scaled horizon), and the snapshot-wide platform drift.
- **Model**: a 50/50 ensemble of logistic regression and a small gradient-boosted tree ensemble (120 depth-3 trees), fitted offline on the competition's 12 public practice snapshots with known outcomes. Weights live in `model.json`; `main.py` is pure standard-library Python 3.
- **Week-kind detection**: the platform drift (median growth across all games) separates viral / normal / quiet weeks from weeks where nothing breaks out; the latter are answered with an empty list.
- **List length**: chosen greedily to maximize the expected contest score (discounted gain over the ideal denominator), so quiet weeks get short lists and viral weeks get up to 10 picks. Games older than 60 days are excluded — in the practice data, no breakout was older than that.

## Running

`main.py` answers every `*.in` file in `$INPUT_DIR` (default `/input`) with a same-stem `*.out` file in `$OUTPUT_DIR` (default `/output`), each containing `{"ranked": [...]}`. With arguments, `python3 main.py <input> <output>` handles a single file.

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty, $500 in USDC.
