# Round 5: what beats or improves the sportsbook line? (NFL)

Development 2010-2022 walk-forward (lines start in 2008); final untouched check 2023 to 2026 so far.

## Development seasons

| model | games | accuracy | log loss |
|---|---|---|---|
| current model | 3,346 | 65.4% | 0.6204 |
| market + quarterback | 3,346 | 66.4% | 0.6102 |
| market + injuries | 3,346 | 65.8% | 0.6116 |
| market + weather and division | 3,346 | 66.1% | 0.6118 |
| market + spread-implied chance | 3,346 | 66.1% | 0.6103 |
| market + current model features | 3,346 | 66.0% | 0.6124 |
| market + rest | 3,346 | 66.1% | 0.6111 |
| market alone | 3,346 | 66.1% | 0.6097 |

7 variants tried. Carried to the final check: current model, market + quarterback.

## Final untouched check: 2023 to 2026 so far

| model | games | accuracy | log loss | vs market (95% range) |
|---|---|---|---|---|
| current model | 1,039 | 65.6% | 0.6204 | +0.0116 (+0.0024 to +0.0214) |
| market + quarterback | 1,039 | 67.5% | 0.6103 | +0.0015 (-0.0013 to +0.0044) |
| market alone | 1,039 | 68.2% | 0.6088 | 0 |

## Picking fewer games by confidence: market (pick the favorite)

| confidence at least | picks | per week | won | avg price | profit per $1 (± 1 s.e.) |
|---|---|---|---|---|---|
| 50% | 1,039 | 14.8 | 67.9% | 67c | -1.0c (± 1.4) |
| 60% | 676 | 9.7 | 72.6% | 72c | -1.7c (± 1.7) |
| 65% | 495 | 7.1 | 74.7% | 76c | -2.9c (± 1.9) |
| 70% | 348 | 5.0 | 77.9% | 79c | -2.8c (± 2.2) |
| 75% | 214 | 3.1 | 78.0% | 82c | -5.9c (± 2.8) |
| 80% | 109 | 1.6 | 88.1% | 86c | +0.8c (± 3.0) |
| 85% | 56 | 0.8 | 96.4% | 89c | +6.7c (± 2.5) |

## Picking fewer games by confidence: current model

| confidence at least | picks | per week | won | avg price | profit per $1 (± 1 s.e.) |
|---|---|---|---|---|---|
| 50% | 1,039 | 14.8 | 65.6% | 66c | -1.8c (± 1.4) |
| 60% | 664 | 9.5 | 71.2% | 71c | -1.9c (± 1.7) |
| 65% | 499 | 7.1 | 74.9% | 74c | -0.9c (± 1.9) |
| 70% | 335 | 4.8 | 77.0% | 77c | -1.8c (± 2.3) |
| 75% | 208 | 3.0 | 80.8% | 80c | -0.5c (± 2.7) |
| 80% | 114 | 1.6 | 81.6% | 83c | -3.3c (± 3.5) |
| 85% | 48 | 0.7 | 91.7% | 86c | +4.1c (± 3.7) |

