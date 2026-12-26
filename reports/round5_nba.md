# Round 5: what beats or improves the sportsbook line? (NBA)

Development seasons 2012-13 to 2023-24 (walk-forward). State-space rating gain tuned on development only: K=0.035.

## Development seasons

| model | games | accuracy | log loss |
|---|---|---|---|
| current model | 14,413 | 66.7% | 0.6047 |
| current + state-space rating | 14,413 | 66.7% | 0.6047 |
| current + all research factors | 14,217 | 66.9% | 0.6045 |
| market + missing-player adjustment | 14,413 | 67.9% | 0.5949 |
| market + rest and back-to-backs | 14,414 | 67.9% | 0.5952 |
| market + state-space rating | 14,414 | 67.9% | 0.5952 |
| market + current model features | 14,413 | 67.8% | 0.5957 |
| market + spread-implied chance | 14,413 | 67.9% | 0.5950 |
| market alone | 14,413 | 67.9% | 0.5948 |

13 variants tried on development seasons. Carried to the final check: current model, current + all research factors, market + missing-player adjustment.

## Final untouched check: 2024-25 and 2025-26 (to Jan 2026)

| model | games | accuracy | log loss | log loss vs market (95% range) |
|---|---|---|---|---|
| current model | 1,785 | 66.8% | 0.6043 | +0.0111 (+0.0044 to +0.0180) |
| current + all research factors | 1,753 | 66.6% | 0.6042 | +0.0110 (+0.0041 to +0.0183) |
| market + missing-player adjustment | 1,785 | 68.3% | 0.5928 | -0.0004 (-0.0015 to +0.0006) |
| market alone | 1,785 | 68.3% | 0.5932 | 0 |

(Positive = worse than the market.)

## Picking fewer games by confidence: market (pick the favorite)
Buying the chosen side on Kalshi at the sportsbook chance + 1c, plus Kalshi's fee.

| confidence at least | picks | per week | won | avg price | profit per $1 (± 1 s.e.) |
|---|---|---|---|---|---|
| 50% | 1,785 | 49.8 | 68.2% | 70c | -3.6c (± 1.1) |
| 60% | 1,321 | 36.8 | 72.1% | 75c | -4.5c (± 1.2) |
| 65% | 1,054 | 29.4 | 75.4% | 78c | -3.9c (± 1.3) |
| 70% | 803 | 22.4 | 78.7% | 80c | -3.4c (± 1.4) |
| 75% | 571 | 15.9 | 81.4% | 83c | -3.5c (± 1.6) |
| 80% | 363 | 10.1 | 86.2% | 86c | -1.3c (± 1.8) |
| 85% | 170 | 4.7 | 91.2% | 90c | +0.6c (± 2.2) |

## Picking fewer games by confidence: current model
Buying the chosen side on Kalshi at the sportsbook chance + 1c, plus Kalshi's fee.

| confidence at least | picks | per week | won | avg price | profit per $1 (± 1 s.e.) |
|---|---|---|---|---|---|
| 50% | 1,785 | 49.8 | 66.8% | 69c | -4.1c (± 1.1) |
| 60% | 1,280 | 35.7 | 71.2% | 74c | -4.7c (± 1.2) |
| 65% | 1,055 | 29.4 | 74.7% | 76c | -3.5c (± 1.3) |
| 70% | 799 | 22.3 | 77.7% | 79c | -3.3c (± 1.4) |
| 75% | 580 | 16.2 | 80.3% | 82c | -3.2c (± 1.6) |
| 80% | 370 | 10.3 | 84.6% | 85c | -2.0c (± 1.8) |
| 85% | 212 | 5.9 | 87.7% | 88c | -1.1c (± 2.2) |

## Picking fewer games by confidence: market + missing-player adjustment
Buying the chosen side on Kalshi at the sportsbook chance + 1c, plus Kalshi's fee.

| confidence at least | picks | per week | won | avg price | profit per $1 (± 1 s.e.) |
|---|---|---|---|---|---|
| 50% | 1,785 | 49.8 | 68.3% | 70c | -3.5c (± 1.1) |
| 60% | 1,325 | 37.0 | 72.5% | 75c | -4.0c (± 1.2) |
| 65% | 1,044 | 29.1 | 75.2% | 78c | -4.2c (± 1.3) |
| 70% | 790 | 22.0 | 78.9% | 81c | -3.4c (± 1.4) |
| 75% | 563 | 15.7 | 81.5% | 83c | -3.4c (± 1.6) |
| 80% | 362 | 10.1 | 86.2% | 86c | -1.4c (± 1.8) |
| 85% | 176 | 4.9 | 92.0% | 89c | +1.7c (± 2.0) |

