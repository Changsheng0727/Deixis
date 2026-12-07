| game | mode | model | viewport | lang | games | turns | hits | misses | hit rate | Wilson 95% | unscored | real errors | net retries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sticks | against | deixis-0.8b | desktop | en | 2 | 9 | 7 | 2 miss | 77.8% | 45.3 to 93.7 | 0 | 0 | 0 |
| sticks | guide | deixis-0.8b | desktop | en | 2 | 6 | 5 | 1 miss | 83.3% | 43.6 to 97.0 | 0 | 0 | 0 |
| sticks | against | deixis-4b | desktop | en | 2 | 9 | 9 | 0 | 100.0% | 70.1 to 100.0 | 0 | 0 | 0 |
| sticks | guide | deixis-4b | desktop | en | 2 | 5 | 5 | 0 | 100.0% | 56.6 to 100.0 | 0 | 0 | 0 |
| sticks | against | deixis-0.8b | phone | en | 2 | 6 | 5 | 1 miss | 83.3% | 43.6 to 97.0 | 0 | 0 | 0 |
| sticks | guide | deixis-0.8b | phone | en | 2 | 7 | 5 | 2 miss | 71.4% | 35.9 to 91.8 | 0 | 0 | 0 |
| sticks | against | deixis-4b | phone | en | 2 | 8 | 8 | 0 | 100.0% | 67.6 to 100.0 | 0 | 0 | 0 |
| sticks | guide | deixis-4b | phone | en | 2 | 4 | 4 | 0 | 100.0% | 51.0 to 100.0 | 0 | 0 | 0 |
| sticks | against | deixis-0.8b | phone | de | 1 | 3 | 3 | 0 | 100.0% | 43.8 to 100.0 | 0 | 0 | 0 |

All units (EN, TR, DE) against the click evals: the game's rate over all its families and renders, and the rate on what the demo sends (its instruction family, the same bench render, EN+TR+DE items), with its own Wilson interval.

| game | model | turns | hits | hit rate | Wilson 95% | eval, game | eval, same frame and family | its Wilson 95% | intervals overlap |
|---|---|---|---|---|---|---|---|---|---|
| sticks | deixis-0.8b | 31 | 25 | 80.6% | 63.7 to 90.8 | 88.7% | 26/29 | 73.6 to 96.4 | yes |
| sticks | deixis-4b | 26 | 26 | 100.0% | 87.1 to 100.0 | 99.3% | 29/29 | 88.3 to 100.0 | yes |

network retries: goto 0, reloads 0 (of 0 made), calls 0; asks given up on the network 0; units not verified for the network 0; console network lines 0; real errors 0
endpoint seconds (sum of gpu_seconds over 57 answers read, of 57 calls made): 84.7
