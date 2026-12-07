| game | mode | model | viewport | lang | games | turns | hits | misses | hit rate | Wilson 95% | unscored | real errors | net retries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sticks | against | deixis-0.8b | desktop | en | 2 | 7 | 6 | 1 miss | 85.7% | 48.7 to 97.4 | 0 | 0 | 1 |
| sticks | guide | deixis-0.8b | desktop | en | 2 | 7 | 7 | 0 | 100.0% | 64.6 to 100.0 | 0 | 0 | 3 |
| sticks | against | deixis-4b | desktop | en | 2 | 7 | 7 | 0 | 100.0% | 64.6 to 100.0 | 0 | 0 | 4 |
| sticks | guide | deixis-4b | desktop | en | 2 | 5 | 5 | 0 | 100.0% | 56.6 to 100.0 | 0 | 0 | 0 |
| sticks | against | deixis-0.8b | phone | en | 2 | 10 | 8 | 2 miss | 80.0% | 49.0 to 94.3 | 0 | 0 | 1 |
| sticks | guide | deixis-0.8b | phone | en | 2 | 5 | 4 | 1 miss | 80.0% | 37.6 to 96.4 | 0 | 0 | 1 |
| sticks | against | deixis-4b | phone | en | 2 | 6 | 6 | 0 | 100.0% | 61.0 to 100.0 | 0 | 0 | 0 |
| sticks | guide | deixis-4b | phone | en | 2 | 4 | 4 | 0 | 100.0% | 51.0 to 100.0 | 0 | 0 | 0 |
| sticks | against | deixis-0.8b | phone | de | 1 | 4 | 4 | 0 | 100.0% | 51.0 to 100.0 | 0 | 0 | 0 |

All units (EN, TR, DE) against the click evals: the game's rate over all its families and renders, and the rate on what the demo sends (its instruction family, the same bench render, EN+TR+DE items), with its own Wilson interval.

| game | model | turns | hits | hit rate | Wilson 95% | eval, game | eval, same frame and family | its Wilson 95% | intervals overlap |
|---|---|---|---|---|---|---|---|---|---|
| sticks | deixis-0.8b | 33 | 29 | 87.9% | 72.7 to 95.2 | 88.7% | 26/29 | 73.6 to 96.4 | yes |
| sticks | deixis-4b | 22 | 22 | 100.0% | 85.1 to 100.0 | 99.3% | 29/29 | 88.3 to 100.0 | yes |

network retries: goto 5, reloads 0 (of 0 made), calls 5; asks given up on the network 0; units not verified for the network 0; console network lines 22; real errors 0
endpoint seconds (sum of gpu_seconds over 51 answers read, of 65 calls made): 42.3
