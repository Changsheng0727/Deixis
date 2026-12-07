| game | mode | model | viewport | lang | games | turns | hits | misses | hit rate | Wilson 95% | unscored | real errors | net retries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fourrow | against | deixis-0.8b | phone | en | 1 | 6 | 5 | 1 miss | 83.3% | 43.6 to 97.0 | 0 | 0 | 5 |
| fourrow | guide | deixis-0.8b | phone | en | 1 | 5 | 5 | 0 | 100.0% | 56.6 to 100.0 | 0 | 0 | 2 |
| fourrow | against | deixis-0.8b | phone | tr | 1 | 6 | 6 | 0 | 100.0% | 61.0 to 100.0 | 0 | 0 | 5 |

All units (EN, TR, DE) against the click evals: the game's rate over all its families and renders, and the rate on what the demo sends (its instruction family, the 1280 x 800 desktop render, EN+TR+DE items), with its own Wilson interval.

| game | model | turns | hits | hit rate | Wilson 95% | eval, game | eval, same frame and family | its Wilson 95% | intervals overlap |
|---|---|---|---|---|---|---|---|---|---|
| fourrow | deixis-0.8b | 17 | 16 | 94.1% | 73.0 to 99.0 | 87.3% | 31/31 | 89.0 to 100.0 | yes |

network retries: goto 3, reloads 2 (of 2 made), calls 7; asks given up on the network 0; units not verified for the network 0; console network lines 21; real errors 0
endpoint seconds (sum of gpu_seconds over 12 answers read, of 29 calls made): 16.2
