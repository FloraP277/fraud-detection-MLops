| concurrent users | req/s | p50 ms | p95 ms | p99 ms | failures / requests |
|---|---|---|---|---|---|
| 1 | 229 | 4 | 5 | 7 | 0 / 6865 |
| 5 | 170 | 29 | 43 | 51 | 0 / 5096 |
| 10 | 158 | 62 | 89 | 100 | 0 / 4750 |
| 20 | 153 | 130 | 170 | 190 | 0 / 4607 |

Hardware: 2 vCPU (Intel(R) Xeon(R) Processor @ 2.30GHz), 1 uvicorn worker, no GPU.
