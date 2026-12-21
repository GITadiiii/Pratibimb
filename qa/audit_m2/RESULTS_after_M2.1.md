# M2 audit rerun after M2.1 hardening

Scripts in this folder were rerun unchanged against the hardened code.

| Check | Before (M2) | After (M2.1) |
|---|---|---|
| M2 audit probes meeting expectation (200 seeds) | 15 / 61 | **60 / 61** |
| HTTP attempts beyond daily cap in 100 retry-storm runs | 100 / 100 runs overshot | 0 |
| Two runners sharing one cache file, cap 1 | 2 requests | 1 request |
| M1 audit probes (unchanged contract notes in ../audit/RESULTS_after_M1.5.md) | 55 / 64 | 55 / 64 |
| Reference model vs ground truth (200 seeds) | 30,000 / 30,000 | 30,000 / 30,000 |
| Project test suite | 127 | 183 |

## The one remaining probe, by design
`Retry-After: Wed, 21 Oct 2099 07:28:00 GMT` expects a sleep of more than 60 s. Pratibimb parses the HTTP
date correctly (tested) but refuses to sleep for more than `RetryPolicy.max_retry_after` (900 s). Such a job ends
with a recorded error and is retried on the next run, instead of blocking the run for decades.
