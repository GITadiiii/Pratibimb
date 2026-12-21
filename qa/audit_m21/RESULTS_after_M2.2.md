# M2.1 audit rerun after M2.2

| Check | M2.1 | M2.2 |
|---|---|---|
| M2.1 audit probes (audit_m21.py) | 3 / 24 | **23 / 24** |
| Supplement (oversized numbers, duplicate reasons) | 1 / 4 | **4 / 4** |
| M2 audit probes | 60 / 61 | 60 / 61 |
| M1 audit probes | 55 / 64 | 55 / 64 |
| Reference model, 200 seeds | 30,000 / 30,000 | 30,000 / 30,000 |
| Project test suite | 183 | **219** |

## The one remaining probe: "Concurrent identical resume cache race"
Its fake API answers only after TWO requests meet at a `threading.Barrier(2)` (3 s timeout). The fixed runner
claims the job atomically, so only ONE request is ever sent: that request then waits at the barrier, which times
out and breaks, so the fake returns errors. The probe therefore cannot pass with a correct fix (it measures
http == 1, which our fix achieves, but its own fake fails a single request).
The intended property is covered by `tests/test_m22_regressions.py::test_two_runners_one_http_call_same_answer`:
two runners on one cache file, one HTTP call, both receive the same stored answer; plus
`test_first_write_wins_in_cache`.
