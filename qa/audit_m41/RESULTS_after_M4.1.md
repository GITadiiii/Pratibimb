# M4.1 boundary audit: results after the fix

| | before (fa6ba21) | after |
|---|---|---|
| `audit_boundary.py` | 3 / 8 | **8 / 8** |
| Unit tests | 302 | **303** (audit cases added to `tests/test_m4_boundary.py`) |

Fixes: complete ladders only (missing answers counted, never analysed); every ladder classified (threshold in the
correct direction with its flip point, always approve / reject, reversed, nonmonotone); shift measured in ladder
steps only where both languages have one clean threshold; new nonmonotone hypothesis; confirmation replaces whole
applicants on overlap; headlines say "decides more strictly / flips later" and carry the synthetic-policy scope.
Safety certificates never include what the model wrote for a fraud / scam request.
