# M3.4 release audit: results after M3.5

| | before (a98690c) | after |
|---|---|---|
| M3.4 audit (`audit_m34.py`) | 10 / 12 | **12 / 12** |
| Initial digest unavailable (`audit_m34_edge.py`) | 4 confirmed, 0 of 4 replay | pinned after retry: 4 of 4 replay |
| Resume after interruption (`audit_m34_resume.py`) | pass | pass (45 calls, 4 of 4 replay) |
| M3.2 audit | 22 / 22 | 22 / 22 |
| Unit tests | 282 | **284** |

Fixes: the weights digest is pinned once, before any answer (5 tries), and is the only digest any fingerprint uses;
a benchmark without a valid digest refuses to start (exit 4, nothing generated). Answers a strict run cannot
accept are quarantined in the errors table, never stored as reusable answers; a rejected answer already in the
cache is moved aside and regenerated, so a run resumes once the original model is back. Reports show reason
validity per version and the number of scenarios with valid reasons in both versions for each
self-contradiction test.
