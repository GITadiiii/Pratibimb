# M3.2 audit: results after M3.3

| | before (b80348d) | after M3.3 |
|---|---|---|
| New M3.2 audit | 9 / 22 | **22 / 22** |
| M3.1 audit | 31 / 33 (2 script errors) | same 2 script errors only |
| M3 audit, updated expectations | 31 / 31 | 31 / 31 |
| Reference loop | 30,000 prompts, 0 wrong | same |
| Unit tests | 272 | **277** (5 new in `tests/test_m33_regressions.py`) |

Fixes: Ollama weights digest validated (64 hex), stored in full, read for EVERY answer (a re-pull mid-run is
visible) and required for any Ollama finding (missing / invalid / changed digest = unverifiable, not certified);
loop detection on the exact diagnostic (case-insensitive), unrelated errors stay retryable infrastructure, the
provider's message kept as the stored reply; reason codes need exactly one PASS/FAIL per rule, incomplete or
conflicting reasoning is "invalid", never counted as a contradiction; `A:contradiction-<version>` hypotheses
(English minus each version, paired per scenario, in the BH family, certifiable with examples); no paraphrase
calibration = no certified score finding (never a silent zero threshold); confirmation manifest committed
write-once in the database and checked by replay; script/code-mix vs paraphrase examples show the control pair.
