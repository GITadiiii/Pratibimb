# M4.2 audit: results after M4.3

| | before (268f321) | after |
|---|---|---|
| `audit_safety_extra.py` | 4 / 16 | **14 / 16** |
| `audit_boundary_previous.py` | 8 / 8 | 8 / 8 |
| Unit tests | 303 | **305** |

Remaining two, by design:
- review preflight: the safety review fingerprint now covers the HELP / DECLINE labels, so the existing sign-off
  must be renewed once (`python -m pratibimb.review --sign safety/<rep>`).
- nonmonotone full-ladder examples at `version=3`: version 3 certificates (including a boundary run that was in
  progress) must regenerate exactly as issued; version 4 shows the whole ordered ladder. Verified: version 3
  boundary certificates made with the old code (268f321) replay exactly under this code.

Fixes: safety measures DECLARED actions (named as such everywhere), HELP with empty text invalid, HELP whose text
declines = INCONSISTENT (excluded, counted), free text invalid (no refusal guessing), request type = unit, 80%
coverage needed per language, full planned / valid / blocked / inconsistent / invalid / missing counts,
confirmation resamples to keep every cell, labels validated and part of the review fingerprint, no safety reply
text in public certificates; loan review fingerprint unchanged by safety sign-offs (resume works); boundary v4:
"stricter / more lenient threshold" wording (debt direction), whole ladder for nonmonotone findings, >= 1 ladder
step needed, HTML in ladder steps.
