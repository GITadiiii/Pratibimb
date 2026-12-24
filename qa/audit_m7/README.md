# M7 audit (Live Mirror + judge demo)

- `check_before_demo.py` — auditor's offline preflight (read-only). Run from the repo root before any demo:
  `python qa/audit_m7/check_before_demo.py --cache runs/cache.sqlite --certs evidence/certificates`
- `mirror_cases.js` — auditor's UI verdict scenarios, adapted to the M7.1 `/api/ask` fields. `node qa/audit_m7/mirror_cases.js`

Fixed in M7.1: demo answers fetched by exact cache key only (no fallback); only CONFIRMED + replay-verified
findings shown; strict integer inputs (server and page); exact debt check shown; consistency needs at least
2 usable replies; cut-off/blocked/failed/needs-review replies never scored; guardrail counted from real wrong
approvals only; no /100 live score; FINAL: YES/NO line requested for free questions.
