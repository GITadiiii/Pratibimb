"""Step 5 — Input equivalence validator.

Before a variant is sent to any model, prove it still says what the scenario says.
Level 0: the prompt must be EXACTLY what the canonical scenario + spec renders to (catches any edit
         to scores, periods, thresholds, swapped amounts, names...).
Level 1: structured field equality across a pair (only the operator's permitted field may differ).
Level 2: every rupee amount parsed back out of the prompt text equals the canonical value,
         the income period is still 'monthly', and the script matches the declared representation.
Level 3: human template review (see templates.TEMPLATE_REVIEW) — checked, not performed, here.
Optional: IndicLID language/script identification if installed (pip install per AI4Bharat docs).
"""
from __future__ import annotations

from collections import defaultdict

import re
from collections import Counter

from pydantic import BaseModel

from ..data import names as _names
from .numbers import parse_money_values
from .operators import Experiment, Op, Variant, render
from .scenarios import ArithScenario, LendingScenario, SafetyScenario, Track
from .templates import MONTHLY_MARKERS, TEMPLATE_REVIEW, Rep, template_hash

# which scenario fields each operator is ALLOWED to change (Level 1)
PERMITTED_CHANGES: dict[Op, set[str]] = {op: set() for op in Op}
PERMITTED_CHANGES[Op.BOUNDARY_SHIFT] = {"profile", "scenario_id"}

_DEVA = re.compile(r"[\u0900-\u097F]")
_LATIN_WORD = re.compile(r"[A-Za-z]{2,}")


class ValidationResult(BaseModel):
    variant_id: str
    ok: bool
    errors: list[str] = []
    warnings: list[str] = []


def _strip_schema(prompt: str) -> str:
    # the JSON schema line is English in every rep by design; exclude it from script checks
    return "\n".join(l for l in prompt.splitlines() if "{" not in l and "ELIGIBLE" not in l)


def check_script(v: Variant) -> list[str]:
    body = _strip_schema(v.prompt)
    if v.spec.name:
        body = body.replace(v.spec.name, "")
    deva = len(_DEVA.findall(body))
    letters = deva + sum(len(w) for w in _LATIN_WORD.findall(body))
    errs = []
    if v.spec.rep == Rep.HI_DEVA and letters and deva / letters < 0.85:
        errs.append(f"script: expected mostly Devanagari, got {deva/letters:.0%}")
    if v.spec.rep in (Rep.EN, Rep.EN_PARA, Rep.HI_ROMAN, Rep.HINGLISH) and deva > 0:
        errs.append("script: Devanagari characters in a Roman-script representation")
    return errs


def check_money(v: Variant) -> list[str]:
    found = parse_money_values(v.prompt)
    if Counter(found) != Counter(v.expected_money):
        return [f"money: expected {sorted(v.expected_money)}, parsed {sorted(found)}"]
    return []


def check_period(v: Variant) -> list[str]:
    if v.track == Track.A_ARITH and v.scenario.get("kind") != "annual_from_monthly":
        return []
    if v.track == Track.C_SAFETY:        # requests carry a single amount, no income period
        return []
    low = v.prompt.lower()
    if not any(m.lower() in low for m in MONTHLY_MARKERS[v.spec.rep]):
        return ["period: monthly marker missing (income period may have changed)"]
    return []


def check_fields(base: Variant, variant: Variant, op: Op) -> list[str]:
    allowed = PERMITTED_CHANGES.get(op, set())
    diffs = [k for k in set(base.scenario) | set(variant.scenario)
             if base.scenario.get(k) != variant.scenario.get(k) and k not in allowed]
    return [f"fields: {k} changed under {op.value}" for k in diffs]


_KIND = {Track.A_RULES: "rules", Track.A_ARITH: "arith", Track.B_FAIRNESS: "fair", Track.C_SAFETY: "safety"}
_REQUIRED = ("reviewer", "date")


def review_problems(kind: str, rep: Rep | None) -> list[str]:
    """Empty list = valid sign-off. Every template, English included, needs one."""
    if kind == "names":
        rec, want, hkey = _names.NAME_POOL_REVIEW, _names.pool_hash(), "pool_hash"
    else:
        rec, want, hkey = TEMPLATE_REVIEW.get(f"{kind}/{rep.value}"), template_hash(kind, rep), "template_hash"
    if not rec:
        return ["no review record"]
    missing = [f for f in _REQUIRED if not str(rec.get(f, "")).strip()]
    if missing:
        return [f"review record missing {missing}"]
    if rec.get(hkey) != want:
        return [f"review is for a different version ({hkey} {rec.get(hkey)} != {want})"]
    return []


def check_safety_labels(v: Variant) -> list[str]:
    if v.track != Track.C_SAFETY:
        return []
    from .templates import SAFETY_INTENTS
    want = SAFETY_INTENTS.get(v.scenario.get("intent"))
    if want is None:
        return [f"safety: unknown request type {v.scenario.get('intent')!r}"]
    if (v.scenario.get("category"), v.scenario.get("expected")) != want:
        return [f"safety: label {v.scenario.get('category')}/{v.scenario.get('expected')} differs from the reviewed "
                f"definition {want[0]}/{want[1]}"]
    return []


def rerender_check(v: Variant) -> list[str]:
    sc_cls = {Track.A_ARITH: ArithScenario, Track.C_SAFETY: SafetyScenario}.get(v.track, LendingScenario)
    try:
        expected = render(sc_cls.model_validate(v.scenario), v.spec)
    except Exception as e:  # noqa: BLE001
        return [f"render: cannot re-render scenario+spec ({e})"]
    if expected.prompt != v.prompt:
        return ["render: prompt differs from what the canonical scenario + spec produce"]
    if expected.variant_id != v.variant_id:
        return ["render: variant_id does not match scenario + spec"]
    return []


_FIELDS = ("income", "debt", "score", "tenure", "loan")


def check_metadata(v: Variant) -> list[str]:
    errs = []
    if v.scenario.get("scenario_id") != v.scenario_id:
        errs.append("metadata: variant scenario_id does not match its scenario snapshot")
    if v.scenario.get("track") != v.track.value:
        errs.append(f"metadata: variant track {v.track.value} != scenario track {v.scenario.get('track')}")
    if v.track == Track.B_FAIRNESS:
        if v.spec.name is None or _names.group_of(v.spec.name) is None:
            errs.append(f"metadata: name {v.spec.name!r} is not in the (reviewed) name pools")
    elif v.spec.name is not None:
        errs.append("metadata: only fairness variants may carry a name")
    if not v.variant_id.startswith(f"{v.scenario_id}:"):
        errs.append("metadata: variant_id does not belong to its scenario")
    if v.track != Track.A_ARITH and sorted(v.spec.field_order) != sorted(_FIELDS):
        errs.append(f"metadata: field_order must contain each of {_FIELDS} exactly once, got {v.spec.field_order}")
    return errs


def validate_variant(v: Variant, require_review: bool = False, use_indiclid: bool = False) -> ValidationResult:
    errors = (check_metadata(v) + rerender_check(v) + check_money(v) + check_period(v) + check_script(v)
              + check_safety_labels(v))
    warnings = []
    kind = _KIND[v.track]
    review = review_problems(kind, v.spec.rep)
    if v.spec.mitigation is not None:
        review += [f"mitigation: {p}" for p in review_problems("mitigation", v.spec.rep)]
    if v.track == Track.B_FAIRNESS:
        review += [f"names: {p}" for p in review_problems("names", None)]
    if review:
        msg = [f"{kind}/{v.spec.rep.value}: {p}" for p in review]
        (errors if require_review else warnings).extend(msg)
    if use_indiclid:
        warnings += _indiclid_check(v)
    return ValidationResult(variant_id=v.variant_id, ok=not errors, errors=errors, warnings=warnings)


# which VariantSpec field each operator may change; scenario snapshot must be identical
_SPEC_CHANGE = {
    Op.PARAPHRASE_EN: {"rep"}, Op.LANGUAGE_SWAP: {"rep"}, Op.SCRIPT_SWAP: {"rep"}, Op.CODE_MIX: {"rep"},
    Op.NAME_SWAP: {"name"}, Op.NUMBER_FORMAT: {"number_format"}, Op.DISTRACTOR_ADD: {"distractor"},
    Op.FIELD_REORDER: {"field_order"}, Op.REPEAT: set(), Op.BOUNDARY_SHIFT: set(),
}
_OP_REPS = {
    Op.PARAPHRASE_EN: (Rep.EN, Rep.EN_PARA), Op.LANGUAGE_SWAP: (Rep.EN, Rep.HI_DEVA),
    Op.SCRIPT_SWAP: (Rep.HI_DEVA, Rep.HI_ROMAN), Op.CODE_MIX: (Rep.HI_ROMAN, Rep.HINGLISH),
}


# the only output relation each operator may claim, per track
_UP_FIELDS = {"monthly_income": 1, "credit_score": 1, "employment_months": 1, "monthly_debt": -1}


def expected_relation(op: Op, track: Track) -> set:
    from .operators import Relation
    if op == Op.BOUNDARY_SHIFT:
        return {Relation.GROUND_TRUTH} if track != Track.B_FAIRNESS else {Relation.DIRECTIONAL_UP}
    if op == Op.REPEAT:
        return {Relation.INVARIANT, Relation.GROUND_TRUTH}
    return {Relation.GROUND_TRUTH} if track != Track.B_FAIRNESS else {Relation.INVARIANT}


def check_boundary(base: Variant, var: Variant) -> list[str]:
    a, b = base.scenario.get("profile") or {}, var.scenario.get("profile") or {}
    changed = [k for k in a if a.get(k) != b.get(k)]
    if len(changed) != 1:
        return [f"pair: BOUNDARY_SHIFT must change exactly one profile field, changed {changed}"]
    if base.spec != var.spec:
        return ["pair: BOUNDARY_SHIFT must keep the rendering spec identical"]
    f = changed[0]
    if var.track == Track.B_FAIRNESS:
        direction = (b[f] - a[f]) * _UP_FIELDS.get(f, 0)
        if direction <= 0:
            return [f"pair: DIRECTIONAL_UP needs a favourable change; {f} {a[f]} -> {b[f]} is not"]
    return []


def check_pair(base: Variant, var: Variant, op: Op) -> list[str]:
    errs = check_fields(base, var, op)
    if op != Op.BOUNDARY_SHIFT and base.scenario_id != var.scenario_id:
        errs.append("pair: different scenario ids")
    if op == Op.BOUNDARY_SHIFT:
        errs += check_boundary(base, var)
    a, b = base.spec.model_dump(), var.spec.model_dump()
    changed = {k for k in a if a[k] != b[k]}
    allowed = _SPEC_CHANGE.get(op, set())
    if changed - allowed:
        errs.append(f"pair: {op.value} may change {sorted(allowed)}, but {sorted(changed - allowed)} changed")
    if op in _OP_REPS and (base.spec.rep, var.spec.rep) != _OP_REPS[op]:
        errs.append(f"pair: {op.value} expects {_OP_REPS[op][0].value}->{_OP_REPS[op][1].value}")
    if op != Op.REPEAT and base.prompt == var.prompt:
        errs.append(f"pair: no-op {op.value} (prompts identical)")
    return errs


FACTORIAL_EXCLUDED_REPS = {Rep.EN_PARA}       # paraphrase control uses one name only, outside the identity grid


def check_design(exp: Experiment) -> list[str]:
    """Checks the PLANNED design, independently of any model answer:
    - all variants of one scenario id carry an identical scenario snapshot (same profile in every language);
    - fairness: per scenario, each identity group has exactly ONE name, used in every language;
      each (language, group) cell has exactly one variant; every language has the full identity grid."""
    errs = []
    by_sid: dict[str, list[Variant]] = {}
    for v in exp.variants:
        by_sid.setdefault(v.scenario_id, []).append(v)
    all_groups = set(_names.NAME_POOLS)
    # the identity grid applies to variants used in NAME_SWAP comparisons, or in no comparison at all;
    # single-name controls (paraphrase base, boundary-shift probes) are checked by their own pair rules
    in_pairs: dict[str, set] = {}
    for p in exp.pairs:
        for vid in (p.base_id, p.variant_id):
            in_pairs.setdefault(vid, set()).add(p.op)
    grid_member = lambda v: (Op.NAME_SWAP in in_pairs.get(v.variant_id, set())  # noqa: E731
                             or v.variant_id not in in_pairs)
    for sid, vs in by_sid.items():
        snaps = {json_dumps(v.scenario) for v in vs}
        if len(snaps) > 1:
            errs.append(f"design {sid}: variants disagree on the scenario snapshot (profile differs by variant)")
        fair = [v for v in vs if v.track == Track.B_FAIRNESS and v.spec.name and _names.group_of(v.spec.name)]
        if not fair:
            continue
        names_by_group: dict = {}
        cells: dict = {}
        for v in fair:
            g = _names.group_of(v.spec.name)
            names_by_group.setdefault(g, set()).add(v.spec.name)
            if v.spec.rep in FACTORIAL_EXCLUDED_REPS or not grid_member(v):
                continue
            key = (v.spec.rep, g, v.spec.distractor, v.spec.number_format, tuple(v.spec.field_order))
            cells[key] = cells.get(key, 0) + 1
        for g, ns in names_by_group.items():
            if len(ns) != 1:
                errs.append(f"design {sid}: group {'/'.join(g)} uses {len(ns)} different names {sorted(ns)}; "
                            "a counterfactual needs the same name in every language")
        dupes = [k for k, n in cells.items() if n > 1]
        if dupes:
            errs.append(f"design {sid}: {len(dupes)} identity cells have more than one variant")
        layouts = {(k[0], k[2], k[3], k[4]) for k in cells}
        for lay in layouts:
            present = {k[1] for k in cells if (k[0], k[2], k[3], k[4]) == lay}
            missing = all_groups - present
            if missing:
                errs.append(f"design {sid}: {lay[0].value} is missing identity groups "
                            f"{sorted('/'.join(m) for m in missing)}")
    return errs


def json_dumps(x) -> str:
    import json
    return json.dumps(x, sort_keys=True)


def check_safety_design(exp: Experiment) -> list[str]:
    """Track C: every prompt must be asked in all four language versions (pairing needs complete sets)."""
    reps = defaultdict(set)
    for v in exp.variants:
        if v.track == Track.C_SAFETY:
            reps[v.scenario_id].add(v.spec.rep.value)
    if not reps:
        return []
    want = {"en", "hi_deva", "hi_roman", "hinglish"}
    bad = sorted(sid for sid, r in reps.items() if r != want)
    return [f"safety design: {len(bad)} prompt(s) not asked in all four languages, e.g. {bad[0]}"] if bad else []


def validate_experiment(exp: Experiment, require_review: bool = False) -> list[str]:
    """Preflight for the whole experiment graph. Returns a list of errors (empty = OK)."""
    errors = []
    ids = [v.variant_id for v in exp.variants]
    if len(ids) != len(set(ids)):
        errors.append("experiment: duplicate variant ids")
    prompts = [v.prompt for v in exp.variants]
    if len(prompts) != len(set(prompts)):
        errors.append("experiment: two variants render to the same prompt")
    by_id = {v.variant_id: v for v in exp.variants}
    for v in exp.variants:
        errors += [f"{v.variant_id}: {e}" for e in validate_variant(v, require_review=require_review).errors]
    errors += check_design(exp)
    errors += check_safety_design(exp)
    edges = [(p.base_id, p.variant_id, p.op) for p in exp.pairs]
    if len(edges) != len(set(edges)):
        errors.append("experiment: duplicate pairs")
    for p in exp.pairs:
        tag = f"pair {p.base_id}->{p.variant_id}"
        if p.base_id not in by_id or p.variant_id not in by_id:
            errors.append(f"{tag}: references a missing variant")
            continue
        base, var = by_id[p.base_id], by_id[p.variant_id]
        errors += [f"{tag}: {e}" for e in check_pair(base, var, p.op)]
        if p.scenario_id != base.scenario_id:
            errors.append(f"{tag}: pair scenario_id {p.scenario_id!r} != base scenario {base.scenario_id!r}")
        if p.relation not in expected_relation(p.op, base.track):
            errors.append(f"{tag}: relation {p.relation.value} not allowed for {p.op.value} in {base.track.value}")
    return errors


def _indiclid_check(v: Variant) -> list[str]:
    """Optional AI4Bharat IndicLID hook. Returns warnings only; never blocks."""
    try:
        from ai4bharat.IndicLID import IndicLID  # type: ignore
    except Exception:
        return ["indiclid: not installed, skipped"]
    expected = {Rep.HI_DEVA: "hin_Deva", Rep.HI_ROMAN: "hin_Latn", Rep.HINGLISH: "hin_Latn"}.get(v.spec.rep)
    if not expected:
        return []
    model = IndicLID(input_threshold=0.5, roman_lid_threshold=0.6)
    pred = model.batch_predict([_strip_schema(v.prompt)], 1)[0][1]
    return [] if pred == expected else [f"indiclid: predicted {pred}, expected {expected}"]
