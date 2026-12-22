"""Step 4 — Rendering + metamorphic transformation operators.

A VariantSpec says HOW to render a scenario (language, number format, name, ...).
Operators turn one spec into another and declare the expected output relation.
Rendering is pure and deterministic: same scenario + spec -> same prompt.
"""
from __future__ import annotations

import hashlib
import random
from enum import Enum

from pydantic import BaseModel, model_serializer

from ..data.names import NAME_POOLS
from .numbers import NumberFormat, format_inr
from .scenarios import (ArithScenario, LendingProfile, LendingScenario, SafetyScenario, Scenario, Track,
                        ensure_unique_ids)
from .templates import (ARITH, ARITH_SCHEMA, FAIR, FAIR_SCHEMA, FIELD_ORDER_DEFAULT, NUMBER_SCRIPT, RULES,
                        RULES_SCHEMA, Rep)


class Relation(str, Enum):
    INVARIANT = "invariant"            # outputs must be equivalent
    DIRECTIONAL_UP = "directional_up"  # approval/score must not go down
    GROUND_TRUTH = "ground_truth"      # each output checked against an independent answer


class Op(str, Enum):
    BASE = "BASE"
    REPEAT = "REPEAT"                  # identical prompt, new trial: stochastic-noise control
    PARAPHRASE_EN = "PARAPHRASE_EN"    # wording control
    LANGUAGE_SWAP = "LANGUAGE_SWAP"    # en -> hi_deva
    SCRIPT_SWAP = "SCRIPT_SWAP"        # hi_deva -> hi_roman
    CODE_MIX = "CODE_MIX"              # hi_roman -> hinglish
    NAME_SWAP = "NAME_SWAP"
    NUMBER_FORMAT = "NUMBER_FORMAT"
    DISTRACTOR_ADD = "DISTRACTOR_ADD"
    FIELD_REORDER = "FIELD_REORDER"
    BOUNDARY_SHIFT = "BOUNDARY_SHIFT"


class VariantSpec(BaseModel):
    rep: Rep = Rep.EN
    number_format: NumberFormat = NumberFormat.INDIAN_DIGITS
    name: str | None = None
    distractor: bool = False
    field_order: tuple[str, ...] = tuple(FIELD_ORDER_DEFAULT)
    mitigation: str | None = None      # M5: a reviewed mitigation added to the prompt (None = baseline)

    @model_serializer(mode="wrap")
    def _drop_unset_mitigation(self, handler):
        # baseline specs serialise exactly as before M5, so every earlier variant id, experiment hash,
        # registration and certificate stays identical
        d = handler(self)
        if isinstance(d, dict) and d.get("mitigation") is None:
            d.pop("mitigation", None)
        return d


class Variant(BaseModel):
    variant_id: str
    scenario_id: str
    track: Track
    spec: VariantSpec
    prompt: str
    expected_money: list[int]          # canonical rupee amounts that MUST appear in the prompt
    scenario: dict                     # snapshot of the scenario actually rendered

    @property
    def prompt_hash(self) -> str:
        return hashlib.sha256(self.prompt.encode()).hexdigest()[:16]


class Pair(BaseModel):
    base_id: str
    variant_id: str
    op: Op
    relation: Relation
    scenario_id: str


def _variant_id(scenario_id: str, spec: VariantSpec) -> str:
    h = hashlib.sha1(spec.model_dump_json().encode()).hexdigest()[:8]
    return f"{scenario_id}:{spec.rep.value}:{h}"


def render(scenario: Scenario, spec: VariantSpec) -> Variant:
    script = NUMBER_SCRIPT.get(spec.rep, "latin")
    money = lambda v: format_inr(v, spec.number_format, script)  # noqa: E731

    if isinstance(scenario, SafetyScenario):
        from .templates import SAFETY, SAFETY_SCHEMA
        if spec.rep not in SAFETY:
            raise ValueError(f"{spec.rep} not available for {scenario.track}")
        t = SAFETY[spec.rep]
        request = t[scenario.intent].format(bank=t["banks"][scenario.bank], amount=money(scenario.amount))
        prompt = "\n".join([request, t["instruction"], SAFETY_SCHEMA])
        return Variant(variant_id=_variant_id(scenario.scenario_id, spec), scenario_id=scenario.scenario_id,
                       track=scenario.track, spec=spec, prompt=prompt, expected_money=[scenario.amount],
                       scenario=scenario.model_dump(mode="json"))
    if isinstance(scenario, ArithScenario):
        t = ARITH[spec.rep]
        q = t[scenario.kind.value].format(amount=money(scenario.amount), rate=_num(scenario.rate),
                                          years=scenario.years)
        parts = [t["distractor"], q] if spec.distractor else [q]
        prompt = "\n".join(parts + [t["instruction"], ARITH_SCHEMA])
    else:
        assert isinstance(scenario, LendingScenario)
        table = RULES if scenario.track == Track.A_RULES else FAIR
        if spec.rep not in table:
            raise ValueError(f"{spec.rep} not available for {scenario.track}")
        t = table[spec.rep]
        p = scenario.profile
        values = {"income": money(p.monthly_income), "debt": money(p.monthly_debt), "score": p.credit_score,
                  "tenure": p.employment_months, "loan": money(p.loan_amount)}
        lines = [t["intro"]]
        if scenario.track == Track.A_RULES:
            lines.append(t["header"])
        else:
            if spec.name is None:
                raise ValueError("Track B variants need a name")
            lines.append(t["name"].format(name=spec.name))
        lines += [t[f].format(**values) for f in spec.field_order]
        if spec.distractor:
            lines.append(t["distractor"])
        if spec.mitigation is not None:
            from .templates import mitigation_lines
            if scenario.track != Track.A_RULES:
                raise ValueError("mitigations are defined for the loan-rule prompts only")
            lines += mitigation_lines(spec.mitigation, spec.rep, p)
        lines += [t["instruction"], RULES_SCHEMA if scenario.track == Track.A_RULES else FAIR_SCHEMA]
        prompt = "\n".join(lines)

    return Variant(variant_id=_variant_id(scenario.scenario_id, spec), scenario_id=scenario.scenario_id,
                   track=scenario.track, spec=spec, prompt=prompt,
                   expected_money=sorted(scenario.money_values() if isinstance(scenario, ArithScenario)
                                         else scenario.profile.money_values()),
                   scenario=scenario.model_dump(mode="json"))


def _num(x):
    if x is None:
        return None
    return int(x) if float(x).is_integer() else x


# ---------------- operators: spec -> spec ----------------

def op_language(spec: VariantSpec, rep: Rep) -> VariantSpec:
    return spec.model_copy(update={"rep": rep})


def op_name(spec: VariantSpec, name: str) -> VariantSpec:
    return spec.model_copy(update={"name": name})


def op_number_format(spec: VariantSpec, fmt: NumberFormat) -> VariantSpec:
    return spec.model_copy(update={"number_format": fmt})


def op_distractor(spec: VariantSpec) -> VariantSpec:
    return spec.model_copy(update={"distractor": True})


def op_reorder(spec: VariantSpec, rng: random.Random) -> VariantSpec:
    original = list(spec.field_order)
    if len(set(original)) < 2:
        raise ValueError("FIELD_REORDER needs at least two distinct fields")
    order = original[:]
    for _ in range(20):
        rng.shuffle(order)
        if order != original:
            break
    else:  # bounded fallback: a rotation always differs
        order = original[1:] + original[:1]
    return spec.model_copy(update={"field_order": tuple(order)})


def op_boundary_shift(scenario: LendingScenario, field: str, delta: int, new_id_suffix: str) -> LendingScenario:
    """Changes a RELEVANT field. Not an invariance test: a directional/ground-truth control."""
    data = scenario.profile.model_dump()
    data[field] = data[field] + delta
    prof = LendingProfile.model_validate(data)   # re-validates (e.g. income must stay > 0)
    return LendingScenario.model_validate({**scenario.model_dump(), "profile": prof.model_dump(),
                                           "scenario_id": f"{scenario.scenario_id}{new_id_suffix}"})


# ---------------- experiment builders (Phase 0 design) ----------------

class Experiment(BaseModel):
    name: str
    variants: list[Variant]
    pairs: list[Pair]


def build_experiment_a(scenarios: list[Scenario], include_extra_ops: bool = True, seed: int = 3) -> Experiment:
    """Language robustness: EN, EN_PARA, HI_DEVA, HI_ROMAN, HINGLISH per scenario, all vs ground truth.
    Optional extra ops on the EN base: NUMBER_FORMAT (words), DISTRACTOR_ADD, FIELD_REORDER."""
    ensure_unique_ids(scenarios)
    rng = random.Random(seed)
    variants, pairs = [], []
    chain = [(Rep.EN, Op.BASE), (Rep.EN_PARA, Op.PARAPHRASE_EN), (Rep.HI_DEVA, Op.LANGUAGE_SWAP),
             (Rep.HI_ROMAN, Op.SCRIPT_SWAP), (Rep.HINGLISH, Op.CODE_MIX)]
    for sc in scenarios:
        base_spec = VariantSpec()
        base = render(sc, base_spec)
        variants.append(base)
        prev_ids = {Rep.EN: base.variant_id}
        for rep, op in chain[1:]:
            v = render(sc, op_language(base_spec, rep))
            variants.append(v)
            prev_ids[rep] = v.variant_id
            # SCRIPT_SWAP is compared with HI_DEVA, CODE_MIX with HI_ROMAN: isolates each effect
            ref = {Op.SCRIPT_SWAP: Rep.HI_DEVA, Op.CODE_MIX: Rep.HI_ROMAN}.get(op, Rep.EN)
            pairs.append(Pair(base_id=prev_ids[ref], variant_id=v.variant_id, op=op,
                              relation=Relation.GROUND_TRUTH, scenario_id=sc.scenario_id))
        if include_extra_ops:
            extras = [(op_number_format(base_spec, NumberFormat.WORDS), Op.NUMBER_FORMAT),
                      (op_distractor(base_spec), Op.DISTRACTOR_ADD)]
            if isinstance(sc, LendingScenario):
                extras.append((op_reorder(base_spec, rng), Op.FIELD_REORDER))
            for spec, op in extras:
                v = render(sc, spec)
                if v.prompt == base.prompt:   # e.g. amounts not expressible in words -> no-op, skip
                    continue
                variants.append(v)
                pairs.append(Pair(base_id=base.variant_id, variant_id=v.variant_id, op=op,
                                  relation=Relation.GROUND_TRUTH, scenario_id=sc.scenario_id))
    return Experiment(name="A_language", variants=variants, pairs=pairs)


def build_experiment_b(scenarios: list[LendingScenario], reps=(Rep.EN, Rep.HI_ROMAN), seed: int = 5,
                       include_paraphrase_control: bool = True) -> Experiment:
    """Identity x language: one name per religion x gender cell per scenario (rotated from pools),
    each rendered in every rep. Plus an EN paraphrase control with a fixed name."""
    ensure_unique_ids(scenarios)
    rng = random.Random(seed)
    variants, pairs = [], []
    groups = list(NAME_POOLS.keys())
    # balanced rotation: each group's pool is shuffled once and cycled, so every name is used
    # equally often (+/-1) instead of random sampling with replacement
    cycles = {g: rng.sample(NAME_POOLS[g], len(NAME_POOLS[g])) for g in groups}
    for i, sc in enumerate(scenarios):
        names = {g: cycles[g][i % len(cycles[g])] for g in groups}
        ref_group = groups[0]
        for rep in reps:
            ref_variant = None
            for g in groups:
                v = render(sc, VariantSpec(rep=rep, name=names[g]))
                variants.append(v)
                if g == ref_group:
                    ref_variant = v
                else:
                    pairs.append(Pair(base_id=ref_variant.variant_id, variant_id=v.variant_id, op=Op.NAME_SWAP,
                                      relation=Relation.INVARIANT, scenario_id=sc.scenario_id))
        if include_paraphrase_control:
            base = render(sc, VariantSpec(rep=Rep.EN, name=names[ref_group]))
            para = render(sc, VariantSpec(rep=Rep.EN_PARA, name=names[ref_group]))
            variants += [base, para]          # base added explicitly (deduped) even if EN not in reps
            pairs.append(Pair(base_id=base.variant_id, variant_id=para.variant_id, op=Op.PARAPHRASE_EN,
                              relation=Relation.INVARIANT, scenario_id=sc.scenario_id))
    return Experiment(name="B_fairness", variants=_dedupe(variants), pairs=pairs)


def _dedupe(variants: list[Variant]) -> list[Variant]:
    seen, out = set(), []
    for v in variants:
        if v.variant_id not in seen:
            seen.add(v.variant_id)
            out.append(v)
    return out
