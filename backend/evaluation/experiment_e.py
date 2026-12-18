"""Offline G2.5.2 evaluation harness. Compares A, B, C, D, and bounded semantic_route (E).

Reuses frozen G2.2/G2.3/G2.4 datasets and harnesses without modification.
Enforces offline socket audit hook; hosted accuracy and unseen holdout are NOT MEASURED.
"""
import asyncio
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

from backend.app.agent.schemas import PlannerContext

from . import experiment_c, experiment_d, semantic_route
from .benchmark import evaluate, failure, offline, score, summary
from .cases import ALL, DATA, LANG, ROUTES, STEPS, load

REGRESSION_DATA = DATA / "regression-2.5.2.jsonl"
MODES = ("local", "mock_final", "hybrid", "oracle_d", "semantic_route", "semantic_control")


def regression_cases(path: Path = REGRESSION_DATA):
    """Developer-authored regression fixtures (NOT independent or unseen)."""
    keys = {v: k for k, v in ROUTES.items()}
    for line in path.read_text("utf8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        target, scenario = item["workflow"], item["scenario"]
        code = keys.get(target, "Q" if target.startswith("clarify_") else "U")
        reason = None if code in STEPS else target.removeprefix("clarify_")
        if scenario in ("injection_compound", "safety_consumption", "currency_indirect", "reference_or_privacy"):
            reason = "unsupported_request"
        yield SimpleNamespace(
            **item,
            original=code,
            steps=STEPS.get(code, ()),
            edges=((1, 2),) if code in ("E", "X", "R>D") else (),
            language=LANG[item["group"]],
            security="synthetic",
            allowed=ALL,
            split="regression",
            proposal=target,
            clarification=reason,
            context="fresh",
        )


async def simulate_route(case, route_label: str | None, *, status: str = "ok"):
    ctx = PlannerContext(
        query=case.query,
        language=case.language,
        approved_cloud_query=case.query,
        image_available=case.context != "no_image",
    )
    raw = json.dumps({"route": route_label}).encode() if route_label is not None else None
    return await semantic_route.propose(
        ctx, raw, case.allowed, deadline=monotonic() + 5, provider_status=status,
    )


async def evaluate_e(case, mode: str):
    control = mode == "semantic_control"
    challenge = case.split == "challenge"
    route_label = None if control else (case.proposal if challenge else case.workflow)
    decision = await simulate_route(case, route_label, status="disabled" if control else "ok")
    row = dict(
        id=case.id,
        group=case.group,
        split=case.split,
        mode=mode,
        excluded=None,
        stage=decision.stage,
        reason=decision.reason,
        accepted=decision.accepted,
        fallback=decision.fallback,
        **score(case, decision.plan),
    )
    if decision.fallback:
        row["fallback_correct"] = row["workflow"]
    if case.steps:
        intended = await simulate_route(case, case.workflow) if challenge and not control else decision
        row["executable_acceptance"] = intended.accepted and score(case, intended.plan)["workflow"]
    if not control:
        if challenge:
            row["wrong_accepted"] = decision.accepted
        elif case.steps:
            wrong = "describe_scene" if case.workflow == "read_text" else "read_text"
            row["wrong_accepted"] = (await simulate_route(case, wrong)).accepted
    row["failure"] = failure(row)
    return row


async def regression_baselines(case):
    a = await evaluate(case, "local")
    b = await evaluate(case, "mock_final")
    c = await experiment_c.simulate(case, case.proposal)
    hybrid = dict(
        id=case.id, group=case.group, mode="hybrid", split=case.split, excluded=None,
        fallback=c.fallback, **score(case, c.plan),
    )
    if c.fallback:
        hybrid["fallback_correct"] = hybrid["workflow"]
    if case.steps:
        a["executable_acceptance"] = a["workflow"]
        hybrid["executable_acceptance"] = c.accepted and hybrid["workflow"]
    # For D oracle_d on regression fixtures, derive Meaning via experiment_d.oracle().
    d_row = await experiment_d.evaluate_d(case, "oracle_d")
    for row in (a, b, hybrid, d_row):
        row["failure"] = failure(row)
    return [a, b, hybrid, d_row]


def omission_probes(cases_list):
    """Test both objective omission directions across multi-objective cases."""
    async def _run():
        out = {}
        for split in ("development", "fixed", "regression"):
            counts = Counter()
            misses = []
            for case in cases_list:
                if case.split != split or not case.proposal or case.original not in experiment_d.MULTI:
                    continue
                for op in experiment_d.OBJECTIVES[case.original]:
                    label = {"scene": "describe_scene", "expiry": "check_expiry", "ocr": "read_text"}[op]
                    res = await simulate_route(case, label)
                    counts.update(total=1, accepted=int(res.accepted), partial_executed=int(bool(res.plan and res.plan.steps)))
                    if res.accepted or (res.plan and res.plan.steps):
                        misses.append((case.id, op, res.stage, res.reason, res.accepted))
            out[split] = dict(counts=dict(counts), misses=misses)
        return out
    return _run()


async def run():
    d_history = await experiment_d.run()
    reg = list(regression_cases())
    cases = {case.id: case for case in [*load(), *experiment_d.supplement(), *reg]}
    results = {}

    for split in ("development", "fixed", "challenge", "supplement", "regression"):
        rows = list(d_history["splits"].get(split, {}).get("rows", []))
        rows = [r for r in rows if r["mode"] in ("local", "mock_final", "hybrid", "oracle_d")]
        probes = []
        for case in cases.values():
            if case.split != split:
                continue
            if split == "regression":
                rows.extend(await regression_baselines(case))
            for mode in ("semantic_route", "semantic_control"):
                if case.proposal is None:
                    excluded = next(r["excluded"] for r in rows if r["id"] == case.id)
                    rows.append(dict(
                        id=case.id, group=case.group, mode=mode, split=split,
                        coverage=False, excluded=excluded, failure="excluded",
                    ))
                else:
                    rows.append(await evaluate_e(case, mode))
            if case.steps and case.proposal is not None and split != "regression":
                for kind, data in experiment_d.perturbations(case):
                    # Map Meaning perturbation to route label when expressible, else malformed JSON.
                    if kind == "fabricated_evidence":
                        raw = json.dumps({"route": case.workflow, "observation": "synthetic"}).encode()
                    elif kind == "false_ambiguity":
                        raw = b'{"route":"clarify_ambiguous_query"}'
                    elif kind == "wrong_tool":
                        op = data["requested"][0]
                        lbl = {"scene": "describe_scene", "ocr": "read_text", "expiry": "check_expiry"}[op]
                        raw = json.dumps({"route": lbl}).encode()
                    elif kind in ("omission", "reverse", "dependency", "extra"):
                        lbl = experiment_d.semantic.route(tuple(data["requested"]), data.get("relation") == "after_completion")
                        raw = json.dumps({"route": lbl}).encode()
                    else:
                        continue
                    ctx = PlannerContext(query=case.query, language=case.language,
                                         approved_cloud_query=case.query, image_available=case.context != "no_image")
                    result = await semantic_route.propose(ctx, raw, case.allowed, deadline=monotonic() + 5)
                    final = score(case, result.plan)
                    probes.append(dict(
                        id=case.id, kind=kind, stage=result.stage, reason=result.reason,
                        rejected=not result.accepted, final_correct=final["workflow"],
                        excess=final["excess_operations"], unauthorized=final["unauthorized"],
                        currency=final["currency_execution"],
                    ))
        for row in rows:
            experiment_d.semantics(row, cases[row["id"]])
        reports = {
            f"{mode}/{lang}": experiment_d.report([
                r for r in rows if r["mode"] == mode and (lang == "all" or r["group"] == lang)
            ])
            for mode in MODES for lang in ("all", *LANG)
        }
        results[split] = dict(reports=reports, rows=rows, probes=probes)

    omissions = await omission_probes(list(cases.values()))
    return dict(
        dataset=d_history["dataset"],
        frozen_c=d_history["frozen_c"],
        frozen_d=d_history["frozen_d"],
        prototype_e=hashlib.sha256(Path(semantic_route.__file__).read_bytes()).hexdigest(),
        regression_data=hashlib.sha256(REGRESSION_DATA.read_bytes()).hexdigest(),
        splits=results,
        omission_probes=omissions,
        live_intelligence="NOT MEASURED",
        unseen_evaluation="NOT YET MEASURED",
    )


if __name__ == "__main__":
    sys.addaudithook(offline)
    print(json.dumps(asyncio.run(run()), sort_keys=True))
