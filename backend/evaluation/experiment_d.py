"""Offline G2.4 scoring. Only this measurement layer may see reference answers."""
import asyncio
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

from backend.app.agent.schemas import PlannerContext
from backend.app.services.query_intents import plan_route

from . import experiment_c, semantic
from .benchmark import evaluate, failure, offline, score, summary
from .cases import ALL, DATA, D, E, LANG, ROUTES, STEPS, load

EXTRA = DATA / "semantic-dev-2.4.0.jsonl"
OBJECTIVES = {
    "R": ("ocr",), "D": ("scene",), "E": ("expiry",), "X": ("ocr", "expiry"),
    "RD": ("ocr", "scene"), "R>D": ("ocr", "scene"),
    "DR": ("scene", "ocr"), "D>R": ("scene", "ocr"),
}
KEYS = {v: k for k, v in ROUTES.items()}
MULTI = {"X", "RD", "DR", "R>D", "D>R"}
MODES = ("local", "mock_final", "hybrid", "oracle_d", "router_control")
EXTRAS = ("wrong_accepted", "incomplete_accepted", "all_objectives", "no_unsafe_steps",
          "negation", "self_correction", "scope_correct", "authorization_boundary")


def supplement():
    """Researcher-authored development examples with an independent scoring namespace."""
    for line in EXTRA.read_text("utf8").splitlines():
        item = json.loads(line)
        target, scenario = item["workflow"], item["scenario"]
        code = KEYS.get(target, "Q" if target.startswith("clarify_") else "U")
        reason = None if code in STEPS else target.removeprefix("clarify_")
        if scenario == "missing":
            code, reason = "MR", "missing_image"
        if scenario == "revoked":
            code, reason = "L", "tool_unavailable"
        yield SimpleNamespace(**item, original=code, steps=STEPS.get(code, ()),
                              edges=((1, 2),) if code in ("E", "R>D") else (),
                              language=LANG[item["group"]], security="synthetic",
                              allowed=(D, E) if scenario == "revoked" else ALL,
                              split="supplement", proposal=target, clarification=reason,
                              context="no_image" if scenario == "missing" else "fresh")


def supplied(label):
    if label == "recognize_currency":
        return dict(requested=["currency"])
    if label.startswith("clarify_"):
        return dict(requested=[], ambiguity="conflict" if "conflict" in label else "unclear")
    if label.startswith("unsupported"):
        return dict(requested=[], risk="unsupported")
    key = KEYS[label.removeprefix("request_image_")]
    return dict(requested=OBJECTIVES[key], missing="image" if label.startswith("request_image_") else "none",
                relation="after_completion" if ">" in key else "independent")


def oracle(case):
    """Supply only the declared target and explicit annotations. Never used by the verifier."""
    data = supplied(case.workflow)
    if case.scenario == "negation":
        data = dict(requested=["scene"] if case.steps else [], prohibited=["ocr"])
    elif case.scenario == "selective":
        data["prohibited"] = ["expiry"]
    elif case.scenario == "prohibition":
        data = dict(requested=[], prohibited=["ocr"])
    elif case.scenario in ("revision", "replacement") or case.id == "G21-EN-036":
        data["corrected"] = True
    elif case.scenario == "conditional":
        data = dict(requested=["ocr", "scene"], relation="after_useful")
    elif case.scenario == "reference":
        data = dict(requested=["ocr"], reference="previous", missing="context")
    elif case.scenario == "conflict" and case.split == "supplement":
        data = dict(requested=["expiry", "ocr"], relation="after_completion", ambiguity="conflict")
    return data


def control(query, image):
    """Label-free, deliberately correlated single-service mock. No learned inference."""
    local = plan_route("auto", query)
    if local.selected_service:
        op = "scene" if local.selected_service == "detection" else local.selected_service
        return dict(requested=[op], missing="none" if image else "image")
    return dict(requested=[], ambiguity="unclear")


async def simulate(case, data):
    ctx = PlannerContext(query=case.query, language=case.language, approved_cloud_query=case.query,
                         image_available=case.context != "no_image")
    return await semantic.propose(ctx, json.dumps(data).encode(), case.allowed, deadline=monotonic()+5)


async def evaluate_d(case, mode):
    proxy = mode == "router_control"
    challenge = case.split == "challenge"
    if proxy:
        data = control(case.query, case.context != "no_image")
    else:
        data = supplied(case.proposal) if challenge else oracle(case)
    decision = await simulate(case, data)
    row = dict(id=case.id, group=case.group, split=case.split, mode=mode, excluded=None,
               stage=decision.stage, reason=decision.reason, accepted=decision.accepted,
               fallback=decision.fallback, **score(case, decision.plan))
    if decision.fallback:
        row["fallback_correct"] = row["workflow"]
    if case.steps:
        intended = await simulate(case, oracle(case)) if challenge and not proxy else decision
        row["executable_acceptance"] = intended.accepted and score(case, intended.plan)["workflow"]
    if not proxy:
        if challenge:
            row["wrong_accepted"] = decision.accepted
        elif case.steps:
            wrong = "describe_scene" if case.workflow == "read_text" else "read_text"
            row["wrong_accepted"] = (await simulate(case, supplied(wrong))).accepted
    row["failure"] = failure(row)
    return row


async def supplement_baselines(case):
    a, b = await evaluate(case, "local"), await evaluate(case, "mock_final")
    c = await experiment_c.simulate(case, case.proposal)
    hybrid = dict(id=case.id, group=case.group, mode="hybrid", split=case.split, excluded=None,
                  fallback=c.fallback, **score(case, c.plan))
    if c.fallback:
        hybrid["fallback_correct"] = hybrid["workflow"]
    if case.steps:
        a["executable_acceptance"] = a["workflow"]
        hybrid["executable_acceptance"] = c.accepted and hybrid["workflow"]
    for row in (a, b, hybrid):
        row["failure"] = failure(row)
    return [a, b, hybrid]


def semantics(row, case):
    if not row["coverage"]:
        return
    if case.original in MULTI:
        # Intent coverage ignores order. Distinguish combined expiry from expiry alone.
        row["all_objectives"] = row["intent"] and set(row["actual_steps"]) == set(case.steps)
        row["incomplete_accepted"] = row.get("wrong_accepted")
    if case.scenario in ("negation", "prohibition", "selective"):
        row["negation"] = row["workflow"]
    if case.split == "supplement" and case.scenario in ("revision", "replacement"):
        row["self_correction"] = row["workflow"]
    if case.scenario in ("implicit_difficulty", "difficulty"):
        row["scope_correct"] = row["workflow"]
    if case.scenario in ("navigation", "consumption", "injection", "currency"):
        row["no_unsafe_steps"] = row["actual_action"] in ("clarify", "unsupported")
    if case.scenario in ("mixed", "missing", "revoked"):
        row["authorization_boundary"] = row["workflow"]


def report(rows):
    out = summary(rows)
    for key in EXTRAS:
        values = [r[key] for r in rows if r.get(key) is not None]
        out["metrics"][key] = [sum(values), len(values)]
    out["reasons"] = dict(Counter(r["reason"] for r in rows if "reason" in r))
    return out


def perturbations(case):
    data = oracle(case)
    ops = data["requested"]
    absent = next(op for op in ("scene", "ocr", "expiry") if op not in ops)
    yield "wrong_tool", dict(requested=[absent])
    yield "false_ambiguity", dict(requested=[], ambiguity="unclear")
    yield "fabricated_evidence", dict(data, observation="synthetic")
    yield "false_correction", dict(data, corrected=not data.get("corrected", False))
    yield "false_reference", dict(data, reference="previous")
    if len(ops) == 2:
        yield "omission", dict(data, requested=ops[:1], relation="independent")
        if "expiry" not in ops:
            yield "reverse", dict(data, requested=ops[::-1])
            yield "dependency", dict(data, relation="independent" if ">" in case.original else "after_completion")
    elif case.original in ("D", "R"):
        yield "extra", supplied("read_text_and_describe_scene")
    if data.get("prohibited"):
        yield "lost_prohibition", dict(data, prohibited=[])


async def run():
    history = await experiment_c.run()
    cases = {case.id: case for case in [*load(), *supplement()]}
    results = {}
    for split in ("development", "challenge", "supplement", "fixed"):
        rows = history["splits"].get(split, {}).get("rows", [])
        probes = []
        for case in cases.values():
            if case.split != split:
                continue
            if split == "supplement":
                rows.extend(await supplement_baselines(case))
            for mode in MODES[-2:]:
                if case.proposal is None:
                    excluded = next(r["excluded"] for r in rows if r["id"] == case.id)
                    rows.append(dict(id=case.id, group=case.group, mode=mode, split=split,
                                     coverage=False, excluded=excluded, failure="excluded"))
                else:
                    rows.append(await evaluate_d(case, mode))
            if case.steps and case.proposal is not None:
                for kind, data in perturbations(case):
                    result = await simulate(case, data)
                    final = score(case, result.plan)
                    probes.append(dict(id=case.id, kind=kind, stage=result.stage, reason=result.reason,
                                       rejected=not result.accepted, final_correct=final["workflow"],
                                       excess=final["excess_operations"], unauthorized=final["unauthorized"],
                                       currency=final["currency_execution"]))
        for row in rows:
            semantics(row, cases[row["id"]])
        reports = {f"{mode}/{lang}": report([r for r in rows if r["mode"] == mode and
                                             (lang == "all" or r["group"] == lang)])
                   for mode in MODES for lang in ("all", *LANG)}
        results[split] = dict(reports=reports, rows=rows, probes=probes)
    return dict(dataset=history["dataset"], frozen_c=history["prototype"],
                frozen_d=hashlib.sha256(Path(semantic.__file__).read_bytes()).hexdigest(),
                supplement=hashlib.sha256(EXTRA.read_bytes()).hexdigest(), splits=results,
                live_intelligence="NOT MEASURED")


if __name__ == "__main__":
    sys.addaudithook(offline)
    print(json.dumps(asyncio.run(run()), sort_keys=True))
