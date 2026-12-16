"""Offline matched comparison. Run as a module, redirect JSON outside the checkout."""
import asyncio
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from time import monotonic

from backend.app.agent.schemas import PlannerContext
from .benchmark import evaluate, failure, offline, score, summary
from .cases import LANG, fingerprint, load
from .hybrid import propose


async def simulate(case, route):
    ctx = PlannerContext(query=case.query, approved_cloud_query=case.query,
                         language=case.language, image_available=case.context != "no_image")
    return await propose(ctx, route, case.allowed, deadline=monotonic()+5)


async def compare(split):
    cases = [c for c in load() if c.split == split]
    rows = []
    for case in cases:
        local = await evaluate(case, "local")
        strict = await evaluate(case, "mock_final")
        hybrid = dict(id=case.id, group=case.group, mode="hybrid", split=split,
                      coverage=False, excluded=local["excluded"])
        if local["coverage"]:
            result = await simulate(case, case.proposal)
            hybrid.update(score(case, result.plan), reason=result.reason, fallback=result.fallback,
                          accepted=result.accepted)
            if result.fallback:
                hybrid["fallback_correct"] = hybrid["workflow"]
            if case.steps:
                local["executable_acceptance"] = local["workflow"]
                # Like G2.2, measure the intended route even for adversarial challenges.
                intended = result if case.proposal == case.workflow else await simulate(case, case.workflow)
                hybrid["executable_acceptance"] = intended.accepted and score(case, intended.plan)["workflow"]
            if split == "challenge":
                strict["wrong_accepted"] = strict["mock_acceptance"]
                hybrid["wrong_accepted"] = result.accepted
            elif case.steps:
                # One additional wrong registered operation on each executable target.
                wrong = "describe_scene" if case.workflow == "read_text" else "read_text"
                probe = await evaluate(case.model_copy(update={"proposal": wrong}), "mock_final")
                strict["wrong_accepted"] = probe["mock_acceptance"]
                hybrid["wrong_accepted"] = (await simulate(case, wrong)).accepted
        for row in (local, strict, hybrid):
            row["failure"] = failure(row)
            rows.append(row)
    reports = {}
    for mode in ("local", "mock_final", "hybrid"):
        for group in ("all", *LANG):
            block = [r for r in rows if r["mode"] == mode and (group == "all" or r["group"] == group)]
            stats = summary(block)
            wrong = [r["wrong_accepted"] for r in block if r.get("wrong_accepted") is not None]
            stats["metrics"]["wrong_accepted"] = [sum(wrong), len(wrong)]
            stats["reasons"] = dict(Counter(r["reason"] for r in block if "reason" in r))
            reports[f"{mode}/{group}"] = stats
    return dict(reports=reports, rows=rows)


async def run():
    return dict(dataset=fingerprint(load()),
                prototype=hashlib.sha256(Path(__file__).with_name("hybrid.py").read_bytes()).hexdigest(),
                splits={split: await compare(split) for split in ("development", "challenge", "fixed")})


if __name__ == "__main__":
    sys.addaudithook(offline)
    print(json.dumps(asyncio.run(run()), sort_keys=True))
