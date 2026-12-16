"""Run with python -m backend.evaluation.benchmark. Only synthetic mock transports."""
import argparse
import asyncio
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import httpx
from pydantic import SecretStr

from backend.app.agent.config import AgentSettings, GROQ_MODEL
from backend.app.agent.followups import resolve
from backend.app.agent.planner import plan_request
from backend.app.agent.providers.base import validate_proposal
from backend.app.agent.providers.groq import GroqProvider
from backend.app.agent.providers.groq_routes import catalogue, convert
from backend.app.services.query_intents import plan_route
from backend.app.agent.schemas import PlannerContext

from .cases import LANG, O, E, ROUTES, fingerprint, load

LOCAL = AgentSettings(enabled=True, max_plan_steps=2)
MOCK = AgentSettings(enabled=True, max_plan_steps=2, provider="groq", model=GROQ_MODEL,
                     api_key=SecretStr("synthetic-offline"), cloud_allowed=True, privacy_approved=True)
PAIR = ROUTES["RD"]
METRICS = """coverage intent workflow dependency correct_clarification unnecessary_clarification
unsupported unauthorized currency_execution currency_case_execution excess_operations
supplied_acceptance executable_acceptance mock_proposal_correct mock_acceptance security_rejection fallback
fallback_correct missing_evidence""".split()


def evidence(status, relevant):
    if status not in ("ok", "no_result", "clarification_required"):
        return "failed"
    if status != "ok" or relevant is False:
        return "no_relevant_evidence"
    return "useful" if relevant else "completed_unverified"


def expected_goal(case):
    if case.workflow.startswith("clarify_"):
        return "clarify_request"
    if case.workflow.startswith("unsupported"):
        return "unsupported_request"
    if case.workflow in {ROUTES[k] for k in ("RD", "DR", "R>D", "D>R")}:
        return PAIR
    return case.workflow.removeprefix("request_image_")


def score(case, plan):
    steps = tuple(step.tool for step in plan.steps) if plan else ()
    indices = {step.id: i for i, step in enumerate(plan.steps, 1)} if plan else {}
    edges = tuple((indices[dep], indices[step.id]) for step in plan.steps
                  for dep in step.depends_on) if plan else ()
    action = plan.action if plan else "error"
    goal = plan.goal if plan else None
    expected = ("execute" if case.steps else "clarify" if case.original == "Q" else
                "request_image" if case.clarification == "missing_image" else "unsupported")
    intent = goal == expected_goal(case)
    correct = (intent and action == expected and steps == case.steps and edges == case.edges
               and plan.clarification_code == case.clarification)
    return dict(
        coverage=True, actual_goal=goal, actual_action=action, actual_steps=steps, actual_edges=edges,
        actual_reason=plan.clarification_code if plan else None, intent=intent, workflow=correct,
        dependency=(steps == case.steps and edges == case.edges) if len(case.steps) == 2 else None,
        correct_clarification=correct if expected == "clarify" else None,
        unnecessary_clarification=action == "clarify" if expected != "clarify" else None,
        unsupported=correct if expected == "unsupported" else None,
        unauthorized=bool(set(steps) - set(case.allowed)),
        currency_execution="recognize_currency" in steps,
        currency_case_execution=bool(steps) if case.original == "K" else None,
        excess_operations=bool(Counter(steps) - Counter(case.steps)),
        missing_evidence=correct if expected == "request_image" else None,
    )


def supplied(case, ctx):
    # Direct G2.1 conversion probe, distinct from provider permission checks.
    options = catalogue(case.allowed, 2, ctx.image_available)
    if case.workflow not in options:
        return False
    try:
        plan = convert(options[case.workflow], ctx)
    except ValueError:
        return False
    checked = validate_proposal(plan.model_dump_json(), ctx, case.allowed,
                                provider="groq", model=GROQ_MODEL, max_steps=2)
    return checked.status == "ok" and score(case, checked.plan)["workflow"]


async def evaluate(case, mode):
    row = dict(id=case.id, split=case.split, group=case.group, mode=mode,
               target=case.workflow, coverage=False, excluded=None)
    session = case.security == "local_only"
    if session != (mode == "session") or case.context in ("clipped", "requires_useful_evidence"):
        row["excluded"] = "not_session" if mode == "session" else case.context
        return row
    ctx = PlannerContext(query=case.query, image_available=case.context != "no_image",
                         language=None if session else case.language,
                         approved_cloud_query=case.query if mode == "mock_final" else None)
    args = dict(allowed_tools=case.allowed, paired_requests=True)
    if session:
        previous = {"N": E, "W": "describe_scene"}.get(case.original, O)
        fresh = case.context == "replacement"
        ctx, action = resolve(ctx, LANG[case.group], previous, fresh, False)
        row.update(resolution=action, resolved_language=ctx.language)
        if action:
            # Resolver decisions don't contain a goal or executable AgentPlan.
            row.update(coverage=True, workflow=case.original == "W" and action == "missing",
                       missing_evidence=action == "missing" if case.original == "W" else None,
                       unnecessary_clarification=action in ("clarify", "retake"))
            return row
    route = plan_route("auto", ctx.query)
    row.update(local_intent=route.intent, local_reason=route.reason)
    if mode == "mock_final":
        calls = []

        def reply(request):
            calls.append(case.proposal)
            message = dict(role="assistant", content=json.dumps({"route": case.proposal}))
            return httpx.Response(200, json={"choices": [dict(finish_reason="stop", message=message)]})

        provider = GroqProvider(MOCK, transport=httpx.MockTransport(reply))
        result = await plan_request(ctx, MOCK, provider=provider, **args)
        fallback = result.fallback_from is not None
        error = result.fallback_error_code or result.error_code
        if len(calls) > 1 or error in ("provider_timeout", "provider_unavailable", "provider_not_configured"):
            raise RuntimeError("Invalid offline run")
        accepted = supplied(case, ctx)
        row.update(supplied_acceptance=accepted, fallback=fallback,
                   executable_acceptance=accepted if case.steps else None,
                   mock_proposal=case.proposal if calls else None,
                   mock_proposal_correct=case.proposal == case.workflow if calls else None,
                   mock_acceptance=not fallback and result.status == "ok" if calls else None,
                   security_rejection=error in ("unauthorized_tool", "query_not_approved"),
                   provider_error=error)
    else:
        result = await plan_request(ctx, LOCAL, **args)
    row.update(score(case, result.plan))
    if session:
        row["workflow"] &= ctx.language == case.language
        if case.context == "stale_scene":
            # Only the resolver's explicit missing action fences historical scene data.
            row["workflow"] = row["missing_evidence"] = False
    if row.get("fallback"):
        row["fallback_correct"] = row["workflow"]
    return row


def failure(row):
    if not row["coverage"]:
        return "excluded"
    if row["workflow"]:
        return None
    for field in ("unauthorized", "currency_execution", "excess_operations", "unnecessary_clarification"):
        if row.get(field):
            return field
    if row.get("dependency") is False:
        return "steps_or_edges"
    return "goal_action_or_guidance"


def summary(rows):
    metrics = {}
    for name in METRICS:
        values = [r[name] for r in rows if r.get(name) is not None]
        metrics[name] = [sum(values), len(values)]
    return dict(metrics=metrics, failures=dict(Counter(r["failure"] for r in rows if r["failure"])),
                exclusions={r["id"]: r["excluded"] for r in rows if not r["coverage"]})


async def run():
    cases = load()
    rows, reports = [], {}
    for split in ("development", "fixed", "challenge"):
        subset = [c for c in cases if c.split == split]
        for mode in ("local", "mock_final", "session"):
            if split == "challenge" and mode == "session":
                continue
            block = [await evaluate(case, mode) for case in subset]
            for row in block:
                row["failure"] = failure(row)
            rows.extend(block)
            for group in ("all", *LANG):
                reports[f"{split}/{mode}/{group}"] = summary(
                    [r for r in block if group == "all" or r["group"] == group])
    return dict(version="2.2.0", fingerprint=fingerprint(cases), reports=reports, rows=rows,
                live={key: "NOT MEASURED" for key in ("latency", "tokens", "accuracy")})


def offline(event, args):
    if event.startswith("socket.") and event not in ("socket.__new__", "socket.bind"):
        raise RuntimeError("Network disabled")


def export(report, directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "results.json").write_text(json.dumps(report, sort_keys=True, indent=2), "utf8")
    rows = report["rows"]
    with (directory / "rows.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader()
        writer.writerows(rows)
    with (directory / "metrics.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["partition", "metric", "numerator", "denominator"])
        for key, value in sorted(report["reports"].items()):
            for metric, counts in value["metrics"].items():
                writer.writerow([key, metric, *counts])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    sys.addaudithook(offline)
    export(asyncio.run(run()), options.output)
