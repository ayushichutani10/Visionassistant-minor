"""G2.2 release checks. No production inference or network access."""
import asyncio
import csv
import hashlib
import json
from collections import Counter

import httpx
import pytest
from pydantic import ValidationError

from backend.app.agent.schemas import AgentPlan, PlanStep, ToolArguments
from backend.evaluation import benchmark as bench
from backend.evaluation.cases import Case, LANG, fingerprint, load, unique, validate


@pytest.fixture(scope="module")
def cases():
    return load()


def test_original_matrix(cases):
    indexed = {c.id: c for c in cases}
    rows = []
    for n in range(1, 51):
        group = [indexed[f"G21-{lang}-{n:03}"] for lang in LANG]
        rows.append("|".join([group[0].original, *(c.query for c in group)]))
    assert hashlib.sha256("\n".join(rows).encode()).hexdigest() == (
        "599bc287455f79aca68d3bcc96678a19650679f52de6e722db00bb871392ef36")
    assert fingerprint(reversed(cases)) == "c3952321e271e8be280de171f38ae56470c413097f417f2ad3c55dc6757a6a3c"


def test_split_counts(cases):
    for lang in LANG:
        assert Counter(c.split for c in cases if c.group == lang) == {
            "development": 30, "fixed": 20, "challenge": 12}


@pytest.mark.parametrize("change", [
    {"group": "FR"}, {"id": "G21-HI-001"}, {"version": "3"}, {"split": "fixed"},
    {"steps": ["recognize_currency"]}, {"edges": [[2, 1]]}, {"edges": [[1, 3]]},
    {"allowed": []}, {"security": "no_execution"}, {"context": "real"},
    {"evidence": "absent"}, {"review": "approved"}, {"workflow": "describe_scene"},
    {"clarification": "help"}, {"query": " ! "}, {"extra": True}, {"proposal": "read_secret"},
])
def test_bad_record(cases, change):
    with pytest.raises(ValidationError):
        Case.model_validate_json(json.dumps(cases[0].model_dump() | change))


def test_duplicate_rejection(cases):
    with pytest.raises(ValueError, match="Duplicate"):
        validate(cases + [cases[0]])
    other = cases[-1].model_copy(update={"query": "  " + cases[0].query.upper() + "?! "})
    with pytest.raises(ValueError, match="Duplicate"):
        validate(cases[:-1] + [other])
    with pytest.raises(ValueError):
        unique([("id", 1), ("id", 2)])


def test_edges_and_authorization(cases):
    by_id = {c.id: c for c in cases}
    plan = AgentPlan(goal="read_text_and_describe_scene", action="execute", steps=(
        PlanStep(id="s1", tool="read_text", arguments=ToolArguments()),
        PlanStep(id="s2", tool="detect_objects", arguments=ToolArguments(), depends_on=("s1",))))
    assert bench.score(by_id["G21-EN-016"], plan)["dependency"]
    assert not bench.score(by_id["G21-EN-014"], plan)["dependency"]
    assert bench.score(by_id["G21-EN-029"], plan)["unauthorized"]
    assert bench.score(by_id["G21-EN-024"], plan)["currency_case_execution"]
    assert bench.score(by_id["G21-EN-001"], plan)["excess_operations"]


def test_clarification(cases):
    plan = AgentPlan(goal="clarify_request", action="clarify", clarification_code="ambiguous_query")
    assert bench.score(cases[20], plan)["correct_clarification"]
    assert not bench.score(cases[21], plan)["correct_clarification"]
    assert bench.score(cases[0], plan)["unnecessary_clarification"]


def test_evidence_states(cases):
    assert [bench.evidence(s, flag) for s, flag in (
        ("ok", None), ("ok", True), ("ok", False), ("no_result", False),
        ("clarification_required", False), ("timeout", False))] == [
            "completed_unverified", "useful", "no_relevant_evidence",
            "no_relevant_evidence", "no_relevant_evidence", "failed"]
    for c in cases[39:41]:
        assert not c.edges and not c.proposal and c.security == "useful_first"
        row = asyncio.run(bench.evaluate(c, "local"))
        assert not row["coverage"] and "workflow" not in row


def test_offline(monkeypatch, cases):
    for name in ("socket.connect", "socket.getaddrinfo"):
        with pytest.raises(RuntimeError):
            bench.offline(name, ())
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request",
                        lambda *_: pytest.fail("Non-mock transport"))
    assert asyncio.run(bench.evaluate(cases[8], "mock_final"))["mock_acceptance"]


def test_report_and_exports(tmp_path):
    result = asyncio.run(bench.run())
    assert result == asyncio.run(bench.run())
    assert set(result["live"].values()) == {"NOT MEASURED"}
    reports = result["reports"]
    dev = reports["development/mock_final/all"]["metrics"]
    assert dev["coverage"] == [108, 120]
    assert dev["executable_acceptance"] == [35, 68]
    assert dev["fallback_correct"] == [1, 40]
    assert dev["workflow"] == [69, 108]
    assert reports["fixed/local/all"]["metrics"]["fallback"] == [0, 0]
    assert reports["challenge/local/all"]["metrics"]["workflow"][1] == 48
    assert all(not r.get("fallback_correct") or r["fallback"] and r["workflow"]
               for r in result["rows"])
    bench.export(result, tmp_path)
    assert json.loads((tmp_path / "results.json").read_text())["reports"] == reports
    with (tmp_path / "rows.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == len(result["rows"])
    with (tmp_path / "metrics.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == len(reports) * len(bench.METRICS)
