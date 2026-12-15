# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for migrate_workspaces.py (no network).

Run from the repo root: uv run pytest tools/workspace_migration/tests -q
"""

import concurrent.futures as cf
import importlib.util
import json
import random
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "migrate_workspaces.py"
_spec = importlib.util.spec_from_file_location("migrate_workspaces", _SCRIPT)
assert _spec is not None and _spec.loader is not None
mw = importlib.util.module_from_spec(_spec)
sys.modules["migrate_workspaces"] = mw
_spec.loader.exec_module(mw)

BASE = datetime(2026, 10, 1, tzinfo=timezone.utc)


class FakeSpanApi:
    """Mimics the span list endpoint, including its second-precision started_at filters."""

    def __init__(self, rows: list[dict]):
        self.rows = sorted(rows, key=lambda row: (row["started_at"], row["span_id"]))

    def get(self, path: str, params: dict) -> dict:
        def truncate(value: str) -> datetime:
            return mw.parse_ts(value).replace(microsecond=0)

        rows = self.rows
        if "filter[started_at][gte]" in params:
            lower = truncate(params["filter[started_at][gte]"])
            rows = [row for row in rows if mw.parse_ts(row["started_at"]) >= lower]
        if "filter[started_at][lte]" in params:
            upper = truncate(params["filter[started_at][lte]"])
            rows = [row for row in rows if mw.parse_ts(row["started_at"]) <= upper]
        size, page = params["page_size"], params["page"]
        return {"data": rows[(page - 1) * size : page * size]}


def _dense_rows(seed: int, count: int) -> list[dict]:
    rnd = random.Random(seed)
    rows = []
    for index in range(count):
        second = rnd.choice([0, 0, 0, 1, 2, 5, 5, 9, rnd.randint(0, 50)])
        micros = rnd.choice([0, 274492, 999999, rnd.randint(0, 999999)])
        started = BASE + timedelta(seconds=second, microseconds=micros)
        rows.append({"span_id": f"s{index}", "started_at": started.isoformat().replace("+00:00", "")})
    return rows


@pytest.mark.parametrize("page_size", [7, 50, 499, 5000])
@pytest.mark.parametrize("seed", range(10))
def test_iter_spans_yields_every_span_once(seed: int, page_size: int) -> None:
    rows = _dense_rows(seed, 3000)
    api = FakeSpanApi(rows)
    seen = [
        row["span_id"]
        for page, _ in mw.iter_spans(api, "w", since=None, cursor=None, page_size=page_size)
        for row in page
    ]
    assert len(seen) == len(set(seen)) == len(rows)


@pytest.mark.parametrize("page_size", [7, 499])
@pytest.mark.parametrize("seed", range(5))
def test_iter_spans_resume_from_cursor_skips_nothing(seed: int, page_size: int) -> None:
    rows = _dense_rows(seed, 2000)
    api = FakeSpanApi(rows)
    pages = list(mw.iter_spans(api, "w", since=None, cursor=None, page_size=page_size))
    middle = len(pages) // 2
    before = {row["span_id"] for page, _ in pages[: middle + 1] for row in page}
    resumed = {
        row["span_id"]
        for page, _ in mw.iter_spans(api, "w", since=None, cursor=pages[middle][1], page_size=page_size)
        for row in page
    }
    assert before | resumed == {row["span_id"] for row in rows}


@pytest.mark.parametrize("page_size", [7, 50, 5000])
@pytest.mark.parametrize("seed", range(10))
def test_time_slices_partition_spans(seed: int, page_size: int) -> None:
    rows = _dense_rows(seed, 2000)
    api = FakeSpanApi(rows)
    cuts = [BASE, BASE + timedelta(seconds=5), BASE + timedelta(seconds=9), BASE + timedelta(seconds=60)]
    collected: list[str] = []
    for lower, upper in zip(cuts, cuts[1:]):
        part = [
            row
            for page, _ in mw.iter_spans(api, "w", since=lower, cursor=None, page_size=page_size, until=upper)
            for row in page
        ]
        assert all(lower <= mw.parse_ts(row["started_at"]) < upper for row in part)
        collected.extend(row["span_id"] for row in part)
    assert sorted(collected) == sorted(row["span_id"] for row in rows)


def test_span_to_direct_input_restores_semantic_attributes() -> None:
    span = {
        "span_id": "span-1",
        "trace_id": "trace-1",
        "session_id": "session-1",
        "parent_span_id": "span-0",
        "name": "llm",
        "kind": "LLM",
        "status": "success",
        "source": "atif",
        "started_at": "2026-10-01T00:00:00.123456",
        "ended_at": "2026-10-01T00:00:01",
        "model": "m",
        "agent_name": "a",
        "input_tokens": 3,
        "cost_total_usd": 0.5,
        "usage_details": {"completion_details.reasoning": 7},
        "evaluation_context": {"evaluation_name": "eval-1", "test_case_name": "case-1"},
        "input": "hi",
        "output": "{}",
        "raw_attributes": json.dumps({"custom.key": "v"}),
    }
    body = mw.span_to_direct_input(span, agent_version_by_evaluation={"eval-1": "v1"})
    assert body["started_at"] == "2026-10-01T00:00:00.123456Z"
    assert body["parent_span_id"] == "span-0"
    assert body["attributes"] == {
        "custom.key": "v",
        "gen_ai.request.model": "m",
        "gen_ai.agent.name": "a",
        "llm.token_count.prompt": 3,
        "llm.cost.total": 0.5,
        "llm.token_count.completion_details.reasoning": 7,
        "nemo.evaluation.name": "eval-1",
        "nemo.test_case.name": "case-1",
        "agent.version": "v1",
    }
    assert mw.local_span_problem(body) is None


def test_api_refreshes_token_once_on_401(monkeypatch: pytest.MonkeyPatch) -> None:
    tokens = iter(["fresh"])
    monkeypatch.setattr(mw.Api, "_run_token_command", staticmethod(lambda command: next(tokens)))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("Authorization") == "Bearer fresh":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(401, json={"detail": "Unauthorized"})

    api = mw.Api("https://example.test", "stale", label="dst", token_command="unused")
    api.client = httpx.Client(
        base_url="https://example.test", headers=dict(api.client.headers), transport=httpx.MockTransport(handler)
    )
    assert api.get("/x") == {"ok": True}
    assert api.get("/y") == {"ok": True}


def test_api_refreshes_token_once_on_403_rbac(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def fake_token_cmd(command: str) -> str:
        nonlocal calls
        calls += 1
        return f"fresh-{calls}"

    monkeypatch.setattr(mw.Api, "_run_token_command", staticmethod(fake_token_cmd))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/denied":
            return httpx.Response(403, text="RBAC: access denied")
        if request.headers.get("Authorization") == "Bearer fresh-1":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(403, text="RBAC: access denied")

    api = mw.Api("https://example.test", "stale", label="dst", token_command="unused")
    api.client = httpx.Client(
        base_url="https://example.test", headers=dict(api.client.headers), transport=httpx.MockTransport(handler)
    )
    assert api.get("/x") == {"ok": True}
    assert calls == 1

    # Genuine permission 403 refreshes at most once per request and then raises.
    with pytest.raises(mw.ApiError) as exc_info:
        api.get("/denied")
    assert exc_info.value.status_code == 403
    assert calls == 2


def test_api_initial_token_command_runs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(mw.Api, "_run_token_command", staticmethod(lambda command: calls.append(command) or "fresh"))
    api = mw.Api("https://example.test", None, label="dst", token_command="get-token")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer fresh"
        return httpx.Response(200, json={"ok": True})

    api.client = httpx.Client(
        base_url="https://example.test", headers=dict(api.client.headers), transport=httpx.MockTransport(handler)
    )
    assert api.get("/x") == {"ok": True}
    assert api.get("/y") == {"ok": True}
    assert calls == ["get-token"]


@pytest.mark.parametrize("intake_status", [200, 403, 404])
def test_ensure_workspace_403_with_allow_existing_falls_back_to_intake(intake_status: int) -> None:
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/apis/entities/v2/workspaces/ws-dst":
            return httpx.Response(403, text="RBAC: access denied")
        if request.url.path == "/apis/intake/v2/workspaces/ws-dst/spans":
            return httpx.Response(intake_status, json={"data": [], "pagination": {"total_results": 5}})
        return httpx.Response(404)

    dst = mw.Api("https://example.test", None, label="dst")
    dst.client = httpx.Client(
        base_url="https://example.test", headers=dict(dst.client.headers), transport=httpx.MockTransport(handler)
    )
    opts = mw.Options(
        src=dst,
        dst=dst,
        state_dir=Path("/tmp/unused"),
        phases={"spans"},
        since=None,
        until=None,
        span_page_size=500,
        span_batch_size=500,
        concurrency=1,
        allow_existing=True,
        dry_run=False,
    )
    if intake_status == 200:
        mw.ensure_workspace(opts, "ws-src", "ws-dst")
    else:
        with pytest.raises(mw.ApiError) as exc_info:
            mw.ensure_workspace(opts, "ws-src", "ws-dst")
        assert exc_info.value.status_code == intake_status
    assert seen_paths == [
        "/apis/entities/v2/workspaces/ws-dst",
        "/apis/intake/v2/workspaces/ws-dst/spans",
    ]

    opts_strict = mw.Options(**{**opts.__dict__, "allow_existing": False})
    with pytest.raises(mw.ApiError) as exc_info:
        mw.ensure_workspace(opts_strict, "ws-src", "ws-dst")
    assert exc_info.value.status_code == 403


@pytest.mark.parametrize(
    "phases",
    [
        {"experiments", "evaluations"},
        {"insights", "experiments", "evaluations", "spans", "evaluator-results", "annotations"},
    ],
)
@pytest.mark.parametrize("reject_evaluation", [False, True])
def test_copy_workspace_dry_run_skips_evaluations_cache(
    tmp_path: Path, phases: set[str], reject_evaluation: bool
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/experiments"):
            return httpx.Response(200, json={"data": [], "pagination": {"total_results": 0, "total_pages": 1}})
        if request.url.path.endswith("/evaluations"):
            rows = [{"id": "e1", "name": "e1"}] if reject_evaluation else []
            return httpx.Response(
                200, json={"data": rows, "pagination": {"total_results": len(rows), "total_pages": 1}}
            )
        return httpx.Response(200, json={"data": [], "pagination": {"total_results": 0, "total_pages": 1}})

    api = mw.Api("https://example.test", None, label="src")
    api.client = httpx.Client(
        base_url="https://example.test", headers=dict(api.client.headers), transport=httpx.MockTransport(handler)
    )
    state_dir = tmp_path / "nonexistent-state"
    opts = mw.Options(
        src=api,
        dst=api,
        state_dir=state_dir,
        phases=phases,
        since=None,
        until=None,
        span_page_size=500,
        span_batch_size=500,
        concurrency=1,
        allow_existing=True,
        dry_run=True,
    )
    mw.copy_workspace(opts, "ws-src", "ws-dst")
    assert not state_dir.exists()


@pytest.mark.parametrize(
    "path", ["insights", "experiments", "evaluations", "ingest/spans", "evaluator-results", "annotations"]
)
def test_api_does_not_replay_posts_on_500(path: str) -> None:
    writes = []

    def handler(request: httpx.Request) -> httpx.Response:
        writes.append(request.content)  # Simulate a committed write followed by a response failure.
        return httpx.Response(500)

    api = mw.Api("https://example.test", None, label="dst")
    api.client = httpx.Client(base_url="https://example.test", transport=httpx.MockTransport(handler))
    with pytest.raises(mw.ApiError):
        api.post("/" + path, {"value": 1})
    assert len(writes) == 1


@pytest.mark.parametrize("body,attempts", [("Forbidden", 6), ("RBAC: access denied", 1)])
def test_api_does_not_refresh_unrelated_403_or_exhausted_budget(
    body: str, attempts: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_refresh(command: str) -> str:
        pytest.fail("unexpected refresh")

    monkeypatch.setattr(mw.Api, "_run_token_command", staticmethod(unexpected_refresh))
    api = mw.Api("https://example.test", "initial", label="dst", token_command="unused", attempts=attempts)
    api.client = httpx.Client(
        base_url="https://example.test",
        headers=dict(api.client.headers),
        transport=httpx.MockTransport(lambda request: httpx.Response(403, text=body)),
    )
    with pytest.raises(mw.ApiError) as exc_info:
        api.get("/denied")
    assert exc_info.value.status_code == 403


def test_rejects_dry_run_does_not_create_directory(tmp_path: Path) -> None:
    path = tmp_path / "missing" / "rejects.jsonl"
    mw.Rejects(path, dry_run=True).write("span", {"invalid": True}, "invalid span")
    assert not path.parent.exists()
    mw.Rejects(path).write("span", {"invalid": True}, "invalid span")
    assert json.loads(path.read_text())["kind"] == "span"


@pytest.mark.parametrize("status", [401, 403])
def test_concurrent_auth_failures_refresh_once(status: int, monkeypatch: pytest.MonkeyPatch) -> None:
    barrier = threading.Barrier(4)
    calls = []
    monkeypatch.setattr(mw.Api, "_run_token_command", staticmethod(lambda command: calls.append(command) or "fresh"))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers["Authorization"] == "Bearer stale":
            barrier.wait(timeout=5)
            return httpx.Response(status, text="RBAC: access denied")
        assert request.headers["Authorization"] == "Bearer fresh"
        return httpx.Response(200, json={"ok": True})

    api = mw.Api("https://example.test", "stale", label="dst", token_command="unused")
    api.client = httpx.Client(
        base_url="https://example.test", headers=dict(api.client.headers), transport=httpx.MockTransport(handler)
    )
    with cf.ThreadPoolExecutor(4) as pool:
        assert list(pool.map(api.get, ["/x"] * 4)) == [{"ok": True}] * 4
    assert calls == ["unused"]
