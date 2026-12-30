"""A local page for hand-labelling the goodpages-labels queue, one run at a time (F5).

    uv run python scripts/label_server.py              # http://127.0.0.1:8765, opens the browser
    uv run python scripts/label_server.py --port 9000 --no-browser

Serves scripts/label_ui/ and a small JSON API on 127.0.0.1 only:

    GET  /api/runs        the queued runs (id, kind, badge, labelled) and progress
    GET  /api/run/<id>    one run's view (what the reader asked or saw, what the AI
                          produced; rebuilt from the trace like judge_agreement.py)
                          and its current labels
    GET  /api/series/<id> series notes for the run's picks or Discuss book, fetched by the
                          page after it renders (evals/series.py): the AI's series,
                          position and previous/next book (anthropic:claude-sonnet-5-6,
                          asked once per book, cached in data/series_cache.json) and
                          Open Library "series:" tags from the trace; {"books": []} on
                          any failure. --no-series: no model calls (tags only).
    GET  /api/raven?days=30[&fresh=1]
                          what raven-1 found (the "raven-1" tab, read live from
                          LangSmith, evals/raven_report.py): conversations checked
                          and flagged in the last N days (default 30, max 90), per
                          question and the flagged ones; cached for 60 s per window,
                          fresh=1 (the Refresh button) reads again.
    POST /api/label       {"run_id": ..., "labels": {"label_pick_fit": "fail",
                           "label_fail_reasons": ["generic"], "label_note": "..."}}

Saving posts the queue rubric's feedback keys on the run, source "label-page":
pass/fail per question (label_pick_fit, label_discuss_quality +
label_spoiler_safe, label_recap_tone: score 1/0, value "pass"/"fail"), the fail
reasons on any fail (label_fail_reasons: comma-separated chips, no score) and
label_note. An existing label for a key is updated, otherwise it's created with
a deterministic id (uuid5 of run id and key), so nothing is duplicated. A run
whose questions all have pass or fail stays on the page (runs are never marked done in
the queue; labelled runs the queue dropped are listed too). Needs
LANGSMITH_API_KEY (.env); series notes need ANTHROPIC_API_KEY (else they show
nothing).
"""

import argparse
import asyncio
import json
import os
import re
import sys
import threading
import time
import webbrowser
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from goodpages_agent.evals import label_page as lp  # noqa: E402
from goodpages_agent.evals import labels, raven_report, series  # noqa: E402
from goodpages_agent.evals.online import RAVEN_CONFIRMED, RAVEN_QUESTIONS  # noqa: E402

UI = Path(__file__).resolve().parent / "label_ui"
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
DEFAULT_PORT = 8765
QUEUE_ID = "e8970a2c-2c5d-4ae4-bec2-d3c81ad75612"
WEB_URL = "https://smith.langchain.com"
RUN_PATH = re.compile(r"^/api/run/([0-9a-fA-F-]{36})$")
SERIES_PATH = re.compile(r"^/api/series/([0-9a-fA-F-]{36})$")
SERIES_CACHE = ROOT / "data" / series.CACHE_FILE  # data/ is gitignored
SERIES_KINDS = frozenset({"picks", "discuss"})
RAVEN_CACHE_SECONDS = 60
RUN_BATCH = 100


def trace_url(client, app_path: Any) -> str:
    """A run's LangSmith page from its app_path (the LangSmith home when there's none)."""
    host = (getattr(client, "_host_url", None) or WEB_URL).rstrip("/")
    return f"{host}{app_path}" if isinstance(app_path, str) and app_path.startswith("/") else host


def real_series_call() -> series.SeriesCall:
    """The series model, like compare_models' models: no temperature or thinking
    arguments, json_schema structured output, room for adaptive thinking."""
    from middleware.discuss import structured_call
    from scripts.compare_models import STRUCTURED_METHOD, _chat

    chat = _chat(series.SERIES_MODEL, max_tokens=series.SERIES_MAX_TOKENS)
    return structured_call(chat, series.SeriesAnswer, STRUCTURED_METHOD)


MAX_BODY = 64 * 1024


class Store:
    """The queue, its runs and Mark's labels, through a LangSmith client."""

    def __init__(
        self,
        client,
        queue_id: str,
        series_factory=None,
        series_cache: series.SeriesCache | None = None,
    ) -> None:
        self.client = client
        self.queue_id = queue_id
        self.lock = threading.Lock()
        # Series notes: the model is made on first use (None: --no-series or a failure).
        self.series_factory = series_factory
        self.series_cache = series_cache or series.SeriesCache(None)
        self._series_call: series.SeriesCall | None = None
        self.series_lock = threading.Lock()
        self.rows: dict[str, dict[str, Any]] = {}  # run id -> raw queue row
        self.order: list[str] = []
        self.labels: dict[str, dict[str, lp.Label]] = {}
        self.extra: dict[str, dict[str, Any]] = {}  # labelled runs no longer in the queue
        # raven-1 tab: days -> (time read, report); the production project's id.
        self.raven_cache: dict[int, tuple[float, dict[str, Any]]] = {}
        self.raven_lock = threading.Lock()
        self._project_id: str | None = None

    # --- reading ---

    def _queue_rows(self) -> list[dict[str, Any]]:
        rows, offset = [], 0
        while True:
            page = self.client.request_with_retries(
                "GET",
                f"/annotation-queues/{self.queue_id}/runs",
                params={"limit": 100, "offset": offset},
            ).json()
            rows += page
            if len(page) < 100:
                return rows
            offset += 100

    def _feedback(self, run_ids: list[str]) -> dict[str, dict[str, lp.Label]]:
        if not run_ids:
            return {}
        found = self.client.list_feedback(run_ids=run_ids, feedback_key=lp.ALL_KEYS)
        return lp.current_labels(
            {
                "run_id": str(f.run_id),
                "id": str(f.id),
                "key": f.key,
                "score": f.score,
                "value": f.value,
                "comment": f.comment,
                "created_at": f.created_at.isoformat() if f.created_at else "",
            }
            for f in found
        )

    def _labelled_rows(self, have: set[str]) -> list[dict[str, Any]]:
        """Runs Mark has labelled that the queue no longer lists (Dec 28: the page used to
        mark finished runs done in the queue, which dropped them from it), read from
        LangSmith so they stay on the page and can be relabelled."""
        ids = {str(f.run_id) for f in self.client.list_feedback(feedback_key=lp.ALL_KEYS)} - have
        missing = sorted(ids - set(self.extra))
        if missing:
            # One batch read (Dec 28: one read_run per run left the page loading for ages).
            try:
                found = list(self.client.list_runs(id=missing))
            except Exception as e:  # noqa: BLE001 - the queue's own runs still show
                print(f"couldn't read labelled runs: {type(e).__name__}", file=sys.stderr)
                found = []
            for r in found:
                run_id = str(r.id)
                self.extra[run_id] = {
                    "id": run_id,
                    "inputs": r.inputs,
                    "outputs": r.outputs,
                    "start_time": r.start_time.isoformat() if r.start_time else "",
                    "trace_id": str(r.trace_id) if r.trace_id else run_id,
                    "app_path": getattr(r, "app_path", None),
                }
        rows = [self.extra[i] for i in sorted(ids) if i in self.extra]
        return rows

    def refresh(self) -> None:
        rows = self._queue_rows()
        rows += self._labelled_rows({str(r["id"]) for r in rows})
        rows.sort(key=lambda r: str(r.get("start_time") or ""))
        found = self._feedback([str(r["id"]) for r in rows])
        with self.lock:
            self.rows = {str(r["id"]): r for r in rows}
            self.order = [str(r["id"]) for r in rows]
            self.labels = found

    def summary(self, run_id: str) -> dict[str, Any]:
        row = self.rows[run_id]
        kind = labels.run_kind(row.get("inputs"), row.get("outputs"))
        return {
            "id": run_id,
            "kind": kind,
            "badge": lp.badge(kind, labels.request_of(row.get("inputs"))),
            "start": row.get("start_time"),
            "labelled": lp.is_labelled(kind, self.labels.get(run_id)),
        }

    def runs(self) -> dict[str, Any]:
        self.refresh()
        with self.lock:
            items = [self.summary(r) for r in self.order]
        return {"runs": items, "progress": lp.progress(items)}

    def trace_url(self, run_id: str) -> str:
        return trace_url(self.client, self.rows[run_id].get("app_path"))

    def prompts(self, run_id: str) -> list[str]:
        trace_id = self.rows[run_id].get("trace_id") or run_id
        found: list[str] = []
        for llm in self.client.list_runs(trace_id=trace_id, run_type="llm"):
            found += labels.llm_prompts(llm.inputs)
        return found

    def run(self, run_id: str) -> dict[str, Any] | None:
        if run_id not in self.rows:
            self.refresh()
        if run_id not in self.rows:
            return None
        row = self.rows[run_id]
        kind = labels.run_kind(row.get("inputs"), row.get("outputs"))
        prompts = self.prompts(run_id) if kind in labels.PROMPT_KINDS else []
        view = lp.run_view(row.get("inputs"), row.get("outputs"), prompts, run_year(row))
        return view | {
            "id": run_id,
            "url": self.trace_url(run_id),
            "labels": {k: v.value for k, v in self.labels.get(run_id, {}).items()},
        }

    def series_call(self) -> series.SeriesCall | None:
        with self.series_lock:
            if self._series_call is None and self.series_factory is not None:
                try:
                    self._series_call = self.series_factory()
                except Exception as e:  # noqa: BLE001 - e.g. no ANTHROPIC_API_KEY
                    print(f"series notes off: {type(e).__name__}", file=sys.stderr)
                    self.series_factory = None
            return self._series_call

    def series(self, run_id: str) -> dict[str, Any]:
        """Series notes for a run's picks or Discuss book; {"books": []} when none."""
        if run_id not in self.rows:
            self.refresh()
        row = self.rows.get(run_id)
        if row is None:
            return {"books": []}
        kind = labels.run_kind(row.get("inputs"), row.get("outputs"))
        if kind not in SERIES_KINDS:
            return {"books": []}
        prompts = self.prompts(run_id) if kind in labels.PROMPT_KINDS else []
        view = lp.run_view(row.get("inputs"), row.get("outputs"), prompts)
        texts = series.trace_texts(row.get("outputs"), prompts)
        books = asyncio.run(series.series_notes(view, texts, self.series_call(), self.series_cache))
        return {"books": books}

    # --- the raven-1 tab (live from LangSmith, cached briefly) ---

    def project_id(self) -> str:
        if self._project_id is None:
            project = self.client.read_project(project_name=labels.PRODUCTION_PROJECT)
            self._project_id = str(project.id)
        return self._project_id

    def _raven_feedback(self, since: datetime) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        project = self.project_id()
        # raven-1's answers and Sonnet's second opinion on them (evals/online_judges.py).
        for key in [*RAVEN_QUESTIONS, RAVEN_CONFIRMED]:  # list_feedback pages through itself
            for f in self.client.list_feedback(
                feedback_key=[key], session=[project], min_created_at=since.isoformat()
            ):
                rows.append(
                    {
                        "run_id": str(f.run_id) if f.run_id else None,
                        "key": f.key,
                        "score": f.score,
                        "comment": f.comment,
                        "extra": f.extra,
                        "created_at": f.created_at.isoformat() if f.created_at else "",
                    }
                )
        return rows

    def _raven_runs(self, run_ids: list[str]) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        for i in range(0, len(run_ids), RUN_BATCH):
            for r in self.client.list_runs(id=run_ids[i : i + RUN_BATCH]):
                metadata = ((getattr(r, "extra", None) or {}).get("metadata")) or {}
                found.append(
                    {
                        "id": str(r.id),
                        "inputs": r.inputs,
                        "outputs": r.outputs,
                        "start_time": r.start_time.isoformat() if r.start_time else "",
                        "reader": labels.reader_of(metadata),
                        "app_path": getattr(r, "app_path", None),
                    }
                )
        return found

    def raven(self, days: int, fresh: bool = False) -> dict[str, Any]:
        """What raven-1 found in the last ``days`` days (evals/raven_report.py)."""
        with self.raven_lock:
            cached = self.raven_cache.get(days)
            if cached and not fresh and time.monotonic() - cached[0] < RAVEN_CACHE_SECONDS:
                return cached[1]
            since = datetime.now(UTC) - timedelta(days=days)
            feedback = self._raven_feedback(since)
            run_ids = sorted({r["run_id"] for r in feedback if r["run_id"]})
            runs = self._raven_runs(run_ids) if run_ids else []
            readers = labels.readers_from(os.environ.get(labels.READER_ENV))
            payload = raven_report.report(
                feedback,
                runs,
                readers,
                days=days,
                since=since.isoformat(),
                url_for=lambda run: trace_url(self.client, run.get("app_path")),
            )
            payload["readAt"] = datetime.now(UTC).isoformat()
            self.raven_cache[days] = (time.monotonic(), payload)
            return payload

    # --- saving ---

    def save(self, run_id: str, form: dict[str, Any]) -> dict[str, Any]:
        if run_id not in self.rows:
            self.refresh()
        if run_id not in self.rows:
            raise lp.LabelError("that run isn't in the queue")
        row = self.rows[run_id]
        kind = labels.run_kind(row.get("inputs"), row.get("outputs"))
        have = self._feedback([run_id]).get(run_id, {})
        writes = lp.label_writes(run_id, kind, form, have)
        for w in writes:
            if w.update:
                self.client.update_feedback(w.feedback_id, score=w.score, value=w.value)
            else:
                self.client.create_feedback(
                    run_id,
                    w.key,
                    score=w.score,
                    value=w.value,
                    feedback_id=w.feedback_id,
                    source_info={"source": lp.SOURCE},
                    trace_id=row.get("trace_id") or run_id,
                )
        now = self._feedback([run_id]).get(run_id, {})
        # Writes can take a moment to show up in list_feedback: trust what we just wrote.
        for w in writes:
            now[w.key] = lp.Label(w.feedback_id, w.shown, "~")
        done = lp.is_labelled(kind, now)
        # Runs stay in the queue (never marked done) so they stay on the page.
        completed = False
        with self.lock:
            self.labels[run_id] = now
            items = [self.summary(r) for r in self.order]
        return {
            "saved": [w.key for w in writes],
            "labels": {k: v.value for k, v in now.items()},
            "labelled": done,
            "completed": completed,
            "progress": lp.progress(items),
        }


def run_year(row: dict[str, Any]) -> int | None:
    """The year the run started (for an Ask's "recent" in the automatic checks)."""
    start = str(row.get("start_time") or "")
    return int(start[:4]) if start[:4].isdigit() else None


def make_handler(store: Store):
    class Handler(BaseHTTPRequestHandler):
        server_version = "label-page"

        def log_message(self, fmt, *args) -> None:  # quiet: paths only, no bodies
            sys.stderr.write(f"{self.command} {self.path.split('?')[0]}\n")

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self'; object-src 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: Any) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

        def _allowed_hosts(self) -> set[str]:
            port = self.server.server_address[1]
            return {f"127.0.0.1:{port}", f"localhost:{port}"}

        def _host_ok(self) -> bool:
            # Guards against DNS rebinding: only our own host names.
            return self.headers.get("Host", "") in self._allowed_hosts()

        def do_GET(self) -> None:
            if not self._host_ok():
                return self._json(403, {"error": "bad host"})
            path, _, query = self.path.partition("?")
            try:
                if path in STATIC:
                    name, ctype = STATIC[path]
                    return self._send(200, (UI / name).read_bytes(), ctype)
                if path == "/api/runs":
                    return self._json(200, store.runs())
                if path == "/api/raven":
                    params = parse_qs(query)
                    try:
                        days = raven_report.clamp_days((params.get("days") or [None])[0])
                    except ValueError:
                        return self._json(400, {"error": "days must be a number"})
                    fresh = (params.get("fresh") or [""])[0] in ("1", "true")
                    return self._json(200, store.raven(days, fresh))
                match = SERIES_PATH.match(path)
                if match:
                    try:
                        return self._json(200, store.series(match.group(1).lower()))
                    except Exception as e:  # noqa: BLE001 - notes are optional
                        print(f"series notes failed: {type(e).__name__}", file=sys.stderr)
                        return self._json(200, {"books": []})
                match = RUN_PATH.match(path)
                if match:
                    view = store.run(match.group(1).lower())
                    if view is None:
                        return self._json(404, {"error": "not in the queue"})
                    return self._json(200, view)
            except Exception as e:  # noqa: BLE001
                return self._json(502, {"error": f"LangSmith: {type(e).__name__}"})
            return self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._host_ok():
                return self._json(403, {"error": "bad host"})
            origin = self.headers.get("Origin")
            if origin is not None and origin.removeprefix("http://") not in self._allowed_hosts():
                return self._json(403, {"error": "bad origin"})
            if self.path != "/api/label":
                return self._json(404, {"error": "not found"})
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                return self._json(415, {"error": "send JSON"})
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                return self._json(413, {"error": "too large"})
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                run_id, form = body.get("run_id"), body.get("labels")
                if not isinstance(run_id, str) or not isinstance(form, dict):
                    raise lp.LabelError("send run_id and labels")
                return self._json(200, store.save(run_id.lower(), form))
            except (lp.LabelError, json.JSONDecodeError, AttributeError) as e:
                return self._json(400, {"error": str(e) or "bad request"})
            except Exception as e:  # noqa: BLE001
                return self._json(502, {"error": f"LangSmith: {type(e).__name__}"})

    return Handler


def find_queue_id(client) -> str:
    found = list(client.list_annotation_queues(name=labels.QUEUE_NAME))
    return str(found[0].id) if found else QUEUE_ID


def serve(
    client,
    port: int,
    queue_id: str | None = None,
    series_factory=None,
    series_cache: series.SeriesCache | None = None,
) -> ThreadingHTTPServer:
    store = Store(client, queue_id or find_queue_id(client), series_factory, series_cache)
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(store))


def main() -> int:
    from scripts.token_test import load_env

    load_env()  # LANGSMITH_API_KEY (and ANTHROPIC_API_KEY for series notes) from .env
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser")
    parser.add_argument("--queue-id", default=None, help="default: the goodpages-labels queue")
    parser.add_argument(
        "--no-series",
        action="store_true",
        help="no AI series notes (no model calls); Open Library series tags still show",
    )
    args = parser.parse_args()

    from langsmith import Client

    server = serve(
        Client(),
        args.port,
        args.queue_id,
        series_factory=None if args.no_series else real_series_call,
        series_cache=series.SeriesCache(SERIES_CACHE),
    )
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Labelling {labels.QUEUE_NAME} at {url} (Ctrl-C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
