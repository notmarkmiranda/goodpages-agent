"""A local page for hand-labelling the goodpages-labels queue, one run at a time (F5).

    uv run python scripts/label_server.py              # http://127.0.0.1:8765, opens the browser
    uv run python scripts/label_server.py --port 9000 --no-browser

Serves scripts/label_ui/ and a small JSON API on 127.0.0.1 only:

    GET  /api/runs        the queued runs (id, kind, badge, labelled) and progress
    GET  /api/run/<id>    one run's view (what the reader asked or saw, what the AI
                          produced; rebuilt from the trace like judge_agreement.py)
                          and its current labels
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
LANGSMITH_API_KEY (.env).
"""

import argparse
import json
import re
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from goodpages_agent.evals import label_page as lp  # noqa: E402
from goodpages_agent.evals import labels  # noqa: E402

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
MAX_BODY = 64 * 1024


class Store:
    """The queue, its runs and Mark's labels, through a LangSmith client."""

    def __init__(self, client, queue_id: str) -> None:
        self.client = client
        self.queue_id = queue_id
        self.lock = threading.Lock()
        self.rows: dict[str, dict[str, Any]] = {}  # run id -> raw queue row
        self.order: list[str] = []
        self.labels: dict[str, dict[str, lp.Label]] = {}
        self.extra: dict[str, dict[str, Any]] = {}  # labelled runs no longer in the queue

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
        row = self.rows[run_id]
        path = row.get("app_path")
        host = (getattr(self.client, "_host_url", None) or WEB_URL).rstrip("/")
        return f"{host}{path}" if isinstance(path, str) and path.startswith("/") else host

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
        view = lp.run_view(row.get("inputs"), row.get("outputs"), prompts)
        return view | {
            "id": run_id,
            "url": self.trace_url(run_id),
            "labels": {k: v.value for k, v in self.labels.get(run_id, {}).items()},
        }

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
            path = self.path.split("?")[0]
            try:
                if path in STATIC:
                    name, ctype = STATIC[path]
                    return self._send(200, (UI / name).read_bytes(), ctype)
                if path == "/api/runs":
                    return self._json(200, store.runs())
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


def serve(client, port: int, queue_id: str | None = None) -> ThreadingHTTPServer:
    store = Store(client, queue_id or find_queue_id(client))
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(store))


def main() -> int:
    from scripts.token_test import load_env

    load_env()  # LANGSMITH_API_KEY from .env
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser")
    parser.add_argument("--queue-id", default=None, help="default: the goodpages-labels queue")
    args = parser.parse_args()

    from langsmith import Client

    server = serve(Client(), args.port, args.queue_id)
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
