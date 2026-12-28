"""Posting online feedback to LangSmith from inside the deployment.

The mapping lives in goodpages_agent.domain.feedback; this file only sends it.
Rules: never block the response and never fail a run. Posting happens on a
background thread with the LangSmith client the deployment already has
(LangSmith sets the tracing env there); anything that goes wrong is logged and
dropped. Feedback ids are deterministic, so a repeat updates instead of adding.

Run-level feedback needs the run's tracing project. Every run we post about
(this run, or an earlier one whose traceId the app reports) lives in the same
project as the current run, so it is read from the current run tree: its
project id, its agent address, or its project name (looked up once).
"""

import logging
import os
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from langsmith.run_helpers import get_current_run_tree

from goodpages_agent.domain.feedback import FeedbackItem

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Destination:
    """Where the runs live: a project id, an agent address, or a project name."""

    session_id: str | None = None
    address: dict[str, Any] | None = None
    project_name: str | None = None


def current_destination() -> Destination:
    """The current run's project, as far as the run tree knows it (cheap, no network)."""
    run_tree = get_current_run_tree()
    if run_tree is None:
        return Destination(project_name=os.environ.get("LANGSMITH_PROJECT"))
    session_id = getattr(run_tree, "session_id", None)
    return Destination(
        session_id=str(session_id) if session_id else None,
        address=getattr(run_tree, "address", None),
        project_name=getattr(run_tree, "session_name", None),
    )


def langsmith_configured() -> bool:
    return bool(os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY"))


class LangSmithPoster:
    """Sends feedback with one shared LangSmith client, off the request path."""

    def __init__(self) -> None:
        self._client: Any = None
        self._projects: dict[str, str] = {}
        self._lock = threading.Lock()

    def client(self) -> Any:
        with self._lock:
            if self._client is None:
                from langsmith import Client

                self._client = Client()
            return self._client

    def _target(self, client: Any, where: Destination) -> dict[str, Any]:
        if where.session_id:
            return {"session_id": where.session_id}
        if where.address:
            return {"address": where.address}
        name = where.project_name
        if not name:
            from langsmith import utils

            name = utils.get_tracer_project()
        if name not in self._projects:
            self._projects[name] = str(client.read_project(project_name=name).id)
        return {"session_id": self._projects[name]}

    def send(self, items: list[FeedbackItem], where: Destination) -> None:
        """Post every item (blocking; call it from a background thread)."""
        try:
            client = self.client()
            target = self._target(client, where)
        except Exception:
            logger.warning("feedback: no LangSmith client or project", exc_info=True)
            return
        for item in items:
            try:
                client.create_feedback(
                    key=item.key,
                    score=item.score,
                    value=item.value,
                    comment=item.comment,
                    trace_id=item.run_id,  # every run here is a root run: run id = trace id
                    feedback_id=item.feedback_id,
                    **target,
                )
            except Exception:
                logger.warning("feedback: could not post %s", item.key, exc_info=True)
        try:
            client.flush()
        except Exception:
            logger.warning("feedback: flush failed", exc_info=True)

    def __call__(self, items: list[FeedbackItem], where: Destination) -> None:
        if not items or not langsmith_configured():
            return
        thread = threading.Thread(
            target=self.send, args=(items, where), name="goodpages-feedback", daemon=True
        )
        thread.start()


Poster = Callable[[list[FeedbackItem], Destination], None]
poster: Poster = LangSmithPoster()


def post_feedback(items: Iterable[FeedbackItem | None]) -> None:
    """Send feedback in the background; never raises."""
    try:
        ready = [i for i in items if i is not None]
        if ready:
            poster(ready, current_destination())
    except Exception:
        logger.warning("feedback: not posted", exc_info=True)
