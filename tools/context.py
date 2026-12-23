"""Per-run context the app sends with each request.

The reader's Supabase access token travels here, not in messages, so the model
never sees it. Tool code reads it and forwards it to Good Pages; mda verifies
the same token as the caller's identity before the run starts.

The token sits inside a nested ``auth`` object on purpose: LangChain copies
every plain-text context field into LangSmith trace metadata, but not nested
values. Keep it nested (D1 found a top-level field in every trace).
"""

from dataclasses import dataclass, field


@dataclass
class AgentContext:
    auth: dict[str, str] = field(default_factory=dict)

    @property
    def supabase_token(self) -> str | None:
        token = self.auth.get("supabase_token") if isinstance(self.auth, dict) else None
        return token or None
