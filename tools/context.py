"""Per-run context the app sends with each request.

The reader's Supabase access token travels here, not in messages, so the model
never sees it. Tool code reads it and forwards it to Good Pages. mda verifies
the same token as the caller's identity before the run starts.
"""

from dataclasses import dataclass


@dataclass
class AgentContext:
    supabase_token: str | None = None
