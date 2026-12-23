"""Ask Supabase who a token belongs to (no framework imports).

Uses only the public project URL and publishable key. The token is sent in a
header and never logged.
"""

import os

import httpx

DEFAULT_URL = "https://hrdiedbxodbdurauirur.supabase.co"
# The project's publishable key: public (the app ships it), not a secret.
DEFAULT_KEY = "sb_publishable_Rop8W5SBMhNoPxKvdaHoVQ_QTyxIxo-"


async def fetch_user_id(token: str, *, client: httpx.AsyncClient | None = None) -> str | None:
    url = os.environ.get("SUPABASE_URL", DEFAULT_URL).rstrip("/") + "/auth/v1/user"
    key = os.environ.get("SUPABASE_PUBLISHABLE_KEY", DEFAULT_KEY)
    headers = {"Authorization": f"Bearer {token}", "apikey": key}
    own = client is None
    client = client or httpx.AsyncClient(timeout=10)
    try:
        res = await client.get(url, headers=headers)
    finally:
        if own:
            await client.aclose()
    if res.status_code != 200:
        return None
    user_id = res.json().get("id")
    return user_id if isinstance(user_id, str) else None
