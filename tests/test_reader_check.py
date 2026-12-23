import asyncio

import httpx

from goodpages_agent.domain.reader_check import (
    find_tokens,
    reader_check_message,
    verified_supabase_id,
)
from goodpages_agent.tools.supabase_user import fetch_user_id

FAKE_JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.c2lnbmF0dXJlLXZhbHVlLWhlcmU"


def test_pass_only_when_token_matches_verified_reader() -> None:
    ok = reader_check_message(verified_id="u1", token_present=True, token_user_id="u1")
    assert ok.startswith("PASS")
    cases = [
        dict(verified_id=None, token_present=True, token_user_id="u1"),
        dict(verified_id="u1", token_present=False, token_user_id=None),
        dict(verified_id="u1", token_present=True, token_user_id=None),
        dict(verified_id="u1", token_present=True, token_user_id="u2"),
    ]
    for c in cases:
        assert reader_check_message(**c).startswith("FAIL")


def test_messages_never_contain_a_token() -> None:
    for c in [
        dict(verified_id="u1", token_present=True, token_user_id="u1"),
        dict(verified_id="u1", token_present=True, token_user_id="u2"),
    ]:
        assert find_tokens(reader_check_message(**c)) == []


def test_find_tokens_spots_jwts_but_not_publishable_keys() -> None:
    assert find_tokens(f"context: {{'supabase_token': '{FAKE_JWT}'}}") == [FAKE_JWT]
    assert find_tokens("sb_publishable_Rop8W5SBMhNoPxKvdaHoVQ_QTyxIxo- and plain text") == []


def run(handler) -> str | None:
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await fetch_user_id("tok", client=c)

    return asyncio.run(go())


def test_fetch_user_id_sends_token_and_reads_id() -> None:
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["auth"] = req.headers["authorization"]
        seen["path"] = req.url.path
        return httpx.Response(200, json={"id": "u1"})

    assert run(handler) == "u1"
    assert seen == {"auth": "Bearer tok", "path": "/auth/v1/user"}


def test_fetch_user_id_returns_none_when_rejected() -> None:
    assert run(lambda req: httpx.Response(401, json={"msg": "bad jwt"})) is None


def test_verified_id_is_the_supabase_sub_claim() -> None:
    assert verified_supabase_id({"sub": "u1", "email": "x"}) == "u1"
    assert verified_supabase_id({}) is None
    assert verified_supabase_id(None) is None
    assert verified_supabase_id({"sub": 7}) is None
