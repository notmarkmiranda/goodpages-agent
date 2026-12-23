"""Pure checks for the sign-in path (no framework imports)."""

import re
from collections.abc import Mapping

# A JWT: three base64url parts, header starting with {"alg" or {"typ" (eyJ...).
_JWT = re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")


def verified_supabase_id(claims: Mapping[str, object] | None) -> str | None:
    """The verified reader's Supabase user id: the token's ``sub`` claim.

    mda's ``principal.id`` is its own Agent Auth id for the reader, not the
    Supabase id, so compare against the verified claims instead.
    """
    sub = claims.get("sub") if claims else None
    return sub if isinstance(sub, str) and sub else None


def reader_check_message(
    *, verified_id: str | None, token_present: bool, token_user_id: str | None
) -> str:
    """The token test's verdict, in words that never include the token itself."""
    if verified_id is None:
        return "FAIL: no verified reader on this run."
    if not token_present:
        return "FAIL: the reader's token did not reach the tool."
    if token_user_id is None:
        return "FAIL: Good Pages did not accept the forwarded token."
    if token_user_id != verified_id:
        return "FAIL: the forwarded token belongs to a different reader."
    return "PASS: the forwarded token reached the tool and matches the verified reader."


def find_tokens(text: str) -> list[str]:
    """Anything in text that looks like a JWT (used to check traces for leaks)."""
    return _JWT.findall(text)
