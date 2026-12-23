"""Token test (D1): does the forwarded token reach tool code, as the verified reader?"""

from langchain.tools import tool
from managed_deepagents import ManagedToolRuntime

from goodpages_agent.domain.reader_check import reader_check_message
from goodpages_agent.tools.supabase_user import fetch_user_id
from tools.context import AgentContext


@tool
async def check_reader(runtime: ManagedToolRuntime[AgentContext]) -> str:
    """Check that the signed-in reader's token reaches Good Pages as the same reader."""
    principal = runtime.server_info.principal if runtime.server_info else None
    token = runtime.context.supabase_token if runtime.context else None
    user_id = await fetch_user_id(token) if token else None
    return reader_check_message(
        verified_id=principal.id if principal else None,
        token_present=bool(token),
        token_user_id=user_id,
    )
