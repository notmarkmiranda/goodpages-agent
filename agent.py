"""The Good Pages agent (mda entry point).

Step D1 (token test): one tool that proves the reader's Supabase token reaches
tool code and matches the verified caller. The picks and recap agents replace
this as they're built.
"""

from managed_deepagents import define_deep_agent

from tools.context import AgentContext
from tools.reader_check import check_reader

agent = define_deep_agent(
    name="goodpages-agent",
    model="anthropic:claude-haiku-5-5",
    tools=[check_reader],
    context_schema=AgentContext,
)
