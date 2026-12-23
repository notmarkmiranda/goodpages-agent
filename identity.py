"""Who may call the agent: signed-in Good Pages readers.

mda verifies the reader's Supabase access token (Authorization: Bearer) on every
request and gives each reader private threads. The same project as the app.
"""

from managed_deepagents import auth, define_identity

identity = define_identity(auth=auth.supabase(project_ref="hrdiedbxodbdurauirur"))
