"""
Deprecated module.

The active QA pipeline uses LangGraph workflow:
  app/main.py -> app/graph/workflow.py -> app/graph/nodes.py -> app/retrieval.py

This file remains only to prevent accidental import errors in older references.
Do not add new logic here.
"""


def __getattr__(name):
    raise AttributeError(
        "app.agents is deprecated. Use LangGraph pipeline via app.graph.workflow instead."
    )
