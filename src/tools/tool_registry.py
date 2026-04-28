"""
Phase 3 - Tool Registry
Central registry of all tools available to the DSPy ReAct agent.

- add/remove/configure tools
- Agent imports from here 
- Makes it easy to swap tools (e.g. replace Tavily with another search)
- Enables per-tool logging and metadata tracking
"""

import sys
sys.path.insert(0, '/content/drive/MyDrive/dhl-dspy-assistant/src')


from tools.doc_tool        import retrieve_dhl_docs
from tools.web_search_tool import web_search


# ── Tool Registry ─────────────────────────────────────────────────────────────
# Each entry is a plain Python function.
# DSPy ReAct reads the function name + docstring to decide when to call it.
# Keep docstrings clear and specific — 
# they are the agent's "instructions".

TOOLS = [
    retrieve_dhl_docs,   # search internal DHL report
    web_search,          # search the web for external info
]


# ── Tool metadata (for logging and display) ───────────────────────────────────

TOOL_METADATA = {
    "retrieve_dhl_docs": {
        "description" : "Internal DHL 2024 Sustainability Report search",
        "type"        : "internal",
        "requires_key": False,
    },
    "web_search": {
        "description" : "Tavily web search for external/current information",
        "type"        : "external",
        "requires_key": True,
        "key_name"    : "TAVILY_API_KEY",
    },
}


def get_tools() -> list:
    """Return list of tool functions for the DSPy ReAct agent."""
    return TOOLS


def describe_tools():
    """Print a summary of all registered tools — useful for debugging."""
    print(f"\n  Registered Tools ({len(TOOLS)})")
    print("=" * 50)
    for tool in TOOLS:
        meta = TOOL_METADATA.get(tool.__name__, {})
        key_info = f" [needs {meta.get('key_name', '')}]" if meta.get("requires_key") else " [no key needed]"
        print(f"\n  {tool.__name__}{key_info}")
        print(f"  Type: {meta.get('type', 'unknown')}")
        # Print first line of docstring
        doc = (tool.__doc__ or "").strip().split("\n")[0]
        print(f"  Description: {doc}")
