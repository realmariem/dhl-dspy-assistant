"""
Phase 3 - Web Search Tool
Wraps Tavily API as a callable tool for the DSPy ReAct agent.

When to use this tool vs doc_tool:
- doc_tool  → facts FROM the DHL 2024 report (internal knowledge)
- web_search → anything NOT in the report (external knowledge)

The agent decides which tool to call based on the question type.
"""

import os
from dotenv import load_dotenv

load_dotenv()


# ── Tool Definition ───────────────────────────────────────────────────────────

def web_search(query: str, max_results: int = 3) -> str:
    """
    Search the web for current information about DHL, logistics,
    sustainability trends, or any topic not covered in the internal report.
    Use this tool for: recent news, industry benchmarks, competitor data,
    regulatory updates, or any question requiring up-to-date information.

    Args:
        query       : search query string
        max_results : number of web results to return (default 3)

    Returns:
        Summarized web search results with sources
    """
    try:
        from tavily import TavilyClient

        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            return (
                "Web search unavailable: TAVILY_API_KEY not set.\n"
                "Add it to your .env file: TAVILY_API_KEY=your_key_here\n"
                "Get a free key at: https://app.tavily.com"
            )

        client  = TavilyClient(api_key=api_key)
        response = client.search(
            query=query,
            max_results=max_results,
            search_depth="basic",        # "basic" = faster, "advanced" = deeper
            include_answer=True,         # Tavily generates a direct answer too
        )

        parts = []

        # Tavily's auto-generated answer (if available)
        if response.get("answer"):
            parts.append(f"Summary: {response['answer']}")

        # Individual search results
        for i, result in enumerate(response.get("results", []), 1):
            parts.append(
                f"\n[Web Source {i}] {result.get('title', 'No title')}\n"
                f"URL: {result.get('url', '')}\n"
                f"{result.get('content', '')[:300]}..."
            )

        return "\n\n".join(parts) if parts else "No web results found."

    except ImportError:
        return (
            "Tavily package not installed.\n"
            "Run: pip install tavily-python"
        )
    except Exception as e:
        return f"Web search error: {str(e)}"


def web_search_with_metadata(query: str, max_results: int = 3) -> dict:
    """
    Same as web_search but returns structured metadata for MLflow logging.
    """
    try:
        from tavily import TavilyClient

        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            return {"content": "API key missing", "urls": [], "result_count": 0}

        client   = TavilyClient(api_key=api_key)
        response = client.search(
            query        = query,
            max_results  = max_results,
            search_depth = "basic",
            include_answer = True,
        )

        content = web_search(query, max_results)
        urls    = [r.get("url", "") for r in response.get("results", [])]

        return {
            "content"      : content,
            "urls"         : urls,
            "result_count" : len(response.get("results", [])),
            "has_answer"   : bool(response.get("answer")),
        }

    except Exception as e:
        return {"content": str(e), "urls": [], "result_count": 0}


# ── Main (test run) ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_queries = [
        "DHL sustainability progress 2024 electric vehicles",
        "logistics industry carbon emissions reduction 2024",
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Tool call: web_search('{query}')")
        print(f"{'='*60}")
        result = web_search(query, max_results=2)
        print(result[:600])
        print("...")
