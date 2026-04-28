"""
Phase 3 - Agent Signature
DSPy Signature for the ReAct agent that orchestrates tools.
"""

import dspy


class DHLAgentSignature(dspy.Signature):
    """
    You are an expert DHL logistics and sustainability analyst.
    Answer questions about DHL's sustainability strategy, operations,
    targets, and performance using the available tools.

    For questions about DHL's internal report data (targets, metrics,
    policies, progress): use the retrieve_dhl_docs tool.

    For questions requiring current news, industry context, or information
    beyond the report: use the web_search tool.

    For complex questions: use both tools and synthesize the answer.
    Always cite your sources (page numbers or URLs).
    """
    question : str = dspy.InputField(
        desc="User question about DHL sustainability, logistics, or operations"
    )
    answer   : str = dspy.OutputField(
        desc="Comprehensive answer with source citations (page numbers or URLs)"
    )
