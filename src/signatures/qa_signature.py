"""
Phase 1 - DSPy Signatures : 
for each reasoning step, type the input/output contracts.

Signatures are like function hints for LLMs:
  - They tell DSPy WHAT to do (not how)
  - The optimizer will later learn HOW to do it best
"""

import dspy

# ── Signature 1: Atomic Q&A (Level 1 - simplest) ────────────────────

class BasicQA(dspy.Signature):
    """
    Answer a question about DHL sustainability using provided context.
    Be factual, concise and cite specific numbers or targets when available.
    """
    context  : str = dspy.InputField(desc="Relevant passages from the DHL 2024 Sustainability Report")
    question : str = dspy.InputField(desc="User's question about DHL sustainability, operations or strategy")
    answer   : str = dspy.OutputField(desc="Factual answer grounded in the provided context, 2-4 sentences")


# ── Signature 2: Chain-of-Thought Q&A (Level 2 - adds reasoning trace) ───────

class ReasonedQA(dspy.Signature):
    """
    Answer a question about DHL sustainability with explicit step-by-step reasoning.
    First identify the key facts in the context, then synthesize your answer.
    """
    context   : str = dspy.InputField(desc="Relevant passages from the DHL 2024 Sustainability Report")
    question  : str = dspy.InputField(desc="User's question about DHL sustainability, operations or strategy")
    #add reasoning step 
    reasoning : str = dspy.OutputField(desc="Step-by-step reasoning: what facts are relevant and how they connect")
    answer    : str = dspy.OutputField(desc="Final answer grounded in reasoning, 2-4 sentences with specific figures")


# ── Signature 3: Multi-hop Q&A (Level 2 - connects across multiple sources) ──

class MultiHopQA(dspy.Signature):
    """
    Answer a complex question that requires connecting information from multiple
    passages of the DHL sustainability report. Synthesize a coherent answer.
    """
    context_1 : str = dspy.InputField(desc="First relevant passage from the DHL report")
    context_2 : str = dspy.InputField(desc="Second relevant passage from the DHL report")
    question  : str = dspy.InputField(desc="Complex question requiring information from both contexts")
    reasoning : str = dspy.OutputField(desc="How the two passages connect to answer the question")
    answer    : str = dspy.OutputField(desc="Synthesized answer combining both sources, with specific figures")


# ── Signature 4: Query Rewriter (for retrieval improvement) ──────────────────

class QueryRewriter(dspy.Signature):
    """
    Rewrite a user question into a better search query for retrieving
    relevant chunks from a sustainability report. Make it keyword-rich.
    """
    question      : str = dspy.InputField(desc="Original user question")
    search_query  : str = dspy.OutputField(desc="Optimized keyword-rich search query for document retrieval")


# ── Signature 5: Answer Evaluator (for building golden dataset scores) ────────

class AnswerFaithfulness(dspy.Signature):
    """
    Evaluate whether the given answer is faithful to the provided context.
    Only use information present in the context, not external knowledge.
    """
    context   : str = dspy.InputField(desc="Source context from the DHL report")
    question  : str = dspy.InputField(desc="The question that was asked")
    answer    : str = dspy.InputField(desc="The answer to evaluate")
    score     : float = dspy.OutputField(desc="Faithfulness score from 0.0 (hallucinated) to 1.0 (fully grounded)")
    reasoning : str   = dspy.OutputField(desc="Brief explanation of the score")
