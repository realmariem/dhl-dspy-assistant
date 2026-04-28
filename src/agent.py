"""
Phase 3 - ReAct Agent
DSPy ReAct agent that orchestrates tools to answer DHL questions.

ReAct = Reasoning + Acting
The agent loop:
    1. THINK  → reason about what information is needed
    2. ACT    → call a tool (retrieve_dhl_docs or web_search)
    3. OBSERVE→ read the tool output
    4. REPEAT → until enough info to answer
    5. ANSWER → generate final response

This is "multi-interaction" —
unlike Phase 1 : only LLM call once,
this time : 
the LLM calls tools multiple times 
before producing a final answer.

"""

import os
import sys
import time
import json

sys.path.insert(0, '/content/drive/MyDrive/dhl-dspy-assistant/src')

from dotenv import load_dotenv
import dspy
import mlflow

from signatures.agent_signature import DHLAgentSignature
from tools.tool_registry        import get_tools, describe_tools
from phase1_pipeline            import setup_lm

load_dotenv()


# ── Config ────────────────────────────────────────────────────────────────────

MLFLOW_TRACKING = (
    "sqlite:////content/drive/MyDrive/dhl-dspy-assistant/data/mlflow.db"
    #if os.path.exists("/content/drive")
    #else "sqlite:///data/mlflow.db"
)
EXPERIMENT_NAME = "DHL-Phase3-ReActAgent"
MAX_HOPS        = 4    # max tool calls per question


# ── Agent Module ──────────────────────────────────────────────────────────────

class DHLReActAgent(dspy.Module):
    """
    ReAct agent for DHL sustainability Q&A.

    Uses dspy.ReAct which implements the Reasoning+Acting loop:
    - Automatically decides which tool to call
    - Reads tool outputs and decides if more calls are needed
    - Produces final answer when satisfied
    """

    def __init__(self, tools: list, max_hops: int = MAX_HOPS):
        super().__init__()
        self.agent = dspy.ReAct(
            signature = DHLAgentSignature,
            tools     = tools,
            max_iters = max_hops,
        )

    def forward(self, question: str) -> dspy.Prediction:
        return self.agent(question=question)


# ── MLflow Tracking ───────────────────────────────────────────────────────────

def run_agent_with_tracking(agent     : DHLReActAgent,
                             question  : str) -> dict:
    """
    Run the ReAct agent and log everything to MLflow:
    - Question and answer
    - Latency
    - Number of tool calls made
    - Which tools were used
    - The full reasoning trace
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"ReAct_{int(time.time())}"):

        mlflow.log_param("question",  question)
        mlflow.log_param("max_hops",  MAX_HOPS)
        mlflow.log_param("module",    "DHLReActAgent")

        # Run the agent
        start      = time.time()
        prediction = agent(question=question)
        latency    = time.time() - start

        # Extract trajectory (tool calls + observations)
        trajectory     = getattr(prediction, "trajectory", {})
        tool_calls     = _extract_tool_calls(trajectory)
        tools_used     = list(set(t["tool"] for t in tool_calls))
        num_tool_calls = len(tool_calls)

        # Log metrics
        mlflow.log_metric("latency_seconds", round(latency, 3))
        mlflow.log_metric("num_tool_calls",  num_tool_calls)
        mlflow.log_metric("answer_words",    len(prediction.answer.split()))

        # Log params
        mlflow.log_param("tools_used",       str(tools_used))
        mlflow.log_param("num_tools_used",   len(tools_used))

        # Log artifacts
        mlflow.log_text(prediction.answer,          "answer.txt")
        mlflow.log_text(json.dumps(tool_calls, indent=2), "tool_calls.json")
        mlflow.log_text(json.dumps(trajectory,  indent=2,
                                   default=str),    "full_trajectory.json")

        # Print results
        _print_results(question, prediction, tool_calls, latency)

        return {
            "question"      : question,
            "answer"        : prediction.answer,
            "latency"       : round(latency, 3),
            "tool_calls"    : tool_calls,
            "tools_used"    : tools_used,
            "num_tool_calls": num_tool_calls,
        }


def _extract_tool_calls(trajectory: dict) -> list[dict]:
    """Parse DSPy trajectory to extract tool call history."""
    tool_calls = []
    if not trajectory:
        return tool_calls

    for key, value in trajectory.items():
        if "tool_name" in key or "action" in key.lower():
            tool_calls.append({
                "step" : key,
                "tool" : str(value),
            })
        elif "observation" in key.lower():
            if tool_calls:
                tool_calls[-1]["observation"] = str(value)[:200]

    return tool_calls


def _print_results(question   : str,
                   prediction : dspy.Prediction,
                   tool_calls : list[dict],
                   latency    : float):
    """Pretty print agent results to console."""
    print(f"\n{'='*65}")
    print(f" Question : {question}")
    print(f"  Latency  : {latency:.2f}s")
    print(f"  Tool calls: {len(tool_calls)}")

    if tool_calls:
        print(f"\n Reasoning Trace:")
        for i, call in enumerate(tool_calls, 1):
            print(f"   Step {i}: called '{call.get('tool', '?')}'")
            if "observation" in call:
                print(f"           → {call['observation'][:100]}...")

    print(f"\n Answer:\n{prediction.answer}")
    print(f"{'='*65}\n")


# ── Demo Questions ────────────────────────────────────────────────────────────
# Designed to test different tool usage patterns:
# Q1 → should use retrieve_dhl_docs only (answer is in the report)
# Q2 → should use web_search only (needs current external info)
# Q3 → should use BOTH tools (needs report data + external context)

DEMO_QUESTIONS = [
    # Internal report question
    "What is DHL's 2030 target for electric vehicles and what progress have they made so far?",

    # External question
    "What are the latest industry trends in sustainable logistics for 2024?",

    # Multi-hop: needs both report + web
    "How does DHL's carbon reduction progress compare to other major logistics companies?",
]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n DHL DSPy Assistant — Phase 3: ReAct Agent\n")

    # Setup LLM
    setup_lm()

    # Initialize tools
    tools = get_tools()
    describe_tools()

    # Initialize agent
    agent = DHLReActAgent(tools=tools, max_hops=MAX_HOPS)
    print(f"\n ReAct agent initialized with {len(tools)} tools, max_hops={MAX_HOPS}")
    print(f" MLflow tracking → {MLFLOW_TRACKING}\n")

    # Run demo questions
    results = []
    for question in DEMO_QUESTIONS:
        result = run_agent_with_tracking(agent, question)
        results.append(result)

    # Summary
    print(f"\n{'='*65}")
    print(f" Session Summary")
    print(f"{'='*65}")
    print(f"{'Question':<55} {'Tools':>8} {'Latency':>8}")
    print(f"{'-'*65}")
    for r in results:
        q = r['question'][:52] + "..." if len(r['question']) > 52 else r['question']
        print(f"{q:<55} {r['num_tool_calls']:>8} {r['latency']:>7.2f}s")

    print(f"\n Phase 3 complete!")
    print(f"   View results in MLflow experiment: {EXPERIMENT_NAME}")


if __name__ == "__main__":
    main()
