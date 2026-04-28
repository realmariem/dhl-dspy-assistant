"""
Phase 1 - Atomic Q&A Pipeline
Level 1: Simple DSPy Signature + Groq LLM
Level 2: ChainOfThought multi-interaction

MLflow dashboard: mlflow ui --port 5000
"""

import os
import json
import time
from pathlib import Path
from dotenv import load_dotenv

import dspy
import mlflow

import sys
sys.path.insert(0, '/content/drive/MyDrive/dhl-dspy-assistant/src/signatures')

from signatures.qa_signature import BasicQA, ReasonedQA

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────

CHUNKS_PATH      = Path("/content/drive/MyDrive/dhl-dspy-assistant/data/chunks.json")
MLFLOW_TRACKING  = "sqlite:////content/drive/MyDrive/dhl-dspy-assistant/data/mlflow.db"
EXPERIMENT_NAME  = "DHL-Phase1-AtomicQA"

# Groq model 
GROQ_MODEL = "groq/meta-llama/llama-4-scout-17b-16e-instruct"
 

# ── LLM Setup ─────────────────────────────────────────────────────────────────

def setup_lm() -> dspy.LM:
    """Configure DSPy to use Groq's LLM."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY not found.\n"
            "Get a free key at https://console.groq.com\n"
            "Then add to .env: GROQ_API_KEY=your_key_here"
        )
    lm = dspy.LM(model=GROQ_MODEL, api_key=api_key)
    dspy.configure(lm=lm)
    print(f" LLM configured: {GROQ_MODEL}")
    return lm


# ── Load Chunks ───────────────────────────────────────────────────────────────

def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        chunks = json.load(f)
    print(f" Loaded {len(chunks)} chunks from {path}")
    return chunks


def get_context(chunks: list[dict], page_nums: list[int]) -> str:
    """Retrieve chunks by page number for simple context injection."""
    selected = [c for c in chunks if any(p in c["page_nums"] for p in page_nums)]
    return "\n\n---\n\n".join(c["text"] for c in selected)


# ── Level 1: Atomic Q&A Module ────────────────────────────────────────────────

class AtomicQAModule(dspy.Module):
    """
    Level 1 — Simplest possible pipeline:
    context + question → answer
    No retrieval yet (passing context manually).
    """
    def __init__(self):
        super().__init__()
        self.qa = dspy.Predict(BasicQA)

    def forward(self, context: str, question: str) -> dspy.Prediction:
        return self.qa(context=context, question=question)


# ── Level 2: ChainOfThought Multi-Interaction Module ──────────────────────────

class ChainOfThoughtQAModule(dspy.Module):
    """
    Level 2 — Adds explicit reasoning step before answering.
    Demonstrates multi-interaction: the model first reasons, then answers.
    """
    def __init__(self):
        super().__init__()
        self.qa = dspy.ChainOfThought(ReasonedQA)

    def forward(self, context: str, question: str) -> dspy.Prediction:
        return self.qa(context=context, question=question)


# ── MLflow Tracking ───────────────────────────────────────────────────────────

def run_with_tracking(module, module_name: str,
                      context: str, question: str,
                      chunks: list[dict]) -> dict:
    """
    Run a module and log everything to MLflow:
    - inputs (question, context length)
    - outputs (answer, reasoning if present)
    - latency
    - metadata
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"{module_name}_{int(time.time())}"):

        # Log inputs
        mlflow.log_param("module",          module_name)
        mlflow.log_param("model",           GROQ_MODEL)
        mlflow.log_param("question",        question)
        mlflow.log_param("context_words",   len(context.split()))
        mlflow.log_param("total_chunks",    len(chunks))

        # Run the module and measure latency
        start = time.time()
        prediction = module(context=context, question=question)
        latency = time.time() - start

        # Log outputs and metrics
        mlflow.log_metric("latency_seconds", round(latency, 3))
        mlflow.log_metric("answer_words",    len(prediction.answer.split()))

        mlflow.log_text(prediction.answer, "answer.txt")
        mlflow.log_text(context[:2000],    "context_preview.txt")

        if hasattr(prediction, "reasoning"):
            mlflow.log_text(prediction.reasoning, "reasoning.txt")
            mlflow.log_metric("reasoning_words", len(prediction.reasoning.split()))

        result = {
            "question"  : question,
            "answer"    : prediction.answer,
            "latency"   : round(latency, 3),
            "reasoning" : getattr(prediction, "reasoning", None),
        }

        print(f"\n{'='*60}")
        print(f"Module   : {module_name}")
        print(f"Question : {question}")
        print(f"Latency  : {latency:.2f}s")
        if result["reasoning"]:
            print(f"\nReasoning:\n{result['reasoning']}")
        print(f"\nAnswer:\n{result['answer']}")
        print(f"{'='*60}\n")

        return result


# ── Demo Questions ─────────────────────────────────────────────────────────────

DEMO_QUESTIONS = [
    {
        "question"  : "What is DHL's target for electric vehicles in pick-up and delivery by 2030?",
        "page_nums" : [34],
    },
    {
        "question"  : "How much did DHL spend on decarbonization in 2024 and what were the main cost drivers?",
        "page_nums" : [33],
    },
    {
        "question"  : "What percentage of DHL's energy comes from renewable sources and how many sites are certified?",
        "page_nums" : [35],
    },
]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n DHL DSPy Assistant — Phase 1: Atomic Q&A\n")

    # Setup
    setup_lm()
    chunks = load_chunks()

    # Instantiate both modules
    atomic_module = AtomicQAModule()
    cot_module    = ChainOfThoughtQAModule()

    print(f"\n MLflow tracking → {MLFLOW_TRACKING}")
    print(f"   Run: mlflow ui --backend-store-uri {MLFLOW_TRACKING} --port 5000")
    print(f"   Then open: http://localhost:5000\n")

    # Run demo questions through both modules
    for item in DEMO_QUESTIONS:
        context = get_context(chunks, item["page_nums"])

        print(f"\n{'─'*60}")
        print(f" LEVEL 1 — Atomic (no reasoning trace)")
        run_with_tracking(
            atomic_module, "AtomicQA",
            context, item["question"], chunks
        )

        print(f" LEVEL 2 — ChainOfThought (explicit reasoning)")
        run_with_tracking(
            cot_module, "ChainOfThoughtQA",
            context, item["question"], chunks
        )

    print("\n Phase 1 complete!")
    print(f"   View results: mlflow ui --backend-store-uri {MLFLOW_TRACKING} --port 5000")


if __name__ == "__main__":
    main()
