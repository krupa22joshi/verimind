"""Evaluate the VeriMind pipeline with RAGAS plus abstention-specific metrics.

Run the API first, then:  python evaluation/ragas_eval.py
"""

import argparse
import json
import os
from pathlib import Path

import httpx
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)

TESTSET = Path(__file__).parent / "testset.json"
ENV_FILE = Path(__file__).parent.parent / ".env"


def gemini_key() -> str:
    """The judge model uses the same key as the backend: env var first, then .env."""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.getenv(name):
            return os.environ[name]
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and value.strip():
                return value.strip()
    raise SystemExit("GEMINI_API_KEY is not set in the environment or .env.")


def query_api(base_url: str, question: str) -> dict:
    response = httpx.post(
        f"{base_url}/ask", json={"question": question}, timeout=300.0
    )
    response.raise_for_status()
    return response.json()


def abstention_metrics(records: list[dict]) -> dict[str, float]:
    """Did abstention fire exactly where the corpus cannot support an answer?"""
    true_positive = sum(r["expected"] and r["abstained"] for r in records)
    false_positive = sum(not r["expected"] and r["abstained"] for r in records)
    false_negative = sum(r["expected"] and not r["abstained"] for r in records)

    precision = true_positive / (true_positive + false_positive or 1)
    recall = true_positive / (true_positive + false_negative or 1)
    f1 = 2 * precision * recall / (precision + recall or 1)
    return {
        "abstention_precision": round(precision, 3),
        "abstention_recall": round(recall, 3),
        "abstention_f1": round(f1, 3),
        "silent_hallucination_rate": round(false_negative / len(records), 3),
        "over_abstention_rate": round(false_positive / len(records), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=os.getenv("API_URL", "http://localhost:8000"))
    parser.add_argument("--model", default="gemini-3.8-flash")
    args = parser.parse_args()

    cases = json.loads(TESTSET.read_text(encoding="utf-8"))

    samples = []
    abstention_records = []
    for case in cases:
        result = query_api(args.base_url, case["question"])
        abstention_records.append(
            {"expected": case["expect_abstention"], "abstained": result["abstained"]}
        )
        # RAGAS scores answered cases; abstentions are scored separately below.
        if not result["abstained"]:
            samples.append(
                {
                    "user_input": case["question"],
                    "retrieved_contexts": [e["text"] for e in result["evidence"]],
                    "response": result["answer"],
                    "reference": case["ground_truth"],
                }
            )

    print("\n=== Abstention behaviour ===")
    for name, value in abstention_metrics(abstention_records).items():
        print(f"{name:32s} {value}")

    if not samples:
        print("\nNo answered cases to score with RAGAS.")
        return

    evaluator_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=args.model, max_output_tokens=8000, google_api_key=gemini_key()
        )
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    )

    scores = evaluate(
        dataset=EvaluationDataset.from_list(samples),
        metrics=[
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )

    print(f"\n=== RAGAS ({len(samples)} answered case(s)) ===")
    print(scores)


if __name__ == "__main__":
    main()
