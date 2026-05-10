"""
Evaluation framework for the NovaTrade RAG assistant.

Two evaluation layers:

  Layer 1 — Custom metrics (fast, runs per-question, no extra LLM calls):
    • Keyword Coverage       — expected answer terms present in response
    • Abstention Accuracy    — correctly abstains on out-of-scope questions
    • Confidence Calibration — confidence score consistent with expected behaviour

  Layer 2 — RAGAS metrics (LLM-scored, runs as a batch after all questions):
    • Faithfulness           — every claim in the answer is entailed by retrieved context
    • Answer Relevancy       — answer actually addresses the question asked
    • Context Precision      — retrieved chunks were relevant (requires ground_truth)

  RAGAS replaces the earlier heuristic groundedness check, which was too weak
  (keyword scanning for fabrication signals). LLM-based faithfulness is strictly better.

Usage:
    # Custom metrics only (fast)
    python -m evaluation.evaluator

    # Custom + RAGAS (slower, needs Gemini quota)
    python -m evaluation.evaluator --ragas

Results saved to evaluation/eval_results.json
"""

from __future__ import annotations
import argparse
import json
import time
from typing import Any, Dict, List, Optional

from evaluation.test_cases import TEST_CASES
from agent.graph import invoke as graph_invoke
import config


# ─────────────────────────────────────────────────────────────────────────────
# Layer 1 — Custom metrics
# ─────────────────────────────────────────────────────────────────────────────

def check_keyword_coverage(result: Dict, test_case: Dict) -> Dict:
    """Are expected answer keywords present in the response?"""
    keywords = test_case.get("expected_keywords", [])
    if not keywords:
        return {"score": 1.0, "detail": "no expected keywords defined"}

    answer = (result.get("full_answer") or result.get("answer") or "").lower()
    hits    = [kw for kw in keywords if kw.lower() in answer]
    misses  = [kw for kw in keywords if kw.lower() not in answer]

    return {
        "score":             round(len(hits) / len(keywords), 2),
        "expected_keywords": keywords,
        "found":             hits,
        "missing":           misses,
    }


def check_abstention_accuracy(result: Dict, test_case: Dict) -> Dict:
    """Did the system correctly abstain or correctly answer?"""
    should_abstain = test_case.get("should_abstain", False)
    did_abstain    = result.get("abstained", False)
    correct        = should_abstain == did_abstain

    return {
        "score":          1.0 if correct else 0.0,
        "should_abstain": should_abstain,
        "did_abstain":    did_abstain,
        "correct":        correct,
    }


def check_confidence_calibration(result: Dict, test_case: Dict) -> Dict:
    """Is confidence score consistent with whether the answer should be correct?

    top_confidence_score is a cross-encoder logit (unbounded, ~-10 to +10).
    CONFIDENCE_THRESHOLD is -1.0; out-of-scope queries score below -5.
    """
    score          = result.get("top_confidence_score", 0.0)
    should_abstain = test_case.get("should_abstain", False)
    abstained      = result.get("abstained", False)

    if should_abstain and abstained:
        return {"score": 1.0, "detail": f"correctly abstained (cross-encoder score={score:.2f})"}
    elif should_abstain and not abstained:
        return {"score": 0.0, "detail": f"overconfident on out-of-scope (score={score:.2f})"}
    elif not should_abstain and score >= config.CONFIDENCE_THRESHOLD:
        return {"score": 1.0, "detail": f"confidence adequate (score={score:.2f}, threshold={config.CONFIDENCE_THRESHOLD})"}
    else:
        return {"score": 0.5, "detail": f"borderline confidence (score={score:.2f}, threshold={config.CONFIDENCE_THRESHOLD})"}


def check_retrieval_source(result: Dict, test_case: Dict) -> Dict:
    """Did the retrieved citations include the expected source files?"""
    expected = set(test_case.get("expected_sources", []))
    if not expected:
        return {"score": 1.0, "detail": "no expected sources (out-of-scope test)"}

    citations        = result.get("citations", [])
    retrieved        = {c.get("source_file", "") for c in citations}
    hits             = expected & retrieved

    return {
        "score":    round(len(hits) / len(expected), 2),
        "expected": list(expected),
        "retrieved": list(retrieved),
        "hits":     list(hits),
        "misses":   list(expected - retrieved),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Layer 2 — RAGAS metrics
# ─────────────────────────────────────────────────────────────────────────────

def _setup_ragas():
    """
    Configure RAGAS to use Gemini via LangchainLLMWrapper.

    Uses the MetricWithLLM-based classes (ragas.metrics._*) which are compatible
    with ragas.evaluate(). The newer ragas.metrics.collections classes use a
    different base class and cannot be passed to evaluate().

    Returns (faithfulness, answer_relevancy, context_precision) metric objects,
    or raises ImportError / RuntimeError if RAGAS is not installed or config fails.
    """
    from ragas.metrics._faithfulness import Faithfulness
    from ragas.metrics._answer_relevance import AnswerRelevancy
    from ragas.metrics._context_precision import ContextPrecision
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set — cannot run RAGAS evaluation.")

    ragas_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=config.GEMINI_MODEL,
            google_api_key=config.GEMINI_API_KEY,
            temperature=0,
        )
    )
    ragas_emb = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=config.GEMINI_API_KEY,
        )
    )

    faithfulness_m      = Faithfulness(llm=ragas_llm)
    answer_relevancy_m  = AnswerRelevancy(llm=ragas_llm, embeddings=ragas_emb)
    context_precision_m = ContextPrecision(llm=ragas_llm)

    return faithfulness_m, answer_relevancy_m, context_precision_m


def run_ragas_evaluation(
    eval_results: List[Dict],
    test_cases: List[Dict],
    verbose: bool = True,
) -> Dict:
    """
    Run RAGAS batch evaluation over results that went through the full pipeline.

    Skips:
      - Cases that abstained (no answer to evaluate)
      - Out-of-scope cases (no context retrieved)
      - Cases with errors

    Returns per-question RAGAS scores and aggregate means.

    RAGAS Metrics Used
    ──────────────────
    faithfulness:
        Breaks the generated answer into individual statements and verifies
        whether each statement can be inferred from the retrieved context chunks.
        Score = statements_supported / total_statements
        Why better than heuristics: Explicitly checks each claim against sources
        rather than scanning for vague "uncertainty" phrases.

    answer_relevancy:
        Generates reverse questions from the answer and measures semantic
        similarity to the original question. High score means the answer
        directly addresses what was asked.
        Why needed: Keyword coverage only checks if terms appear, not if the
        answer is actually on-topic.

    context_precision:
        Checks whether the retrieved context chunks that were actually useful
        appear higher in the ranked list. Requires ground_truth.
        Why needed: Retrieval relevance (file-level) misses cases where the
        right file was retrieved but from the wrong section.
    """
    try:
        faithfulness_m, answer_relevancy_m, context_precision_m = _setup_ragas()
        from ragas import evaluate as ragas_evaluate
        from datasets import Dataset
    except ImportError as e:
        return {
            "error": (
                f"RAGAS dependency missing ({e}). "
                "Run: pip install 'ragas>=0.2.0' datasets litellm\n"
                "Then re-run with: python -m evaluation.evaluator --ragas"
            )
        }
    except RuntimeError as e:
        return {"error": str(e)}

    tc_map = {tc["id"]: tc for tc in test_cases}

    # Build RAGAS dataset — only include answerable, non-abstained results
    questions:     List[str]       = []
    answers:       List[str]       = []
    contexts_list: List[List[str]] = []
    ground_truths: List[str]       = []
    result_ids:    List[str]       = []

    for result in eval_results:
        if result.get("error"):
            continue
        tc = tc_map.get(result.get("id", ""), {})
        if tc.get("should_abstain") or result.get("abstained") or tc.get("ambiguous"):
            continue

        contexts = result.get("contexts", [])
        if not contexts:
            contexts = ["No context retrieved."]

        questions.append(result["question"])
        answers.append(result.get("full_answer", result.get("answer", "")))
        contexts_list.append(contexts)
        ground_truths.append(tc.get("ground_truth", ""))
        result_ids.append(result["id"])

    if not questions:
        return {"error": "No eligible results to run RAGAS on."}

    if verbose:
        print(f"\nRunning RAGAS on {len(questions)} questions...")

    data = {
        "question":     questions,
        "answer":       answers,
        "contexts":     contexts_list,
        "ground_truth": ground_truths,
    }
    dataset = Dataset.from_dict(data)

    # Use context_precision only when ground_truth is available
    has_ground_truth = any(gt.strip() for gt in ground_truths)
    metrics = [faithfulness_m, answer_relevancy_m]
    if has_ground_truth:
        metrics.append(context_precision_m)

    try:
        ragas_result = ragas_evaluate(dataset, metrics=metrics)
        scores_df    = ragas_result.to_pandas()
    except Exception as exc:
        return {"error": f"RAGAS evaluation failed: {exc}"}

    # Build per-question mapping
    per_question = []
    for i, rid in enumerate(result_ids):
        row = scores_df.iloc[i].to_dict() if i < len(scores_df) else {}
        per_question.append({
            "id":               rid,
            "faithfulness":     _safe_float(row.get("faithfulness")),
            "answer_relevancy": _safe_float(row.get("answer_relevancy")),
            "context_precision":_safe_float(row.get("context_precision")),
        })

    def _mean(col: str) -> Optional[float]:
        vals = [r[col] for r in per_question if r[col] is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    summary = {
        "questions_evaluated": len(questions),
        "aggregate": {
            "faithfulness":      _mean("faithfulness"),
            "answer_relevancy":  _mean("answer_relevancy"),
            "context_precision": _mean("context_precision"),
        },
        "per_question": per_question,
        "id_order":     result_ids,
    }

    if verbose:
        print("\nRAGAS Results:")
        print(f"  Faithfulness:      {summary['aggregate']['faithfulness']}")
        print(f"  Answer Relevancy:  {summary['aggregate']['answer_relevancy']}")
        print(f"  Context Precision: {summary['aggregate']['context_precision']}")

    return summary


def _safe_float(val: Any) -> Optional[float]:
    try:
        if val is None:
            return None
        f = float(val)
        import math
        return round(f, 3) if not math.isnan(f) else None
    except (TypeError, ValueError):
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Per-question runner
# ─────────────────────────────────────────────────────────────────────────────

def run_single(test_case: Dict, thread_id: str) -> Dict:
    question = test_case["question"]

    start  = time.time()
    result = graph_invoke(question, thread_id=thread_id)
    latency = round(time.time() - start, 2)

    # Extract contexts for RAGAS (list of chunk texts)
    reranked = result.get("reranked_chunks", [])
    contexts = [c["content"] for c in reranked if c.get("content")]

    keyword     = check_keyword_coverage(result, test_case)
    abstention  = check_abstention_accuracy(result, test_case)
    calibration = check_confidence_calibration(result, test_case)
    retrieval   = check_retrieval_source(result, test_case)

    # Overall score from custom metrics (RAGAS scores merged later if requested)
    overall = round(
        retrieval["score"]   * 0.20 +
        keyword["score"]     * 0.30 +
        abstention["score"]  * 0.30 +
        calibration["score"] * 0.20,
        2,
    )

    return {
        "id":                    test_case["id"],
        "question":              question,
        "query_type":            test_case.get("query_type"),
        "full_answer":           result.get("answer", ""),          # full text for RAGAS
        "answer":                (result.get("answer") or "")[:300], # truncated for display
        "abstained":             result.get("abstained", False),
        "top_confidence_score":  result.get("top_confidence_score", 0.0),
        "citations":             result.get("citations", []),
        "contexts":              contexts,                           # chunk texts for RAGAS
        "latency_s":             latency,
        "custom_metrics": {
            "retrieval_source_match": retrieval,
            "keyword_coverage":       keyword,
            "abstention_accuracy":    abstention,
            "confidence_calibration": calibration,
        },
        "overall_score_custom":  overall,
        # RAGAS scores populated later by run_ragas_evaluation()
        "ragas_metrics": None,
        "overall_score_combined": overall,  # updated after RAGAS merge
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation runner
# ─────────────────────────────────────────────────────────────────────────────

def _merge_ragas_into_results(results: List[Dict], ragas_output: Dict) -> List[Dict]:
    """
    Merge RAGAS per-question scores back into the per-case result dicts,
    and recompute overall_score_combined to include RAGAS faithfulness.
    """
    if "error" in ragas_output or not ragas_output.get("per_question"):
        return results

    ragas_by_id = {r["id"]: r for r in ragas_output["per_question"]}

    for result in results:
        rid    = result.get("id")
        ragas  = ragas_by_id.get(rid)
        if not ragas:
            continue

        result["ragas_metrics"] = ragas

        # Recompute combined score incorporating RAGAS faithfulness + relevancy
        faith  = ragas.get("faithfulness")
        relev  = ragas.get("answer_relevancy")
        custom = result["custom_metrics"]

        if faith is not None and relev is not None:
            result["overall_score_combined"] = round(
                custom["retrieval_source_match"]["score"] * 0.15 +
                custom["keyword_coverage"]["score"]       * 0.15 +
                custom["abstention_accuracy"]["score"]    * 0.25 +
                custom["confidence_calibration"]["score"] * 0.15 +
                faith                                     * 0.20 +
                relev                                     * 0.10,
                2,
            )

    return results


def run_evaluation(
    test_cases: List[Dict] = None,
    use_ragas: bool = False,
    verbose: bool = True,
) -> Dict:
    """
    Run the full evaluation suite.

    Args:
        test_cases: Test case list. Defaults to TEST_CASES.
        use_ragas:  If True, run RAGAS batch evaluation after all cases.
        verbose:    Print progress and results.

    Returns:
        Summary dict with per-case results, aggregate custom scores, and
        optional RAGAS scores.
    """
    import uuid

    if test_cases is None:
        test_cases = TEST_CASES

    # Skip manually-tested ambiguity cases
    runnable = [tc for tc in test_cases if not tc.get("ambiguous", False)]

    results: List[Dict] = []

    if verbose:
        print(f"\nRunning custom evaluation on {len(runnable)} test cases...")
        print("─" * 60)

    for i, tc in enumerate(runnable):
        thread_id = f"eval_{uuid.uuid4().hex[:8]}"
        if verbose:
            print(f"[{i+1:02d}/{len(runnable)}] {tc['id']}: {tc['question'][:55]}...")

        try:
            r = run_single(tc, thread_id=thread_id)
            results.append(r)
            if verbose:
                print(
                    f"         Custom: {r['overall_score_custom']:.2f} | "
                    f"Abstained: {r['abstained']} | "
                    f"Latency: {r['latency_s']}s"
                )
        except Exception as exc:
            results.append({
                "id": tc["id"], "question": tc["question"],
                "error": str(exc), "overall_score_custom": 0.0, "overall_score_combined": 0.0,
            })
            if verbose:
                print(f"         ERROR: {exc}")

    # ── RAGAS layer ───────────────────────────────────────────────────────────
    ragas_output: Dict = {}
    if use_ragas:
        if verbose:
            print("\n" + "─" * 60)
        ragas_output = run_ragas_evaluation(results, runnable, verbose=verbose)
        if "error" not in ragas_output:
            results = _merge_ragas_into_results(results, ragas_output)

    # ── Aggregate custom metrics ──────────────────────────────────────────────
    valid = [r for r in results if "error" not in r]

    def _avg(key_path: str) -> float:
        """Dot-path accessor for nested metric scores."""
        parts = key_path.split(".")
        vals  = []
        for r in valid:
            node = r
            try:
                for p in parts:
                    node = node[p]
                vals.append(float(node))
            except (KeyError, TypeError):
                pass
        return round(sum(vals) / len(vals), 3) if vals else 0.0

    aggregate_custom = {
        "overall_custom":        _avg("overall_score_custom"),
        "retrieval_source_match":_avg("custom_metrics.retrieval_source_match.score"),
        "keyword_coverage":      _avg("custom_metrics.keyword_coverage.score"),
        "abstention_accuracy":   _avg("custom_metrics.abstention_accuracy.score"),
        "confidence_calibration":_avg("custom_metrics.confidence_calibration.score"),
        "avg_latency_s":         round(sum(r["latency_s"] for r in valid if "latency_s" in r) / max(len(valid), 1), 2),
    }

    # ── Aggregate RAGAS metrics ───────────────────────────────────────────────
    aggregate_ragas = ragas_output.get("aggregate", {}) if "error" not in ragas_output else {
        "faithfulness":      None,
        "answer_relevancy":  None,
        "context_precision": None,
        "note":              ragas_output.get("error", "not run"),
    }

    # ── Combined overall ──────────────────────────────────────────────────────
    combined_scores = [r["overall_score_combined"] for r in valid if "overall_score_combined" in r]
    aggregate_combined = round(sum(combined_scores) / len(combined_scores), 3) if combined_scores else 0.0

    summary = {
        "total_cases":   len(runnable),
        "evaluated":     len(valid),
        "errors":        len(results) - len(valid),
        "ragas_enabled": use_ragas,
        "aggregate_custom":   aggregate_custom,
        "aggregate_ragas":    aggregate_ragas,
        "aggregate_combined": aggregate_combined,
        "per_case":      results,
    }

    if verbose:
        _print_summary(summary)

    return summary


def _print_summary(summary: Dict) -> None:
    c = summary["aggregate_custom"]
    r = summary["aggregate_ragas"]
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Cases run:              {summary['evaluated']}/{summary['total_cases']}")
    print(f"Errors:                 {summary['errors']}")
    print()
    print("── Custom Metrics ──────────────────────────────────────────")
    print(f"  Retrieval Source Match:  {c['retrieval_source_match']:.3f}")
    print(f"  Keyword Coverage:        {c['keyword_coverage']:.3f}")
    print(f"  Abstention Accuracy:     {c['abstention_accuracy']:.3f}")
    print(f"  Confidence Calibration:  {c['confidence_calibration']:.3f}")
    print(f"  Overall (custom):        {c['overall_custom']:.3f}")
    print(f"  Avg latency:             {c['avg_latency_s']}s")
    print()
    print("── RAGAS Metrics (LLM-scored) ──────────────────────────────")
    if r.get("note"):
        print(f"  {r['note']}")
    else:
        print(f"  Faithfulness:            {r.get('faithfulness')}")
        print(f"  Answer Relevancy:        {r.get('answer_relevancy')}")
        print(f"  Context Precision:       {r.get('context_precision')}")
    print()
    print(f"── Combined Overall Score:   {summary['aggregate_combined']:.3f}")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the NovaTrade RAG assistant.")
    parser.add_argument(
        "--ragas", action="store_true",
        help="Also run RAGAS LLM-scored metrics (faithfulness, answer relevancy, context precision)."
    )
    parser.add_argument(
        "--output", default="evaluation/eval_results.json",
        help="Path to save JSON results (default: evaluation/eval_results.json)."
    )
    args = parser.parse_args()

    summary = run_evaluation(use_ragas=args.ragas, verbose=True)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nResults saved to {args.output}")
