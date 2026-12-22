"""Run live LLM evaluation against Groq Cloud and/or local Ollama. No stored answer templates."""
import argparse
import json
import re
import time
from pathlib import Path
from rag import Index, ProviderError, DEFAULT_PROVIDER, ask

root = Path(__file__).resolve().parent


def _ask_with_retry(index, question, provider, max_retries=2):
    for attempt in range(max_retries + 1):
        try:
            return ask(index, question, provider=provider)
        except ProviderError as e:
            if e.status_code == 429 and attempt < max_retries:
                m = re.search(r"Retry after\s+(\d+(?:\.\d+)?)", str(e))
                wait_s = min(30.0, (float(m.group(1)) if m else 6.0) + 1.5)
                print(f"Rate limited (429); waiting {wait_s:.1f}s before retry {attempt + 1}/{max_retries}...", flush=True)
                time.sleep(wait_s)
                continue
            raise


def run_provider(index, queries, provider, delay=0.0):
    print(f"\n================ Evaluating provider: {provider.upper()} ================", flush=True)
    results = []
    for n, test in enumerate(queries, 1):
        if n > 1 and delay > 0:
            time.sleep(delay)
        print(f"\n{n}. {test['question']}", flush=True)
        try:
            result = _ask_with_retry(index, test["question"], provider=provider)
        except ProviderError as e:
            print(f"ERROR ({e.status_code}): {e}", flush=True)
            results.append({"test": test, "error": str(e), "status_code": e.status_code, "citation_or_refusal_pass": False})
            continue
        cited = set(c["printed_page"] for c in result["sources"])
        retrieved = set(c["printed_page"] for c in result["retrieved"])
        t = result.get("timings", {})
        ok = (result["status"] == "not_found" if test.get("out_of_scope") else
              set(test["pages"]).issubset(cited) and result["status"] in ("answered", "partial"))
        print(f"Provider: {result['provider']} ({result['model']}) | Status: {result['status']} | "
              f"retrieved: {sorted(retrieved)} | cited: {sorted(cited)}")
        print(f"Timing: retrieval={t.get('retrieval_ms', 0):.0f}ms (embed={t.get('embedding_ms', 0):.0f}ms) | "
              f"gen={t.get('generation_ms', 0):.0f}ms (load={t.get('load_ms', 0):.0f}ms, "
              f"in={t.get('prompt_tokens', 0)}t, out={t.get('eval_tokens', 0)}t, reason={t.get('reasoning_tokens', 0)}t) | "
              f"total={result['elapsed_ms']}ms | ctx={t.get('context_chars', 0)} chars")
        for item in result["items"]:
            print(" -", item["claim"], item["source_ids"])
        print("Citation/refusal check:", "PASS" if ok else "REVIEW", flush=True)
        results.append({"test": test, "citation_or_refusal_pass": ok, "response": result})

    out_path = root / f"evaluation_results_{provider}.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (root / "evaluation_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    passed = sum(1 for r in results if r.get("citation_or_refusal_pass"))
    valid = [r["response"] for r in results if "response" in r]
    avg_ret = sum(r["retrieval_ms"] for r in valid) / len(valid) if valid else 0
    avg_gen = sum(r["generation_ms"] for r in valid) / len(valid) if valid else 0
    avg_tot = sum(r["elapsed_ms"] for r in valid) / len(valid) if valid else 0
    print(f"\n--- {provider.upper()} SUMMARY ---")
    print(f"Citation/refusal pass: {passed}/{len(results)} | Avg retrieval: {avg_ret:.0f}ms | "
          f"Avg gen: {avg_gen:.0f}ms | Avg total: {avg_tot:.0f}ms | Saved: {out_path.name}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate KLH AskAI against Groq and/or Ollama.")
    parser.add_argument("--provider", choices=["groq", "ollama", "both"], default=DEFAULT_PROVIDER,
                        help="Provider to evaluate (default: LLM_PROVIDER env or 'groq').")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Optional pause in seconds between queries (useful for Groq free-tier TPM limits).")
    args = parser.parse_args()
    index = Index()
    queries = json.loads((root / "tests" / "queries.json").read_text(encoding="utf-8"))
    providers = ["groq", "ollama"] if args.provider == "both" else [args.provider]
    for p in providers:
        run_provider(index, queries, p, delay=args.delay if p == "groq" else 0.0)
    print("\nCheck factual completeness manually against the original PDF. Citation coverage alone does not prove correctness.")


if __name__ == "__main__":
    main()
