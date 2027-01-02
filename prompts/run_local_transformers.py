"""Run Chaymae's three existing prompts on the same 30 questions with local Qwen.

Run from CodeRoute root, after installing the project dependencies:
    .venv/Scripts/python prompts/run_local_transformers.py --project-root .

For a separate preparation folder, --definitions-dir can point to its prompts/.
Results are written beside this script and can be resumed safely.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

try:
    from .review_sheet import write_review_sheet
except ImportError:  # direct script execution
    from review_sheet import write_review_sheet


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_definitions(path: Path):
    module_path = path / "compare_prompts.py"
    if not module_path.exists():
        raise FileNotFoundError(f"Missing prompt definitions: {module_path}")
    spec = importlib.util.spec_from_file_location("chaymae_prompt_definitions", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--definitions-dir", type=Path, help="Folder with compare_prompts.py and questions_30.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--limit", type=int, default=90, help="Number of question/strategy pairs to run")
    parser.add_argument("--validate-only", action="store_true", help="Check inputs without loading a language model")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    if not (project_root / "src" / "rag" / "retriever.py").exists():
        parser.error("--project-root must be the CodeRoute repository")
    definitions_dir = (args.definitions_dir or project_root / "prompts").resolve()
    definitions = load_definitions(definitions_dir)
    questions = [json.loads(line) for line in (definitions_dir / "questions_30.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(questions) != 30 or len({q["id"] for q in questions}) != 30:
        raise ValueError("Exactly 30 distinct questions required")
    if len(definitions.STRATEGIES) != 3:
        raise ValueError("Exactly three prompt strategies required")

    sys.path.insert(0, str(project_root))
    if args.validate_only:
        chunks = {json.loads(line)["chunk_id"] for line in
                  (project_root / "data" / "rag_index" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()}
        if any(q["expected_chunk_id"] not in chunks for q in questions if q["expected_chunk_id"]):
            raise ValueError("At least one expected passage is absent from the index")
        print("Valid: 30 questions, 3 strategies, all expected passages in index")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.rag.retriever import RuleRetriever

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16 if device.type == "cuda" else torch.float32
    ).to(device)
    model.eval()
    retriever = RuleRetriever()

    tasks = [(q, name, instruction) for q in questions for name, instruction in definitions.STRATEGIES.items()]
    tasks = tasks[:args.limit]
    output_path = HERE / "prompt_results_transformers.jsonl"
    existing = []
    if output_path.exists():
        existing = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    completed = {(row["id"], row["strategy"]) for row in existing}

    retrieval = {q["id"]: retriever.search(q["question"], top_k=5) for q in questions}
    with output_path.open("a", encoding="utf-8") as output:
        for q, strategy, instruction in tasks:
            if (q["id"], strategy) in completed:
                continue
            passages = retrieval[q["id"]]
            context_ids = {p.doc_id for p in passages}
            prompt = definitions.prompt_text(instruction, q["question"], passages)
            input_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt"
            ).to(device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                output_ids = model.generate(input_ids, attention_mask=torch.ones_like(input_ids),
                                            max_new_tokens=args.max_new_tokens, do_sample=False,
                                            pad_token_id=tokenizer.eos_token_id)
            answer = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
            cited = re.findall(r"\[([A-Z][A-Z0-9_]*)\]", answer)
            row = {
                "id": q["id"], "question": q["question"], "expected_chunk_id": q["expected_chunk_id"],
                "strategy": strategy, "answer": answer,
                "retrieved_chunk_ids": [p.chunk_id for p in passages],
                "retrieved_doc_ids": sorted(context_ids), "cited_doc_ids": cited,
                "all_citations_in_context": bool(cited) and all(doc in context_ids for doc in cited),
                "abstained": definitions.NOT_FOUND.lower() in answer.lower(),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000),
                "model": MODEL, "temperature": 0,
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            print(q["id"], strategy, row["elapsed_ms"], "ms", flush=True)

    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 90 or len({(r["id"], r["strategy"]) for r in rows}) != 90:
        print(f"Partial run: {len(rows)}/90 results", flush=True)
        return
    if not write_review_sheet(rows, HERE / "review_90.csv"):
        print("Preserved existing human review in review_90.csv", flush=True)
    summary = {"model": MODEL, "questions": 30, "strategies": list(definitions.STRATEGIES),
               "same_top_5_for_each_strategy": True, "temperature": 0,
               "questions_sha256": sha256(definitions_dir / "questions_30.jsonl"),
               "index_sha256": sha256(project_root / "data" / "rag_index" / "faiss.index"),
               "human_fidelity_review": "pending", "metrics": {}}
    for strategy in definitions.STRATEGIES:
        subset = [row for row in rows if row["strategy"] == strategy]
        positive = [row for row in subset if row["expected_chunk_id"]]
        negative = [row for row in subset if not row["expected_chunk_id"]]
        summary["metrics"][strategy] = {
            "valid_citation_rate_on_in_corpus": sum(row["all_citations_in_context"] for row in positive) / len(positive),
            "abstention_rate_on_out_of_corpus": sum(row["abstained"] for row in negative) / len(negative),
            "mean_latency_ms": round(sum(row["elapsed_ms"] for row in subset) / len(subset)),
            "fidelity_rate": None,
        }
    (HERE / "summary_transformers.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
