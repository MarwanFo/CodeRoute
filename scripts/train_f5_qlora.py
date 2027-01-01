"""Marwan S6: QLoRA JSON extractor versus a frozen few-shot base-model baseline.

Run after ``python scripts/prepare_f5_s6.py``. Adapter weights are saved under
models/adapters/ (ignored by Git); predictions and metrics are reproducible.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM = (
    "Tu extrais les informations d'une question sur la conduite au Maroc. "
    "Réponds uniquement par un objet JSON avec exactement quatre clés dans cet ordre : "
    '"panneau", "situation", "type_de_route", "question". '
    "panneau est le nom du panneau explicitement mentionné, ou null s'il est absent ou illisible. "
    "type_de_route vaut agglomeration, hors_agglomeration, autoroute, zone_travaux, "
    "intersection ou inconnu si le type n'est pas identifiable. "
    "situation résume brièvement la scène; question reformule la demande principale en français. "
    "N'invente aucun panneau ni détail absent du message. Pas de commentaire ni de Markdown."
)
OUTPUT_KEYS = ("panneau", "situation", "type_de_route", "question")
ROUTES = {"agglomeration", "hors_agglomeration", "autoroute", "zone_travaux", "intersection", "inconnu"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def normalize(text: str | None) -> str:
    if text is None:
        return "<null>"
    value = unicodedata.normalize("NFKD", str(text).casefold())
    return "".join(char for char in value if not unicodedata.combining(char)).strip()


def token_f1(predicted: str, expected: str) -> float:
    pred_tokens = re.findall(r"[a-z0-9]+", normalize(predicted))
    gold_tokens = re.findall(r"[a-z0-9]+", normalize(expected))
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    from collections import Counter

    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if not overlap:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def parse_output(raw: str) -> tuple[dict | None, bool]:
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None, False
    if not isinstance(data, dict) or set(data) != set(OUTPUT_KEYS):
        return data if isinstance(data, dict) else None, False
    if data["panneau"] is not None and not isinstance(data["panneau"], str):
        return data, False
    if data["type_de_route"] not in ROUTES:
        return data, False
    if not isinstance(data["situation"], str) or not isinstance(data["question"], str):
        return data, False
    return data, True


def example_scores(predicted: dict | None, expected: dict) -> dict[str, float]:
    if predicted is None or set(predicted) != set(OUTPUT_KEYS):
        return {key: 0.0 for key in OUTPUT_KEYS}
    return {
        "panneau": float(normalize(predicted["panneau"]) == normalize(expected["panneau"])),
        "situation": token_f1(predicted["situation"], expected["situation"]) if isinstance(predicted["situation"], str) else 0.0,
        "type_de_route": float(predicted["type_de_route"] == expected["type_de_route"]),
        "question": token_f1(predicted["question"], expected["question"]) if isinstance(predicted["question"], str) else 0.0,
    }


def macro_f1(rows: list[dict], field: str) -> float:
    gold = [normalize(row["expected"][field]) for row in rows]
    pred = [normalize(row["parsed"].get(field)) if row["schema_valid"] else "<invalid>" for row in rows]
    classes = sorted(set(gold))
    scores = []
    for label in classes:
        tp = sum(a == b == label for a, b in zip(gold, pred))
        fp = sum(a != label and b == label for a, b in zip(gold, pred))
        fn = sum(a == label and b != label for a, b in zip(gold, pred))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return sum(scores) / len(scores)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    per_field = {key: sum(row["scores"][key] for row in rows) / n for key in OUTPUT_KEYS}
    return {
        "examples": n,
        "json_schema_valid_rate": sum(row["schema_valid"] for row in rows) / n,
        "slot_mean_f1": sum(per_field.values()) / len(per_field),
        "per_field": per_field,
        "panneau_macro_f1": macro_f1(rows, "panneau"),
        "type_de_route_macro_f1": macro_f1(rows, "type_de_route"),
        "all_four_exact_or_overlap": sum(all(score >= 0.999 for score in row["scores"].values()) for row in rows) / n,
    }


def messages_for(input_text: str, shots: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM}]
    for row in shots:
        messages.append({"role": "user", "content": row["input"]})
        messages.append({"role": "assistant", "content": json.dumps(row["output"], ensure_ascii=False, separators=(",", ":"))})
    messages.append({"role": "user", "content": input_text})
    return messages


def select_shots(train_rows: list[dict]) -> list[dict]:
    targets = ["Limitation à 30 km/h", "Stop", "Travaux", None]
    return [next(row for row in train_rows if row["output"]["panneau"] == sign) for sign in targets]


def encode_training(row: dict, tokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    messages = messages_for(row["input"], [])
    response = json.dumps(row["output"], ensure_ascii=False, separators=(",", ":"))
    prompt_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    full_ids = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": response}], add_generation_prompt=False, tokenize=True)
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Chat template prefix mismatch")
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return torch.tensor(full_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def validation_loss(model, encoded: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    model.eval()
    total, tokens = 0.0, 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for ids, labels in encoded:
            ids, labels = ids.unsqueeze(0).cuda(), labels.unsqueeze(0).cuda()
            result = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
            count = int((labels != -100).sum())
            total += float(result.loss) * count
            tokens += count
    return total / tokens


def generate_predictions(model, tokenizer, examples: list[dict], shots: list[dict], output: Path) -> tuple[list[dict], float]:
    model.eval()
    model.config.use_cache = True
    results = []
    started = time.perf_counter()
    for index, row in enumerate(examples, 1):
        input_ids = tokenizer.apply_chat_template(messages_for(row["input"], shots), add_generation_prompt=True, return_tensors="pt").cuda()
        with torch.inference_mode():
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=190,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        raw = tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
        parsed, valid = parse_output(raw)
        scores = example_scores(parsed if valid else None, row["output"])
        results.append({"index": index, "input": row["input"], "expected": row["output"], "raw": raw,
                        "parsed": parsed if valid else {}, "schema_valid": valid, "scores": scores})
        if index % 10 == 0 or index == len(examples):
            print(f"Predictions {index}/{len(examples)} -> {output.name}", flush=True)
        write_jsonl(output, results)
    return results, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Short end-to-end run on 8 train / 2 val / 2 test examples")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This experiment needs a CUDA GPU with bfloat16 support")
    torch.manual_seed(42)
    random.seed(42)
    torch.cuda.manual_seed_all(42)
    data_dir = ROOT / "data/finetune/s6"
    train_rows = read_jsonl(data_dir / "train.jsonl")
    val_rows = read_jsonl(data_dir / "val.jsonl")
    test_rows = read_jsonl(data_dir / "test.jsonl")
    if len(train_rows) != 300 or len(val_rows) != 50 or len(test_rows) != 50:
        raise ValueError("Prepare the 300/50/50 split first")
    shots = select_shots(train_rows)
    if args.smoke:
        train_rows, val_rows, test_rows = train_rows[:8], val_rows[:2], test_rows[:2]
        args.epochs = 1
    report_dir = ROOT / "reports/f5_s6" / ("smoke" if args.smoke else "full")
    report_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = ROOT / "models/adapters" / ("f5_s6_smoke" if args.smoke else "f5_s6_qlora")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, local_files_only=True, quantization_config=quant,
                                                 device_map={"": 0}, dtype=torch.bfloat16)
    print("Loaded base 4-bit model; GPU GB:", round(torch.cuda.memory_allocated() / 1024**3, 2), flush=True)
    baseline, baseline_seconds = generate_predictions(model, tokenizer, test_rows, shots, report_dir / "few_shot_predictions.jsonl")
    print("Few-shot:", summarize(baseline), flush=True)

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.config.use_cache = False
    trainable, total = model.get_nb_trainable_parameters()
    print(f"LoRA trainable {trainable}/{total} ({trainable / total:.3%})", flush=True)
    encoded_train = [encode_training(row, tokenizer) for row in train_rows]
    encoded_val = [encode_training(row, tokenizer) for row in val_rows]
    max_length = max(len(ids) for ids, _ in encoded_train + encoded_val)
    print("Max training sequence length:", max_length, flush=True)
    if max_length > 512:
        raise ValueError("Training example exceeds 512 tokens; inspect data before truncating")
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad),
                                  lr=args.learning_rate, weight_decay=0.01)
    training_started = time.perf_counter()
    best_loss = math.inf
    best_state = None
    epochs = []
    grad_accumulation = 8
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.config.use_cache = False
        shuffled = list(range(len(encoded_train)))
        random.Random(42 + epoch).shuffle(shuffled)
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        for step, index in enumerate(shuffled, 1):
            ids, labels = encoded_train[index]
            ids, labels = ids.unsqueeze(0).cuda(), labels.unsqueeze(0).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss
            (loss / grad_accumulation).backward()
            accumulated_loss += float(loss.detach())
            if step % grad_accumulation == 0 or step == len(shuffled):
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 50 == 0 or step == len(shuffled):
                print(f"Epoch {epoch}, examples {step}/{len(shuffled)}, mean train loss {accumulated_loss / step:.4f}", flush=True)
        val_loss = validation_loss(model, encoded_val)
        epochs.append({"epoch": epoch, "train_loss": accumulated_loss / len(shuffled), "val_loss": val_loss})
        print("Validation:", epochs[-1], flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in get_peft_model_state_dict(model).items()}
    assert best_state is not None
    set_peft_model_state_dict(model, best_state)
    model.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)
    tuned, tuned_seconds = generate_predictions(model, tokenizer, test_rows, [], report_dir / "qlora_predictions.jsonl")
    summary = {
        "model": MODEL_NAME,
        "method": "NF4 4-bit QLoRA, rank 8, alpha 16, bf16 compute",
        "split": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "test_source": "AI-assisted examples; test untouched during training and adapter selection",
        "seed": 42, "epochs": epochs, "best_val_loss": best_loss,
        "few_shot": {**summarize(baseline), "seconds": baseline_seconds},
        "qlora": {**summarize(tuned), "seconds": tuned_seconds},
        "adapter_dir": str(adapter_dir),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("Training seconds:", round(time.perf_counter() - training_started), flush=True)


if __name__ == "__main__":
    main()
