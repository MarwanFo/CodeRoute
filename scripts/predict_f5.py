"""Run Marwan's saved S6 QLoRA extractor on one candidate message."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from train_f5_qlora import MODEL_NAME, messages_for


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.nlp.f5_schema import canonicalize_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True, help="French candidate message to extract")
    parser.add_argument("--raw", action="store_true", help="Also print the raw model response")
    args = parser.parse_args()
    adapter_dir = ROOT / "models/adapters/f5_s6_qlora"
    if not (adapter_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError("Train the S6 QLoRA adapter first")
    if not torch.cuda.is_available():
        raise RuntimeError("The saved 4-bit adapter runner requires CUDA")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, local_files_only=True, quantization_config=quant,
                                               device_map={"": 0}, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)
    model.eval()
    input_ids = tokenizer.apply_chat_template(messages_for(args.text, []), add_generation_prompt=True, return_tensors="pt").cuda()
    with torch.inference_mode():
        generated = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), max_new_tokens=190,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
    raw = tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
    result = canonicalize_json(raw, args.text)
    if args.raw:
        print("RAW:", raw)
    if result is None:
        raise SystemExit("Model did not return a JSON object matching the F5 schema")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
