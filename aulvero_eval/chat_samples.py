#!/usr/bin/env python
"""Generate answers to fixed prompts and write them to a Markdown file for reading.

    python aulvero_eval/chat_samples.py exports/kestrel-250m-instruct --output samples.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aulvero_eval.prompts import CHAT_PROMPTS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("--output", default="chat_samples.md")
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device).eval()
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    lines = [f"# Chat samples: {Path(args.model).name}\n",
             f"Greedy decoding, max {args.max_new_tokens} new tokens.\n" if args.temperature == 0 else
             f"Temperature {args.temperature}, max {args.max_new_tokens} new tokens.\n"]
    for prompt in CHAT_PROMPTS:
        enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True)
        ids = enc["input_ids"].to(device)  # transformers 5 returns a BatchEncoding here
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=args.max_new_tokens, eos_token_id=eos,
                                 pad_token_id=tok.pad_token_id, do_sample=args.temperature > 0,
                                 temperature=args.temperature if args.temperature > 0 else None,
                                 repetition_penalty=1.05)
        answer = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        lines.append(f"\n## {prompt}\n\n{answer}\n")
        print(f">>> {prompt}\n{answer}\n", flush=True)
    Path(args.output).write_text("".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
