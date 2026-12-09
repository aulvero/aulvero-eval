# aulvero-eval

Evaluation for the **Aulvero** compact language models (French/English). Models are
evaluated from their Hugging Face exports (`aulvero-train/scripts/export_hf.py`), so the same
commands work for any `transformers` causal LM.

```bash
pip install -r requirements.txt
./run_eval.sh exports/kestrel-250m-instruct exports/kestrel-250m-base results/kestrel-250m
LIMIT=20 ./run_eval.sh ...      # quick smoke test
```

One 4-GPU node runs four suites in parallel:

| Suite | Model | Tasks |
|---|---|---|
| `instruct-mc` | Instruct | ARC-e/c, HellaSwag, PIQA, WinoGrande, OpenBookQA; FrenchBench ARC-c, HellaSwag, grammar, vocabulary; Belebele (fra); XWinograd (fr) |
| `base-mc` | Base | same as above |
| `instruct-ifeval` | Instruct | IFEval (chat template) |
| `instruct-gsm8k` | Instruct | GSM8K, 5-shot multi-turn, first 500 problems |

`chat_samples.md` holds greedy answers to fixed English/French prompts (identity, honesty,
harmlessness, maths, code; see `aulvero_eval/prompts.py`), and `summary.md` the score table
(`aulvero_eval/summarize.py`).

The RL stage of `aulvero-train` (`posttrain/grpo.py`) also reports greedy accuracy on held-out
IFEval-style constraints and GSM8K before and after reinforcement learning.
