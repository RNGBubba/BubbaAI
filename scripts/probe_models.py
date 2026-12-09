"""Teacher-forced and greedy probe for the base and merged checkpoints.

Diagnostic output only: it loads exports and scores rows. It is not part of the
trainer or the console. It lives here, not in ``TrainWebsite/exports/``, so the
exports folder holds data only and the library is reached through one supported
path (audit XL-12).

    python scripts/probe_models.py
"""

from __future__ import annotations

import gc
import json

from _bootstrap import ROOT, ensure_repo_on_path

ensure_repo_on_path()

import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from bubba.serving.backend import TransformersBackend  # noqa: E402

RUN = ROOT / "TrainWebsite" / "exports" / "20261208-050113-0afb"
MODELS = [
    ("base", ROOT / "exports" / "bubba-1_785b-256k-non-moe"),
    ("merged-300", RUN / "merged-300"),
    ("merged-1000", RUN / "merged-1000"),
]
DATA = (
    ROOT
    / "TrainWebsite"
    / "data"
    / "datasets"
    / "roneneldan__TinyStories__default__train"
    / "shards"
)
OUT = ROOT / "TrainWebsite" / "exports"
PROMPT_CHARS = 200


def rows() -> list[str]:
    shard = sorted(DATA.glob("*.parquet"))[0]
    return pq.read_table(shard, columns=["text"]).column("text").to_pylist()


def make_prompts(all_rows: list[str]) -> list[dict[str, object]]:
    train = all_rows[40]
    return [
        {
            "name": "train_prefix_200",
            "prompt": train[:PROMPT_CHARS],
            "max_tokens": 48,
        },
        {
            "name": "train_paragraph",
            "prompt": train.split("\n\n", 1)[0] + "\n\n",
            "max_tokens": 48,
        },
        {
            "name": "user_prompt",
            "prompt": "Once upon a time, there was a little boy who lived in a village.",
            "max_tokens": 48,
        },
    ]


def score_rows(backend: TransformersBackend, texts: list[str]) -> dict[str, float]:
    """Continuation loss after the first PROMPT_CHARS characters."""

    total_loss = 0.0
    total_tokens = 0
    correct = 0.0
    torch = backend._torch
    with torch.no_grad():
        for text in texts:
            encoded = backend.tokenizer(
                text,
                return_tensors="pt",
                add_special_tokens=True,
                return_offsets_mapping=True,
            )
            full_ids = encoded["input_ids"]
            offsets = encoded["offset_mapping"][0].tolist()
            # Match trainer/data.py: special tokens and one EOS are part of the
            # training sequence. Mask whole tokens up to the first token that
            # reaches character 200; a separately tokenized prefix is not a
            # reliable boundary because BPE merges across it.
            eos = backend.tokenizer.eos_token_id
            if eos is not None and (not full_ids.shape[1] or int(full_ids[0, -1]) != int(eos)):
                full_ids = torch.cat(
                    [full_ids, torch.tensor([[int(eos)]], dtype=full_ids.dtype)], dim=1
                )
            prefix_len = 0
            for index, (_, end) in enumerate(offsets):
                if end >= PROMPT_CHARS:
                    prefix_len = index + 1
                    break
            if prefix_len == 0:
                prefix_len = len(offsets)
            full_ids = full_ids.to(backend.device)
            labels = full_ids.clone()
            labels[:, :prefix_len] = -100
            if int((labels != -100).sum()) == 0:
                continue
            out = backend.model(input_ids=full_ids, labels=labels)
            valid = labels[:, 1:] != -100
            logits = out.logits[:, :-1, :]
            predictions = logits.argmax(dim=-1)
            correct += float((predictions[valid] == labels[:, 1:][valid]).sum().item())
            count = int(valid.sum().item())
            total_loss += float(out.loss.item()) * count
            total_tokens += count
    return {
        "loss": round(total_loss / total_tokens, 4) if total_tokens else None,
        "token_acc": round(correct / total_tokens, 4) if total_tokens else None,
        "tokens": total_tokens,
    }


def main() -> int:
    all_rows = rows()
    prompts = make_prompts(all_rows)
    train_texts = all_rows[40:48]
    eval_texts = all_rows[0:8]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe-prompts-v2.json").write_text(
        json.dumps(prompts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    report: list[dict[str, object]] = []
    for name, path in MODELS:
        print(f"loading {name}: {path}", flush=True)
        backend = TransformersBackend(path)
        try:
            generations = []
            for prompt in prompts:
                result = backend.generate(
                    str(prompt["prompt"]),
                    max_tokens=int(prompt["max_tokens"]),
                    temperature=0.0,
                    top_p=1.0,
                )
                generations.append(
                    {
                        "name": prompt["name"],
                        "prompt": prompt["prompt"],
                        "text": result.text,
                        "usage": {
                            "prompt_tokens": result.prompt_tokens,
                            "completion_tokens": result.completion_tokens,
                        },
                    }
                )
                print(f"  {prompt['name']}: {result.text!r}", flush=True)
            train_score = score_rows(backend, train_texts)
            eval_score = score_rows(backend, eval_texts)
            print(
                f"  train continuation loss={train_score['loss']} acc={train_score['token_acc']}",
                flush=True,
            )
            print(
                f"  eval continuation loss={eval_score['loss']} acc={eval_score['token_acc']}",
                flush=True,
            )
            report.append(
                {
                    "model": name,
                    "path": str(path.relative_to(ROOT)),
                    "generations": generations,
                    "train_continuation": train_score,
                    "eval_continuation": eval_score,
                }
            )
        finally:
            del backend
            gc.collect()
            torch.cuda.empty_cache()
    (OUT / "probe-v2-results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
