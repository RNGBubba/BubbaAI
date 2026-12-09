# Releasing

The weights are 8.3 GB across four folders and are **not** in git. This is the
only supported distribution path.

## What ships

| Item | Where | In git? |
|---|---|---|
| Source, configs, tests, docs | repository | yes |
| `exports/*/manifest.json`, `README.md`, tokenizer, config shims | repository | yes |
| `exports/*/model.safetensors` | artifact store | **no** |
| `checkpoints/` | local only | **no** |
| `store/` (live memory) | local only, never published | **no** |

`.gitignore` excludes weights, the store and caches. `.gitattributes` marks
binary formats so a checkout never tries to diff them.

## Local caches

`.cache/pip`, the two venvs and `unsloth_compiled_cache/` are not part of a
release. `python scripts/clean_env.py` reports their size and deletes nothing;
add `--apply` to remove them (audit `R-15`).

## Upload an export

1. Verify the folder is self-contained: `config.json`, `tokenizer.json`,
   `tokenizer_config.json`, `chat_template.jinja`, `modeling_bubba.py`,
   `configuration_bubba.py`, `generation_config.json`, `bubba_export.json`,
   `manifest.json`, `configs/architecture-release.json`, `README.md`.
2. Check the weight hash against `manifest.json`:

   ```bash
   ./.venv/Scripts/python.exe - <<'PY'
   import hashlib, json, pathlib
   folder = pathlib.Path("exports/bubba-1_785b-256k-non-moe")
   digest = hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()
   manifest = json.loads((folder / "manifest.json").read_text())
   print(digest)
   print(manifest["files"].get("model.safetensors"))
   assert digest == manifest["files"]["model.safetensors"]
   PY
   ```

3. Upload the folder to the Hub (or a DVC remote) under a name that states the
   training stage, for example `bubba-1.785b-256k-non-moe-untrained`.
4. Record the artifact URL and the hash in `CHANGELOG.md`.
5. Do not upload `checkpoints/` or `store/`.

## Verify a download

```bash
python scripts/hf_export_check.py --model exports/bubba-1_785b-256k-non-moe
```

The check loads the folder, runs one forward pass and compares the manifest
hashes. It does not prove quality; the weights are untrained.

## The lock file

`requirements.lock` holds the exact pins the numbers in `reports/` came from, and
its first lines say which interpreter produced them:

```
# interpreter: 3.12.10
# extra-index: https://download.pytorch.org/whl/cu132
```

The lock targets the version in `.python-version` (3.12). `pyproject.toml` allows
`>=3.10`, so a 3.10 or 3.11 machine can build the package, but the lock was
frozen and checked on 3.12.10. `torch==2.15.0+cu132` is a CUDA wheel and is not
on PyPI, so the extra index is part of the lock, not an optional flag.

Run `python scripts/check_lock.py` after any change. CI runs it, and it fails
when the header names a different interpreter from `.python-version`, or when a
pin carries a local version and the lock has no extra index. To re-freeze, follow
the command in the lock header, replace the pins, and update the two header
lines.

## Versioning

- Tag the source `vX.Y.Z` when a release is cut.
- The export folder name carries the training stage, never a quality claim.
- `docs/MODEL_CARD.md` must match the folder you publish.
