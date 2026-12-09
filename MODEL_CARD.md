# Model card

The full model card lives at [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

Short version: `exports/bubba-1_785b-256k-with-moe` is the first public model.
The base weights start from random initialization at seed 0. A separate adapter
adds a 2,000-step QLoRA run on TinyStories, made in `fast` mode.

11 sidecars are present and **9 are active**. `liquid` and `recurrent` are
experimental and off by default: the public run skipped them, so their parts
hold no trained values.

No benchmark has been run on this model, so no capability is claimed. The two
154M folders are development exports, not trained language models.

Licence: Apache-2.0. Training data: TinyStories, CDLA-Sharing-1.0.
