# Open tokenizer corpus

This directory is used only by `scripts/build_tokenizer_65k.py`. It is not a
pretraining corpus and is not shipped inside either export.

- `wikitext2-train.txt` — WikiText-2 raw training text, downloaded from the
  PyTorch examples mirror:
  `https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt`.
  WikiText-2 is derived from Wikipedia and is distributed under CC BY-SA 3.0;
  retain attribution and share-alike terms.
- `gutenberg/pg*.txt` — Project Gutenberg public-domain ebooks, downloaded from
  `https://www.gutenberg.org/cache/epub/<id>/pg<id>.txt`. The downloaded IDs are
  recorded by the file names. Project Gutenberg terms apply; these texts are
  public domain in the United States.

The resulting 65,536-token byte-level BPE is a smoke/release-candidate
tokenizer, not the blueprint's 20-50 GB license-audited tokenizer. Retrain with
the full release corpus before claiming tokenizer quality. The manifest in
`checkpoints/tokenizer-65k/manifest.json` records every source path, the
character count, the vocabulary size and the tokenizer hash.
