"""Our own byte-level BPE tokenizer, deterministic chat template and codec.

The tokenizer is trained from random initialization on open text. Nothing from
a vendor tokenizer is loaded. The Python chat builder is authoritative; the
``chat_template.jinja`` written beside it is the same algorithm for external
tooling.

Retrieved evidence is data. A content string that contains our control tokens is
rejected rather than silently parsed as roles; the memory layer quotes and
defuses retrieved text before it reaches this builder.

One renderer is authoritative: :func:`build_chat_text`. The Jinja template is
written for external tooling and must render the same string; it is **not** a
security boundary, because Jinja cannot reject a role token inside content. Any
inference path must call this builder, never the template directly.

An assistant turn ends at ``<eos>``. Generation must also stop when the model
emits a role token, so a turn can never run into the next role boundary; use
:func:`chat_stop_strings` for that list. An unknown role is an error in the
builder and a visible ``<unk-role:NAME>`` marker in the Jinja template, never a
silent drop.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from ..util import (
    atomic_write_text,
    json_dumps,
    normalize_text,
    sha256_bytes,
    sha256_text,
)

MAX_TEMPLATE_LENGTH = 262144

SPECIAL_TOKENS: list[str] = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<system>",
    "<user>",
    "<assistant>",
    "<tool>",
    "<evidence>",
    "<end_evidence>",
]

ROLE_OPEN: dict[str, str] = {
    "system": "<system>",
    "user": "<user>",
    "assistant": "<assistant>",
    "tool": "<tool>",
}
VALID_ROLES = frozenset(ROLE_OPEN)

CHAT_TEMPLATE_JINJA = """{% if messages and messages[0]['role'] == 'system' %}<bos><system>{{ messages[0]['content'] }}{% set rest = messages[1:] %}{% else %}<bos>{% set rest = messages %}{% endif %}{% for message in rest %}{% if message['role'] == 'user' %}<user>{{ message['content'] }}{% elif message['role'] == 'assistant' %}<assistant>{{ message['content'] }}{% elif message['role'] == 'tool' %}<tool>{{ message['content'] }}{% else %}<unk-role:{{ message['role'] }}>{% endif %}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}"""

# The second control-token family the memory layer defuses (``<|im_start|>``
# style). Both layers must reject the same strings, so the builder checks this
# pattern as well as the literal special tokens above.
CONTROL_TOKEN_RE = re.compile(r"<\|[^|>]*\|>")

# A look-alike must not pass the check (N-AI-01). Cyrillic and Greek letters that
# render as Latin ones are folded before the comparison; NFKC already folds the
# full-width forms and casefold folds the case.
_CONFUSABLES = str.maketrans(
    {
        "\u0430": "a",
        "\u0432": "b",
        "\u0435": "e",
        "\u043a": "k",
        "\u043c": "m",
        "\u043d": "h",
        "\u043e": "o",
        "\u0440": "p",
        "\u0441": "c",
        "\u0442": "t",
        "\u0443": "y",
        "\u0445": "x",
        "\u0455": "s",
        "\u0456": "i",
        "\u0458": "j",
        "\u0501": "d",
        "\u051b": "q",
        "\u0475": "v",
        "\u051d": "w",
        "\u0261": "g",
        "\u03b1": "a",
        "\u03b2": "b",
        "\u03b5": "e",
        "\u03b9": "i",
        "\u03ba": "k",
        "\u03bd": "v",
        "\u03bf": "o",
        "\u03c1": "p",
        "\u03c4": "t",
        "\u03c5": "u",
        "\u03c7": "x",
        "\u03c9": "w",
    }
)


def _check_text(content: str) -> str:
    """The string the control-token check compares. Never the rendered text.

    NFKC, then casefold, then the look-alike fold, then a strip of invisible
    characters (``Cf``) and combining marks (``Mn``), so a tag cannot be hidden
    inside one. The caller still renders ``content`` unchanged.
    """

    folded = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", content).casefold())
    folded = folded.translate(_CONFUSABLES)
    return "".join(
        character for character in folded if unicodedata.category(character) not in {"Cf", "Mn"}
    )


EVIDENCE_OPEN = "<evidence>"
EVIDENCE_CLOSE = "<end_evidence>"

# The assistant turn ends at the end-of-sequence token. A model that keeps
# generating past it would write into the next role, so the same strings are
# also generation stop strings.
TURN_END_TOKEN = "<eos>"
CHAT_STOP_STRINGS: tuple[str, ...] = (TURN_END_TOKEN, "<user>", "<system>", "<tool>")


def chat_stop_strings() -> list[str]:
    """Strings that end an assistant turn during generation.

    ``<eos>`` is the real turn end; the role tokens are a guard so a model that
    emits ``<user>`` cannot start a turn the caller did not write.
    """

    return list(CHAT_STOP_STRINGS)


class ChatTemplateError(ValueError):
    """The message list is not renderable by the Bubba chat template."""


def _content_of(message: dict[str, Any]) -> str:
    if not isinstance(message, dict):
        raise ChatTemplateError(f"message must be a dict, got {type(message).__name__}")
    if "content" not in message or not isinstance(message["content"], str):
        raise ChatTemplateError("every message needs a string 'content'")
    content = message["content"]
    checked = _check_text(content)
    for token in SPECIAL_TOKENS:
        if token in checked:
            raise ChatTemplateError(
                f"content contains the control token {token!r}; retrieved text must be "
                "quoted and defused by the memory layer before it reaches the template"
            )
    match = CONTROL_TOKEN_RE.search(checked)
    if match is not None:
        raise ChatTemplateError(
            f"content contains the control token {match.group(0)!r}; retrieved text must "
            "be quoted and defused before it reaches the template"
        )
    return content


def _evidence_block(evidence: str) -> str:
    """Wrap a rendered evidence pack in the evidence fence, once.

    The pack is untrusted text. It may not contain the closing fence, because
    that would let a stored record end the block early and forge evidence.
    """

    if not isinstance(evidence, str):
        raise ChatTemplateError("evidence must be a string")
    text = evidence.strip()
    if not text:
        raise ChatTemplateError("evidence must not be empty")
    if text.startswith(EVIDENCE_OPEN) and text.endswith(EVIDENCE_CLOSE):
        inner = text[len(EVIDENCE_OPEN) : -len(EVIDENCE_CLOSE)]
        if EVIDENCE_CLOSE in inner:
            raise ChatTemplateError(
                "evidence contains the closing fence <end_evidence>; it must be defused first"
            )
        return text
    if EVIDENCE_CLOSE in text:
        raise ChatTemplateError(
            "evidence contains the closing fence <end_evidence>; it must be defused first"
        )
    return f"{EVIDENCE_OPEN}{text}{EVIDENCE_CLOSE}"


def build_chat_text(
    messages: Sequence[dict[str, Any]],
    add_generation_prompt: bool = True,
    evidence: str | None = None,
) -> str:
    """Render messages to our deterministic token-level chat string.

    One optional leading system message, then user/assistant/tool turns with no
    two consecutive turns in the same role and no leading assistant turn.

    ``evidence`` is a rendered evidence pack. It is placed in its own fence
    after the system turn (or after ``<bos>``), never inside message content, so
    a retrieved record cannot be parsed as a role.
    """

    if not messages:
        raise ChatTemplateError("messages must not be empty")
    roles = [m.get("role") if isinstance(m, dict) else None for m in messages]
    if any(role not in VALID_ROLES for role in roles):
        raise ChatTemplateError(f"unknown or missing role in {roles!r}")
    if roles.count("system") > 1:
        raise ChatTemplateError("only one system message is allowed")
    if "system" in roles and roles[0] != "system":
        raise ChatTemplateError("the system message must be the first message")
    body = roles[1:] if roles[0] == "system" else roles
    if body and body[0] == "assistant":
        raise ChatTemplateError("the first non-system message must be from the user")
    for previous, current in zip(body, body[1:], strict=False):
        if previous == current:
            raise ChatTemplateError(f"two consecutive {current!r} turns")
    parts = ["<bos>"]
    rest = list(messages)
    if messages[0]["role"] == "system":
        parts.append(ROLE_OPEN["system"])
        parts.append(_content_of(messages[0]))
        rest = list(messages[1:])
    if evidence is not None:
        parts.append(_evidence_block(evidence))
    for message in rest:
        parts.append(ROLE_OPEN[message["role"]])
        parts.append(_content_of(message))
    if add_generation_prompt:
        parts.append("<assistant>")
    text = "".join(parts)
    if len(text) > MAX_TEMPLATE_LENGTH:
        raise ChatTemplateError(
            f"rendered chat is {len(text)} characters, above the {MAX_TEMPLATE_LENGTH} limit"
        )
    return text


def train_bpe(
    documents: Iterable[str],
    vocab_size: int = 65536,
    out_path: str | Path | None = None,
    min_frequency: int = 2,
    show_progress: bool = False,
):
    """Train a byte-level BPE tokenizer from scratch on open text."""

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if vocab_size < len(SPECIAL_TOKENS) + 256:
        raise ValueError("vocab_size is too small to hold the special tokens")
    if vocab_size > 65536:
        raise ValueError("the Bubba tokenizer vocabulary is at most 65,536")
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=show_progress,
    )
    tokenizer.train_from_iterator(documents, trainer=trainer)
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(out_path))
    return tokenizer


class BubbaTokenizer:
    """A wrapper over our trained tokenizer plus the chat template."""

    def __init__(self, tokenizer: Any, max_length: int = MAX_TEMPLATE_LENGTH) -> None:
        if max_length > MAX_TEMPLATE_LENGTH:
            raise ValueError(f"max_length cannot exceed {MAX_TEMPLATE_LENGTH}")
        self._tokenizer = tokenizer
        self.max_length = max_length
        self.special_ids = {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS}
        missing = [token for token, value in self.special_ids.items() if value is None]
        if missing:
            raise ValueError(f"tokenizer is missing special tokens {missing!r}")
        self.pad_id = self.special_ids["<pad>"]
        self.bos_id = self.special_ids["<bos>"]
        self.eos_id = self.special_ids["<eos>"]

    @property
    def vocab_size(self) -> int:
        return int(self._tokenizer.get_vocab_size())

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self._tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        return [list(enc.ids) for enc in self._tokenizer.encode_batch(list(texts))]

    def apply_chat_template(
        self,
        messages: Sequence[dict[str, Any]],
        add_generation_prompt: bool = True,
        evidence: str | None = None,
    ) -> str:
        return build_chat_text(
            messages, add_generation_prompt=add_generation_prompt, evidence=evidence
        )

    def encode_chat(
        self,
        messages: Sequence[dict[str, Any]],
        add_generation_prompt: bool = True,
        max_length: int | None = None,
    ) -> list[int]:
        limit = self.max_length if max_length is None else min(max_length, self.max_length)
        ids = self.encode(self.apply_chat_template(messages, add_generation_prompt), False)
        if len(ids) > limit:
            raise ChatTemplateError(f"chat is {len(ids)} tokens, above the {limit}-token limit")
        return ids

    def compression_ratio(self, text: str) -> float:
        normalized = normalize_text(text)
        if not normalized:
            return 0.0
        return len(self.encode(normalized)) / float(len(normalized))

    def hash(self) -> str:
        return sha256_text(self._tokenizer.to_str())

    def save(self, directory: str | Path) -> dict[str, str]:
        """Write tokenizer.json, tokenizer_config.json and chat_template.jinja."""

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        tokenizer_json = directory / "tokenizer.json"
        atomic_write_text(tokenizer_json, self._tokenizer.to_str())
        config = {
            "tokenizer_class": "PreTrainedTokenizerFast",
            # Do not write a relative ``tokenizer_file`` here: Transformers
            # versions differ on whether they resolve it against the folder,
            # and older tiers try to open the literal "tokenizer.json". The
            # standard layout lets AutoTokenizer find tokenizer.json beside
            # this config in every version.
            "model_max_length": self.max_length,
            "bos_token": "<bos>",
            "eos_token": "<eos>",
            "pad_token": "<pad>",
            "unk_token": "<unk>",
            "add_bos_token": True,
            "add_eos_token": True,
            "clean_up_tokenization_spaces": False,
            "chat_template": CHAT_TEMPLATE_JINJA,
            "vocab_size": self.vocab_size,
            "normalization": "NFC",
            "lowercase": False,
            "digits": "split",
        }
        atomic_write_text(directory / "tokenizer_config.json", json.dumps(config, indent=2) + "\n")
        atomic_write_text(directory / "chat_template.jinja", CHAT_TEMPLATE_JINJA + "\n")
        return {
            "tokenizer.json": sha256_bytes(tokenizer_json.read_bytes()),
            "tokenizer_config.json": sha256_text(json_dumps(config)),
            "chat_template.jinja": sha256_text(CHAT_TEMPLATE_JINJA + "\n"),
        }

    @classmethod
    def from_file(cls, path: str | Path, max_length: int = MAX_TEMPLATE_LENGTH) -> BubbaTokenizer:
        from tokenizers import Tokenizer

        return cls(Tokenizer.from_file(str(path)), max_length=max_length)

    @classmethod
    def load(cls, directory: str | Path, max_length: int | None = None) -> BubbaTokenizer:
        from tokenizers import Tokenizer

        directory = Path(directory)
        tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        if max_length is None:
            config_path = directory / "tokenizer_config.json"
            if config_path.exists():
                config = json.loads(config_path.read_text(encoding="utf-8"))
                max_length = int(config.get("model_max_length", MAX_TEMPLATE_LENGTH))
            else:
                max_length = MAX_TEMPLATE_LENGTH
        return cls(tokenizer, max_length=max_length)

    def roundtrip_ok(self, text: str) -> bool:
        return self.decode(self.encode(text)) == text
