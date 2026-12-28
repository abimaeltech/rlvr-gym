"""Longest-match tokenizer and domain action masks for the CPU curriculum."""

from __future__ import annotations

import json
import re

from rlvr_gym.verifiers.math import parse_expression

_PAD, _BOS, _EOS, _UNK = "<pad>", "<bos>", "<eos>", "<unk>"
_SPECIALS = (_PAD, _BOS, _EOS, _UNK)
_PIECE = re.compile(r"\s+|\d+|[A-Za-z_]+|[^\s]")


class Tokenizer:
    """Deterministic tokenizer.

    Longer vocabulary strings win, so a whole program or keyword can be one
    token while prompts still split into numbers, words, and punctuation.
    """

    def __init__(self, tokens: list[str]) -> None:
        ordered: list[str] = list(_SPECIALS)
        seen = set(ordered)
        for token in tokens:
            if not token or token in seen or token in _SPECIALS:
                continue
            ordered.append(token)
            seen.add(token)
        self.id_to_token = ordered
        self.token_to_id = {token: index for index, token in enumerate(ordered)}
        self.pad_id = self.token_to_id[_PAD]
        self.bos_id = self.token_to_id[_BOS]
        self.eos_id = self.token_to_id[_EOS]
        self.unk_id = self.token_to_id[_UNK]
        self.special_ids = [self.pad_id, self.bos_id, self.eos_id, self.unk_id]
        pieces = [token for token in ordered if token not in _SPECIALS]
        self._order = sorted(pieces, key=lambda token: (-len(token), token))

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def encode(self, text: str) -> list[int]:
        if text == "":
            raise ValueError("cannot encode an empty string")
        ids: list[int] = []
        index = 0
        length = len(text)
        while index < length:
            match: str | None = None
            for token in self._order:
                if text.startswith(token, index):
                    match = token
                    break
            if match is None:
                ids.append(self.unk_id)
                index += 1
            else:
                ids.append(self.token_to_id[match])
                index += len(match)
        return ids

    def decode(self, ids: list[int], *, skip_special: bool = True) -> str:
        parts: list[str] = []
        for raw in ids:
            token = self.id_to_token[int(raw)]
            if skip_special and token in _SPECIALS:
                continue
            parts.append(token)
        return "".join(parts)


def prompt_pieces(text: str) -> list[str]:
    return _PIECE.findall(text)


def _math_token_ok(token: str) -> bool:
    if any(char.isspace() for char in token):
        return False
    return parse_expression(token) is not None


def _json_token_ok(token: str) -> bool:
    try:
        json.loads(token)
    except json.JSONDecodeError:
        return False
    return True


def legal_completion_ids(tokenizer: Tokenizer, domain: str) -> list[int]:
    """Token ids the environment allows a completion to emit."""
    allowed: list[int] = []
    for index, token in enumerate(tokenizer.id_to_token):
        if token in _SPECIALS:
            continue
        if domain == "math" and _math_token_ok(token):
            allowed.append(index)
        elif domain == "json" and _json_token_ok(token):
            allowed.append(index)
        elif domain == "code" and token.startswith("def "):
            allowed.append(index)
    if not allowed:
        raise RuntimeError(f"no legal completion tokens for domain {domain}")
    return allowed


def banned_token_ids(tokenizer: Tokenizer, domain: str) -> list[int]:
    allowed = set(legal_completion_ids(tokenizer, domain))
    return [index for index in range(tokenizer.vocab_size) if index not in allowed]
