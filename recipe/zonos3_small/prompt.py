# SPDX-FileCopyrightText: Copyright (c) 2026 Zyphra & NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone SuperBPE tokenizer and Chat Format v1 TTS prompt builder for ZONOS3-Small."""

from __future__ import annotations

import bisect
import json
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Sequence

import torch

from .config import AUDIO_PAD_ID, EOA_ID, N_CODEBOOKS, TEXT_PAD_ID

BOS = 2
EOS = 3
BPE_OFFSET = 4
TOKENS: dict[str, int] = {
    "system": 40964,
    "user": 40965,
    "assistant": 40966,
    "end": 40967,
    "audio": 40968,
    "tts": 40969,
    "asr": 40970,
    "generate": 40971,
    "caption": 40972,
    "chat": 40973,
    **{f"speaker:{k}": 40974 + k for k in range(1, 17)},
    "stream": 40991,
    "more": 40992,
    "eot": 40993,
    "ahead": 40994,
    "skip": 40995,
    **{f"backchannel:{k}": 40995 + k for k in range(1, 17)},
    **{f"pause:{k}": 41011 + k for k in range(1, 11)},
    "pauses": 41022,
}
SYSTEM, USER, ASSISTANT, END, AUDIO = (TOKENS[k] for k in ("system", "user", "assistant", "end", "audio"))
PAUSE_EDGES = (0.35, 0.5, 0.65, 0.85, 1.15, 1.5, 2.0, 2.8, 3.7, 5.0)
SPECIAL_SURFACE = re.compile(r"\[(?P<bc>backchannel:)?speaker[: ](?P<k>\d{1,2})\]|\[pause:(?P<p>\d+(?:\.\d+)?)s?\]")

_WS = "\t\n\x0b\x0c\r\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"
_U16_L = (
    (0x1C89, 0x1C8A), (0xA7CB, 0xA7CD), (0xA7DA, 0xA7DC), (0x105C0, 0x105F3), (0x10D4A, 0x10D65),
    (0x10D6F, 0x10D85), (0x10EC2, 0x10EC4), (0x11380, 0x11389), (0x1138B, 0x1138B), (0x1138E, 0x1138E),
    (0x11390, 0x113B5), (0x113B7, 0x113B7), (0x113D1, 0x113D1), (0x113D3, 0x113D3), (0x11BC0, 0x11BE0),
    (0x13460, 0x143FA), (0x16100, 0x1611D), (0x16D40, 0x16D6C), (0x18CFF, 0x18CFF), (0x1E5D0, 0x1E5ED),
    (0x1E5F0, 0x1E5F0), (0x2EBF0, 0x2EE5D),
)
_U16_N = (
    (0x10D40, 0x10D49), (0x116D0, 0x116E3), (0x11BF0, 0x11BF9), (0x16130, 0x16139), (0x16D70, 0x16D79),
    (0x1CCF0, 0x1CCF9), (0x1E5F1, 0x1E5FA),
)
_ADDED = {"<|endoftext|>": 0, "<|pad|>": 1}
_ADDED_RX = re.compile("|".join(re.escape(k) for k in _ADDED))


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}


def _get_pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
    return {(word[i], word[i + 1]) for i in range(len(word) - 1)}


def _bpe(token: str, ranks: dict[tuple[str, str], int]) -> tuple[str, ...]:
    word = tuple(token)
    pairs = _get_pairs(word)
    if not pairs:
        return word
    while True:
        bigram = min(pairs, key=lambda p: ranks.get(p, float("inf")))
        if bigram not in ranks:
            break
        first, second = bigram
        new_word: list[str] = []
        i = 0
        while i < len(word):
            try:
                j = word.index(first, i)
            except ValueError:
                new_word.extend(word[i:])
                break
            new_word.extend(word[i:j])
            i = j
            if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                new_word.append(first + second)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        word = tuple(new_word)
        if len(word) == 1:
            break
        pairs = _get_pairs(word)
    return word


def _ranges(cps: list[int]) -> str:
    out, i = [], 0
    while i < len(cps):
        j = i
        while j + 1 < len(cps) and cps[j + 1] == cps[j] + 1:
            j += 1
        a, b = cps[i], cps[j]
        out.append(f"\\U{a:08x}" if a == b else f"\\U{a:08x}-\\U{b:08x}")
        i = j + 1
    return "".join(out)


def _letter_number_classes() -> tuple[str, str]:
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "zonos3"
    path = root / f"unicode_LN16_{unicodedata.unidata_version}.json"
    try:
        d = json.loads(path.read_text())
        return d["L"], d["N"]
    except (OSError, ValueError, KeyError):
        pass
    letters = {cp for a, b in _U16_L for cp in range(a, b + 1)}
    numbers = {cp for a, b in _U16_N for cp in range(a, b + 1)}
    for cp in range(0x110000):
        c = unicodedata.category(chr(cp))[0]
        if c == "L":
            letters.add(cp)
        elif c == "N":
            numbers.add(cp)
    L, N = _ranges(sorted(letters - numbers)), _ranges(sorted(numbers))
    try:
        root.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"L": L, "N": N}))
        tmp.replace(path)
    except OSError:
        pass
    return L, N


@lru_cache(1)
def _split_regex() -> re.Pattern:
    L, N = _letter_number_classes()
    return re.compile(f"[{N}]{{1,3}}| ?[^{_WS}{L}{N}]{{2,}}[\\r\\n/]*| +(?![^{_WS}])")


def pause_bucket(seconds: float) -> int | None:
    k = bisect.bisect_right(PAUSE_EDGES, float(seconds) + 1e-9)
    return k or None


class SuperBPE:
    """Byte-level SuperBPE tokenizer matching ``zonos3/tokenizer.json``."""

    def __init__(self, vocab: dict[str, int], merges: list) -> None:
        self.vocab = vocab
        self.ranks = {(tuple(m) if isinstance(m, list) else tuple(m.split(" ", 1))): i for i, m in enumerate(merges)}
        self.tokens: list[bytes] = [b""] * (max(vocab.values()) + 1)
        for s, i in vocab.items():
            self.tokens[i] = bytes(_BYTE_DECODER[ch] for ch in s)
        for s, i in _ADDED.items():
            self.tokens[i] = s.encode()
        self._split = _split_regex()
        self._piece = lru_cache(65536)(self._piece_ids)

    @classmethod
    def load(cls, path: str | Path) -> "SuperBPE":
        p = Path(path)
        if p.is_dir():
            p = p / "tokenizer.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        m = d["model"]
        return cls(m["vocab"], m["merges"])

    def _piece_ids(self, piece: str) -> tuple[int, ...]:
        mapped = "".join(_BYTE_ENCODER[b] for b in piece.encode("utf-8"))
        return tuple(self.vocab[s] for s in _bpe(mapped, self.ranks))

    def _encode_plain(self, text: str, out: list[int]) -> None:
        pos = 0
        for m in self._split.finditer(text):
            a, b = m.span()
            if a == b:
                continue
            if a > pos:
                out.extend(self._piece(text[pos:a]))
            out.extend(self._piece(text[a:b]))
            pos = b
        if pos < len(text):
            out.extend(self._piece(text[pos:]))

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        pos = 0
        for m in _ADDED_RX.finditer(text):
            if m.start() > pos:
                self._encode_plain(text[pos : m.start()], out)
            out.append(_ADDED[m.group()])
            pos = m.end()
        if pos < len(text):
            self._encode_plain(text[pos:], out)
        return out

    def text_ids(self, text: str) -> list[int]:
        return [i + BPE_OFFSET for i in self.encode(text)]

    def chat_text_ids(self, text: str) -> list[int]:
        out: list[int] = []
        pos = 0
        for m in SPECIAL_SURFACE.finditer(text):
            if m.group("p") is not None:
                k = pause_bucket(float(m.group("p")))
                if k is None:
                    continue
                special = TOKENS[f"pause:{k}"]
            else:
                k = int(m.group("k"))
                if not 1 <= k <= 16:
                    continue
                special = TOKENS[f"{backchannel if m.group(bc) else speaker}:{k}"]
            if m.start() > pos:
                out.extend(self.text_ids(text[pos : m.start()]))
            out.append(special)
            pos = m.end()
        if pos < len(text):
            out.extend(self.text_ids(text[pos:]))
        return out


class CtxSpan(NamedTuple):
    row: int
    rows: int
    x: int
    frames: torch.Tensor


class TTSPromptRows(NamedTuple):
    tokens: torch.Tensor  # [N, 11] int64
    ctx: list[CtxSpan]


def build_tts_prompt(
    tokenizer: SuperBPE,
    text: str,
    *,
    ref_latents: Sequence[tuple[torch.Tensor, str | None]] = (),
    instructions: str | Sequence[str] | None = None,
    x_tts: int = 2,
) -> TTSPromptRows:
    """Build Chat Format v1 TTS prompt rows ``[N, 11]`` plus context reference spans."""
    entries: list[tuple[str, object]] = [("text", (SYSTEM, TOKENS["tts"]))]
    for k, (lat, transcript) in enumerate(ref_latents, 1):
        entries.append(("text", (TOKENS[f"speaker:{k}"],)))
        if transcript:
            entries.append(("text", tuple(tokenizer.chat_text_ids(" " + transcript))))
        entries.append(("text", (AUDIO,)))
        entries.append(("ctx", lat))
    if instructions:
        inst_list = [instructions] if isinstance(instructions, str) else list(instructions)
        for inst in inst_list:
            ids = tokenizer.chat_text_ids(" " + inst)
            if ids:
                entries.append(("text", tuple(ids)))
    entries.append(("text", (USER,)))
    tids = tokenizer.chat_text_ids(text)
    if tids:
        entries.append(("text", tuple(tids)))
    entries.append(("text", (ASSISTANT, AUDIO)))

    total = sum(len(v) if kind == "text" else -(-len(v) // x_tts) for kind, v in entries)
    tokens = torch.full((total, N_CODEBOOKS + 1), AUDIO_PAD_ID, dtype=torch.long)
    tokens[:, N_CODEBOOKS] = TEXT_PAD_ID
    ctx: list[CtxSpan] = []
    r = 0
    for kind, v in entries:
        if kind == "text":
            ids = v
            k = len(ids)
            tokens[r : r + k, N_CODEBOOKS] = torch.tensor(ids, dtype=torch.long)
            r += k
        else:
            lat = v
            k = -(-len(lat) // x_tts)
            ctx.append(CtxSpan(row=r, rows=k, x=x_tts, frames=lat))
            r += k
    return TTSPromptRows(tokens=tokens, ctx=ctx)
