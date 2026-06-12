"""Pure-Python subset of Hugging Face `tokenizers` driven by tokenizer.json.

Supported pipeline pieces (enough for static-embedding models):
  - models:         Unigram (Viterbi, byte_fallback, unk penalty), WordPiece
  - normalizers:    Sequence, Replace, Lowercase, NFC/NFD/NFKC/NFKD, Strip,
                    StripAccents, Prepend, BertNormalizer
  - pre_tokenizers: None, Whitespace, WhitespaceSplit, BertPreTokenizer,
                    Metaspace, Sequence
  - added tokens:   plain-string extraction (special and non-special)

Anything outside this subset raises UnsupportedTokenizerError so callers can
fall back to the real `tokenizers` package if it is installed.
"""
from __future__ import annotations

import json
import re
import unicodedata

NEG_INF = -1e30
_UNK_PENALTY = 10.0  # matches tokenizers/sentencepiece kUnkPenalty


class UnsupportedTokenizerError(Exception):
    pass


# ---------------------------------------------------------------------------
# Normalizers
# ---------------------------------------------------------------------------

def _build_normalizer(cfg):
    if cfg is None:
        return lambda s: s
    t = cfg["type"]
    if t == "Sequence":
        fns = [_build_normalizer(c) for c in cfg["normalizers"]]

        def seq(s):
            for fn in fns:
                s = fn(s)
            return s

        return seq
    if t == "Replace":
        pat = cfg["pattern"]
        content = cfg["content"]
        if "String" in pat:
            lit = pat["String"]
            return lambda s: s.replace(lit, content)
        rx = pat["Regex"]
        # Common idioms get fast literal paths; otherwise use re (note: Rust
        # regex and Python re mostly agree for the simple patterns used here).
        if rx == " ":
            return lambda s: s.replace(" ", content)
        if rx in (r"(?<!\n)^", "^"):
            # '^' without MULTILINE = position 0 only.
            return lambda s: content + s
        try:
            crx = re.compile(rx)
        except re.error as e:
            raise UnsupportedTokenizerError(f"Replace regex {rx!r}: {e}")
        return lambda s: crx.sub(content, s)
    if t == "Lowercase":
        return lambda s: s.lower()
    if t in ("NFC", "NFD", "NFKC", "NFKD"):
        return lambda s: unicodedata.normalize(t, s)
    if t == "Strip":
        left, right = cfg.get("strip_left", True), cfg.get("strip_right", True)
        if left and right:
            return lambda s: s.strip()
        if left:
            return lambda s: s.lstrip()
        if right:
            return lambda s: s.rstrip()
        return lambda s: s
    if t == "StripAccents":
        return _strip_accents
    if t == "Prepend":
        prefix = cfg["prepend"]
        return lambda s: (prefix + s) if s else s
    if t == "BertNormalizer":
        return _make_bert_normalizer(cfg)
    raise UnsupportedTokenizerError(f"normalizer type {t!r}")


def _make_bert_normalizer(cfg):
    """Per-character memoized BertNormalizer.

    Every transform (clean_text, CJK padding, strip_accents, lowercase) acts
    on one character at a time, so the whole pipeline reduces to a lazily
    built char -> replacement-string table. This is what makes the pure-
    Python path fast on CJK text, where every character goes through
    unicodedata otherwise.
    """
    lower = cfg.get("lowercase", True)
    clean = cfg.get("clean_text", True)
    cjk = cfg.get("handle_chinese_chars", True)
    strip_acc = cfg.get("strip_accents", None)
    # Rust order: clean -> cjk -> strip_accents (defaults to lowercase) -> lower
    do_strip = lower if strip_acc is None else strip_acc

    cache: dict[str, str] = {}

    def map_char(c: str) -> str:
        cp = ord(c)
        if clean:
            if cp == 0 or cp == 0xFFFD:
                return ""
            if c in "\t\n\r":
                return " "
            if unicodedata.category(c) in ("Cc", "Cf"):
                return ""
            if c.isspace():
                return " "
        if cjk and _is_cjk(cp):
            return f" {c} "
        out = c
        if do_strip:
            out = "".join(ch for ch in unicodedata.normalize("NFD", out)
                          if unicodedata.category(ch) != "Mn")
        if lower:
            out = out.lower()
        return out

    def bert(s):
        get = cache.get
        parts = []
        append = parts.append
        for c in s:
            r = get(c)
            if r is None:
                r = cache[c] = map_char(c)
            append(r)
        return "".join(parts)

    bert.is_char_local = True  # safe to apply per whitespace-separated token
    return bert


def _strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s)
                   if unicodedata.category(c) != "Mn")


def _is_cjk(cp):
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF
            or 0x20000 <= cp <= 0x2A6DF or 0x2A700 <= cp <= 0x2B73F
            or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF
            or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F)


# ---------------------------------------------------------------------------
# Pre-tokenizers (return list of strings)
# ---------------------------------------------------------------------------

_WHITESPACE_RX = re.compile(r"\w+|[^\w\s]+")


def _build_pre_tokenizer(cfg):
    if cfg is None:
        return None
    t = cfg["type"]
    if t == "Sequence":
        fns = [_build_pre_tokenizer(c) for c in cfg["pretokenizers"]]
        fns = [f for f in fns if f is not None]

        def seq(s):
            parts = [s]
            for fn in fns:
                parts = [p for part in parts for p in fn(part)]
            return parts

        return seq
    if t == "WhitespaceSplit":
        return lambda s: s.split()
    if t == "Whitespace":
        return lambda s: _WHITESPACE_RX.findall(s)
    if t == "BertPreTokenizer":
        return _bert_pre_tokenize
    if t == "Metaspace":
        rep = cfg.get("replacement", "▁")
        scheme = cfg.get("prepend_scheme", "always")
        if cfg.get("split", True):
            def meta(s):
                if scheme != "never" and not s.startswith(" ") and not s.startswith(rep):
                    s = " " + s
                s = s.replace(" ", rep)
                parts = re.split(f"(?={re.escape(rep)})", s)
                return [p for p in parts if p]
            return meta
        def meta_nosplit(s):
            if scheme != "never" and not s.startswith(" ") and not s.startswith(rep):
                s = " " + s
            return [s.replace(" ", rep)]
        return meta_nosplit
    raise UnsupportedTokenizerError(f"pre_tokenizer type {t!r}")


_ASCII_PUNCT = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
_punct_cache: dict[str, bool] = {}


def _is_bert_punct(c: str) -> bool:
    # Rust BertPreTokenizer: ASCII punctuation OR Unicode category P*
    p = _punct_cache.get(c)
    if p is None:
        p = _punct_cache[c] = (c in _ASCII_PUNCT
                               or unicodedata.category(c).startswith("P"))
    return p


def _bert_pre_tokenize(s):
    out = []
    for tok in s.split():
        cur = []
        for c in tok:
            if _is_bert_punct(c):
                if cur:
                    out.append("".join(cur))
                    cur = []
                out.append(c)
            else:
                cur.append(c)
        if cur:
            out.append("".join(cur))
    return out


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class _UnigramModel:
    def __init__(self, cfg):
        vocab = cfg["vocab"]  # list of [piece, log_prob]
        self.unk_id = cfg.get("unk_id")
        self.byte_fallback = cfg.get("byte_fallback", False)
        self.fuse_unk = cfg.get("fuse_unk", False)

        self.token_to_id = {piece: i for i, (piece, _) in enumerate(vocab)}
        self.scores = [score for _, score in vocab]
        min_score = min(self.scores)
        self.unk_score = min_score - _UNK_PENALTY

        # piece -> (id, score) so the Viterbi inner loop does one dict lookup.
        self.entries = {piece: (i, score) for i, (piece, score) in enumerate(vocab)}

        # Candidate piece lengths per first character, ascending (mirrors trie
        # common-prefix-search order). Bounds the Viterbi inner loop.
        lengths: dict[str, set] = {}
        for piece, _ in vocab:
            lengths.setdefault(piece[0], set()).add(len(piece))
        self.lengths_by_first = {c: tuple(sorted(ls)) for c, ls in lengths.items()}

        # If the only pieces containing a non-leading meta-space are pure
        # meta-space runs, the optimal segmentation never crosses a boundary
        # between a word and the following space run. We can then split the
        # input into independent "▁+word" chunks and memoize per chunk.
        meta = "▁"
        self.chunkable = all(
            set(piece) == {meta}
            for piece, _ in vocab
            if meta in piece[1:]
        )
        self._chunk_rx = re.compile(f"{meta}+[^{meta}]*|[^{meta}]+")
        self._cache: dict[str, list[int]] = {}

        if self.byte_fallback:
            self.byte_ids = [self.token_to_id.get(f"<0x{b:02X}>") for b in range(256)]
            if any(i is None for i in self.byte_ids):
                self.byte_ids = None
        else:
            self.byte_ids = None

    def encode(self, s: str) -> list[int]:
        if not s:
            return []
        if not self.chunkable:
            return self._viterbi(s)
        ids: list[int] = []
        cache = self._cache
        for chunk in self._chunk_rx.findall(s):
            got = cache.get(chunk)
            if got is None:
                got = self._viterbi(chunk)
                if len(cache) < 1_000_000:
                    cache[chunk] = got
            ids += got
        return ids

    def _viterbi(self, s: str) -> list[int]:
        n = len(s)
        entries = self.entries
        lbf = self.lengths_by_first
        unk_score = self.unk_score

        best = [NEG_INF] * (n + 1)
        best[0] = 0.0
        back_start = [0] * (n + 1)
        back_id: list = [None] * (n + 1)  # token id, or None for unk

        for i in range(n):
            bi = best[i]
            if bi <= NEG_INF:
                continue
            has_single = False
            for ln in lbf.get(s[i], ()):
                j = i + ln
                if j > n:
                    break
                e = entries.get(s[i:j])
                if e is None:
                    continue
                if ln == 1:
                    has_single = True
                sc = bi + e[1]
                if sc > best[j]:
                    best[j] = sc
                    back_start[j] = i
                    back_id[j] = e[0]
            if not has_single:
                sc = bi + unk_score
                j = i + 1
                if sc > best[j]:
                    best[j] = sc
                    back_start[j] = i
                    back_id[j] = None

        # Backtrack
        pieces = []  # (start, end, token_id_or_None)
        j = n
        while j > 0:
            i = back_start[j]
            pieces.append((i, j, back_id[j]))
            j = i
        pieces.reverse()

        ids: list[int] = []
        prev_unk = False
        for i, j, tid in pieces:
            if tid is not None:
                ids.append(tid)
                prev_unk = False
            elif self.byte_ids is not None:
                ids.extend(self.byte_ids[b] for b in s[i:j].encode("utf-8"))
                prev_unk = False
            elif self.unk_id is not None:
                if not (self.fuse_unk and prev_unk):
                    ids.append(self.unk_id)
                prev_unk = True
        return ids


class _WordPieceModel:
    def __init__(self, cfg):
        self.vocab = cfg["vocab"]  # dict piece -> id
        self.unk_token = cfg["unk_token"]
        self.prefix = cfg.get("continuing_subword_prefix", "##")
        self.max_chars = cfg.get("max_input_chars_per_word", 100)

    def encode(self, word: str) -> list[int]:
        if len(word) > self.max_chars:
            return [self.vocab[self.unk_token]]
        ids = []
        start = 0
        n = len(word)
        while start < n:
            end = n
            cur = None
            while start < end:
                sub = word[start:end]
                if start > 0:
                    sub = self.prefix + sub
                tid = self.vocab.get(sub)
                if tid is not None:
                    cur = tid
                    break
                end -= 1
            if cur is None:
                return [self.vocab[self.unk_token]]
            ids.append(cur)
            start = end
        return ids


# ---------------------------------------------------------------------------
# Tokenizer facade
# ---------------------------------------------------------------------------

class LiteTokenizer:
    """encode(text) -> list[int], with add_special_tokens=False semantics."""

    def __init__(self, config: dict):
        self.normalize = _build_normalizer(config.get("normalizer"))
        self.pre_tokenize = _build_pre_tokenizer(config.get("pre_tokenizer"))

        mcfg = config["model"]
        mtype = mcfg["type"]
        if mtype == "Unigram":
            self.model = _UnigramModel(mcfg)
        elif mtype == "WordPiece":
            self.model = _WordPieceModel(mcfg)
        else:
            raise UnsupportedTokenizerError(f"model type {mtype!r}")

        # Fast path: when the normalizer is per-char (so it commutes with
        # whitespace splitting) and the pre-tokenizer splits on whitespace,
        # whole raw words can be memoized straight from the input text.
        self._word_fast = (getattr(self.normalize, "is_char_local", False)
                           and self.pre_tokenize is _bert_pre_tokenize)
        self._word_cache: dict[str, list[int]] = {}

        # Added-token extraction (plain strings, longest first).
        added = config.get("added_tokens") or []
        self.added_ids = {}
        toks = []
        for a in added:
            if a.get("lstrip") or a.get("rstrip") or a.get("single_word"):
                # Rare for static models; bail to the real tokenizers package.
                raise UnsupportedTokenizerError("added token with strip/single_word")
            self.added_ids[a["content"]] = a["id"]
            toks.append(re.escape(a["content"]))
        if toks:
            toks.sort(key=len, reverse=True)
            self.added_rx = re.compile("(" + "|".join(toks) + ")")
            # Cheap pre-check: only run the regex when any first char matches.
            self.added_firsts = {a["content"][0] for a in added}
        else:
            self.added_rx = None

    @classmethod
    def from_file(cls, path: str) -> "LiteTokenizer":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def _encode_segment(self, text: str) -> list[int]:
        if self._word_fast:
            ids: list[int] = []
            cache = self._word_cache
            ok = True
            for raw in text.split():
                got = cache.get(raw)
                if got is None:
                    if not raw.isprintable():
                        # Cc/Cf chars merge words after cleaning; the raw
                        # split would diverge, so use the generic path.
                        ok = False
                        break
                    got = self._encode_words(raw)
                    if len(raw) <= 64 and len(cache) < 1_000_000:
                        cache[raw] = got
                ids += got
            if ok:
                return ids
        return self._encode_words(text)

    def _encode_words(self, text: str) -> list[int]:
        text = self.normalize(text)
        if self.pre_tokenize is None:
            return self.model.encode(text)
        ids: list[int] = []
        for word in self.pre_tokenize(text):
            ids.extend(self.model.encode(word))
        return ids

    def encode(self, text: str) -> list[int]:
        if not text:
            return []  # tokenizers returns no ids for empty input
        if self.added_rx is not None and any(c in self.added_firsts for c in text):
            ids: list[int] = []
            for part in self.added_rx.split(text):
                if not part:
                    continue
                aid = self.added_ids.get(part)
                if aid is not None:
                    ids.append(aid)
                else:
                    ids.extend(self._encode_segment(part))
            return ids
        return self._encode_segment(text)

    def encode_batch(self, texts) -> list[list[int]]:
        enc = self.encode
        return [enc(t) for t in texts]
