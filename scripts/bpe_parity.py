#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BPE parity harness: tiktoken reference vs the native taurus_bpe_cli.

Reference = tiktoken.Encoding built exactly like Qwen4Tokenizer.__init__
(ranks from <model_dir>/tiktoken.model, Qwen4 pat_str, 276 specials starting at
248044; names from tokenizer_config.json added_tokens_decoder, else
<|reserved_token_N|>).

Usage:
  python scripts/bpe_parity.py [--cli PATH] [--model-dir D] [--target 24000]
      [--seed 1] [--work-dir DIR] [--intern-dir DIR] [--hf] [--bench]
      [--exhaustive-cp] [--cp-range LO HI] [--limit N] [--show 10]

CLI protocol (called via subprocess, see run_cli):
  taurus_bpe_cli <model_dir> encode <in.bin> <out.bin> [--special]
  taurus_bpe_cli <model_dir> decode <in.bin> <out.bin> [--skip-special]
  taurus_bpe_cli <model_dir> bench  <in.bin> <iters> [--special]
  in.bin for encode: repeated (u32le nbytes, utf-8 bytes)
  out.bin for encode: repeated (u32le nids, nids x u32le)
  in.bin for decode: repeated (u32le nids, nids x u32le)
  out.bin for decode: repeated (u32le nbytes, bytes)

--nfc is not part of this harness's argument list, so it is not passed through.

Exit code: 0 only if the CLI ran and every compared item matched. 2 on setup,
CLI-missing or CLI-failure errors. HF comparison (--hf) is informational only.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
from array import array
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = REPO_ROOT / "state" / "compressed" / "Qwen4-35B-A3B-E8-IQHQ"
DEFAULT_CLI_CANDIDATES = (
    REPO_ROOT / "native" / "taurus_bpe_cli.exe",
    REPO_ROOT / "native" / "taurus_bpe_cli",
)

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
SPECIAL_BASE = 248044
NUM_SPECIAL = 276
EXPECTED_VOCAB = 248320
MAX_CP = 0x10FFFF
SURR_LO, SURR_HI = 0xD800, 0xDFFF
THREAD_ENV = {"RAYON_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "1",
              "CUDA_VISIBLE_DEVICES": "-1"}  # CPU only: the RTX 5090 is reserved for the benchmark server
os.environ.update(THREAD_ENV)
INTERN_SEP = "====="
CATEGORIES = ("source", "multilingual", "whitespace", "digits", "contractions", "code", "chat", "fuzz", "intern")
CATEGORY_WEIGHTS = {
    "source": 4000, "multilingual": 4000, "whitespace": 3000, "digits": 1500,
    "contractions": 1500, "code": 3000, "chat": 3000, "fuzz": 5000,
}
NOSPECIAL_CATS = ("chat", "fuzz", "whitespace")
FUZZ_SHARES = (("uniform", 0.08), ("biased", 0.16), ("bytes", 0.10), ("repeat", 0.06), ("tiny", 0.60))
SOURCE_EXTS = {
    ".py", ".c", ".h", ".cc", ".cpp", ".hpp", ".cu", ".cuh", ".md", ".js", ".ts", ".tsx", ".jsx",
    ".json", ".yaml", ".yml", ".toml", ".sh", ".ps1", ".rs", ".go", ".txt", ".html", ".css",
    ".java", ".cs", ".sql", ".tex", ".mk", ".patch", ".diff", ".ini", ".cfg", ".xml",
}
SOURCE_MAX_FILE = 400 * 1024
_U32 = "I" if array("I").itemsize == 4 else "L"


class CliError(RuntimeError):
    pass


def default_work_dir() -> Path:
    tmp = Path(tempfile.gettempdir())
    base = tmp / "opencode"
    if base.is_dir():
        return base / "bpe_parity"
    return tmp / "bpe_parity"


def check_valid_str(text: str) -> None:
    if not isinstance(text, str):
        raise TypeError(f"not a str: {type(text).__name__}")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:  # lone surrogate
        raise ValueError(f"string not utf-8 encodable: {exc}") from exc


# ---------------------------------------------------------------------------
# Record I/O (CLI protocol)
# ---------------------------------------------------------------------------

def write_records_text(path, texts) -> None:
    """in.bin for encode: repeated (u32le nbytes, utf-8 bytes)."""
    with open(path, "wb") as f:
        for t in texts:
            b = t.encode("utf-8")
            if len(b) >= 1 << 32:
                raise ValueError("record too large")
            f.write(struct.pack("<I", len(b)))
            f.write(b)


def read_records_text(path):
    return [b.decode("utf-8") for b in read_records_bytes(path)]


def read_records_bytes(path):
    """Generic (u32le nbytes, bytes) records, e.g. decode out.bin."""
    data = Path(path).read_bytes()
    out = []
    off, n = 0, len(data)
    while off < n:
        if off + 4 > n:
            raise ValueError(f"{path}: truncated record header at {off}")
        (k,) = struct.unpack_from("<I", data, off)
        off += 4
        if off + k > n:
            raise ValueError(f"{path}: truncated record body at {off} (need {k})")
        out.append(data[off:off + k])
        off += k
    return out


def write_records_ids(path, id_seqs) -> None:
    """(u32le nids, nids x u32le) records; used for decode in.bin."""
    with open(path, "wb") as f:
        for ids in id_seqs:
            a = array(_U32, ids)
            if sys.byteorder == "big":
                a.byteswap()
            f.write(struct.pack("<I", len(a)))
            f.write(a.tobytes())


def read_records_ids(path):
    """(u32le nids, nids x u32le) records -> list of array('I'/'L')."""
    data = Path(path).read_bytes()
    out = []
    off, n = 0, len(data)
    while off < n:
        if off + 4 > n:
            raise ValueError(f"{path}: truncated record header at {off}")
        (k,) = struct.unpack_from("<I", data, off)
        off += 4
        end = off + 4 * k
        if end > n:
            raise ValueError(f"{path}: truncated id record at {off} (need {k} ids)")
        a = array(_U32)
        a.frombytes(data[off:end])
        if sys.byteorder == "big":
            a.byteswap()
        out.append(a)
        off = end
    return out


# ---------------------------------------------------------------------------
# Corpus generation
# ---------------------------------------------------------------------------

MULTI_SEEDS = [
    # CJK
    "我们今天去公园散步，天气很好。", "人工智能正在改变世界。", "你好，世界！", "中文分词是自然语言处理的基础。",
    "繁體字：學習、體驗、臺灣。", "こんにちは、世界。", "東京は日本の首都です。", "カタカナとひらがなを混ぜて書きます。",
    "ｶﾀｶﾅ半角と全角ＡＢＣ", "안녕하세요. 한국어 문장입니다.", "한글 자모 ㄱㄴㄷ 와 완성형 가나다.",
    # Arabic / Hebrew
    "مرحبا بكم في العالم", "العربية لغة جميلة، وتُكتب من اليمين إلى اليسار.", "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ",
    "שלום עולם, זו עברית.", "הַשָּׁמַיִם מְסַפְּרִים כְּבוֹד אֵל",
    # Indic / Thai
    "नमस्ते दुनिया। यह हिन्दी है।", "क्षत्रिय ज्ञान श्रीमान", "வணக்கம் உலகம், தமிழ் மொழி.", "নমস্কার বিশ্ব, বাংলা ভাষা।",
    "สวัสดีชาวโลก ภาษาไทยไม่มีการเว้นวรรค", "ఈ రోజు మంచి రోజు",
    # Cyrillic / Greek
    "Привет, мир! Ёж съел яблоко.", "Καλημέρα κόσμε· η ελληνική γλώσσα.", "Ὀδυσσεὺς ἀνὴρ πολύτροπος",
    # Vietnamese (stacked diacritics)
    "Tiếng Việt có nhiều dấu thanh: ấ ầ ẩ ẫ ậ ệ ộ ự Ả Ệ.", "Việt Nam, đường phố Hà Nội nhộn nhịp.",
    "Mẫu chữ: ắ ằ ẳ ẵ ặ ế ề ể ễ ệ ố ồ ổ ỗ ộ ớ ờ ở ỡ ợ ứ ừ ử ữ ự",
    # Caucasus / Armenian / Ethiopic
    "გამარჯობა მსოფლიო", "Բարեւ աշխարհ", "ሰላም ዓለም", "ᏣᎳᎩ ᎦᏬᏂᎯᏍᏗ",
    # Combining marks, both forms are produced by normalisation
    "cafe\u0301 Ame\u0301lie n\u0303andu\u0301 o\u0308\u0302 \u0939\u093f\u0928\u094d\u0926\u0940",
    "\u1100\u1161\u11a8 \u1112\u1161\u11ab \u3131\u314f",  # Jamo, NFC/NFD differ
    "e\u0301\u0301\u0301\u0301 a\u0323\u0302\u0301\u0300 \u0915\u093e\u0902 \u0915\u093f\u0902",
    # Math alphanumerics, fullwidth
    "𝐀𝐁𝐂 𝔸𝕓𝕔 𝒜ℬ 𝟎𝟏𝟐 𝑥𝑦𝑧", "ＡＢＣ　１２３ ｈｅｌｌｏ！？ （全角）",
    "Ⓐⓑⓒ ㈠㈡ ㍉㌔ ﬁ ﬂ ﷺ",
    # Misc symbols
    "→ ← ↔ ∑ ∫ ≠ ≤ ≥ ∞ ∈ ∀ ∃ ¬ ∧ ∨ ⊕ ⊗ ⌘ ⌥ ⇧", "Zero\u200bwidth\u200cjoin\u2060er\ufeff",
    "Ünïcödé çhäracters: naïve façade Straße Ørsted Łódź Ångström",
]
ZALGO_BASES = ["h", "e", "a", "o", "n", "ä", "ş", "ệ", "Q", "g"]
EMOJI_PEOPLE = ["👨", "👩", "🧑", "👧", "👦", "👶", "👴", "👵", "🧔", "👮"]
EMOJI_JOBS = ["💻", "🚀", "🔬", "🎤", "🚒", "🎨", "⚕️", "🌾", "✈️", "🔧"]
EMOJI_HANDS = ["👍", "👋", "✌", "🙏", "💪", "👏", "🤝", "✋"]
SKIN_TONES = ["\U0001F3FB", "\U0001F3FC", "\U0001F3FD", "\U0001F3FE", "\U0001F3FF"]
MATH_FULLWIDTH = [
    "𝐇𝐞𝐥𝐥𝐨 𝐖𝐨𝐫𝐥𝐝", "𝕳𝖊𝖑𝖑𝖔", "𝓗𝓮𝓵𝓵𝓸", "𝒽𝑒𝓁𝓁𝑜", "ｆｕｌｌｗｉｄｔｈ：ＡＢＣｘｙｚ",
    "∑_{i=1}^{n} x_i = ∫₀^∞ e^{-t} dt", "α β γ δ ε ζ η θ ι κ λ μ ν ξ ο π ρ σ τ υ φ χ ψ ω",
    "ＦＵＬＬ ＳＰＡＣＥ： ａ　ｂ　ｃ", "🅰🅱🅾 🆎 🆑 🆒 🆓", "ℕ ℤ ℚ ℝ ℂ ℙ ⅆ ⅇ ⅈ",
]
VIET_SEEDS = ["Việt Nam", "người Hà Nội", "tiếng Việt ngữ pháp", "Đông Nam Á", "ộ ồ ố ổ ỗ ộ"]
SEPS = [" ", "", "\n", "\u3000", "\t", ", ", " · ", "\r\n", "\u200b", "  ", "\u00a0", "\n\n"]

UNI_DIGIT_STRINGS = [
    "٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹", "०१२३४५६७८९", "０１２３４５６７８９", "²³⁴⁵⁰¹", "₀₁₂₃₄",
    "①②③④⑤⑩⑪⑫⑳", "⒈⒉⒊", "ⅠⅡⅢⅣⅩⅫⅬⅭⅮⅯ", "ⅰⅱⅲⅳⅹⅻⅼⅽⅾⅿ", "½¼¾⅓⅔⅛⅜⅝⅞", "𝟎𝟏𝟐𝟗𝟘𝟙",
    "১২৩৪৫", "௧௨௩௪", "๑๒๓๔๕", "٤٢٣", "೦೧೨", "᠐᠑᠒", "߀߁߂", "꘠꘡꘢", "𐒠𐒡𐒢",
]
UNI_DIGIT_CHARS = [c for s in UNI_DIGIT_STRINGS for c in s]
NUM_FORMATS = [
    "1,234,567.89", "1 000 000", "1_000_000", "1\u202f000", "1\u00a0000,50", "1.000,50", "3.14159265358979",
    "0x1F", "0xDEADBEEF", "0b1010_1100", "1e+308", "-0.5e-10", "2026-12-10T10:00:00Z", "192.168.68.63",
    "v0.3.1-rc2+build.7", "1/3 2/3 3/4", "10^100", "2^64-1", "∞", "+1", "-0", "007", "0.000000001",
    "1,000,000,000,000,000,000", "12'345", "12’345", "3·14", "100%", "1e1000", "9999999999999999999999",
]
LETTERS_MIX = ["a", "B", "x", "Z", "é", "ß", "α", "Ж", "中", "日", "ก", "ا", "ה", "ñ", "ø", "ǅ", "ⅻ", "𝔸"]

ENGLISH_WORDS = (
    "the of and to in is you that it he was for on are as with his they at be this have from or one had by "
    "word but not what all were we when your can said there use an each which she do how their if will up "
    "other about out many then them these so some her would make like him into time has look two more write "
    "go see number no way could people my than first water been call who oil its now find long down day did "
    "get come made may part model token server benchmark quantum vector latency"
).split()
PUNCT_AFTER = ["", "", "", ".", ",", "!", "?", ";", "...", ")", "\"", "'", "’", ":"]

CONTRACTION_FORMS = ["s", "t", "re", "ve", "m", "ll", "d"]
CONTRACTION_STEMS = ["it", "he", "she", "we", "they", "you", "I", "do", "ca", "wo", "is", "are", "was", "have",
                     "would", "should", "could", "John", "Mary", "Y", "rock", "ma", "let", "that", "there", "who",
                     "what", "where", "here", "o", "y", "ai", "don", "isn", "shan", "must", "might", "Ol"]
CONTRACTION_EXTRA = ["can't", "won't", "ain't", "'tis", "'twas", "o'clock", "rock'n'roll", "y'all", "y'all'd've",
                     "ma'am", "'80s", "1990's", "'90s", "ISN'T", "Can’t", "WON’T", "it’s", "'Tis", "''s", "s'",
                     "dogs'", "James'", "\"'s\"", "(it's)", "[we're]", "{they'd}", "'Ll", "'VE", "'M", "'D'"]

CODE_SNIPPETS = [
    r'''def fib(n: int) -> int:
    """Return the n-th Fibonacci number."""
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


class Stack(object):
    def __init__(self):
        self._items = []

    def pop(self):
        return self._items.pop() if self._items else None
''',
    r'''#include <stdio.h>
#include <stdlib.h>

typedef struct node { int value; struct node *next; } node_t;

int main(int argc, char **argv) {
    node_t *head = NULL;
    for (int i = 0; i < argc; ++i) {
        node_t *n = malloc(sizeof *n);
        n->value = i; n->next = head; head = n;
    }
    printf("%d\n", head ? head->value : -1);
    return 0;
}
''',
    r'''#include <vector>
#include <string>
template <typename T>
class Ring final : public std::vector<T> {
public:
    explicit Ring(size_t n) : std::vector<T>(n) {}
    T& at_wrap(size_t i) { return this->operator[](i % this->size()); }
};
auto f = [](const std::string& s) -> int { return static_cast<int>(s.size()) << 2; };
''',
    r'''use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
enum Token<'a> { Ident(&'a str), Num(f64), Op(char) }

fn count<'a>(words: &[&'a str]) -> HashMap<&'a str, usize> {
    let mut m = HashMap::new();
    for w in words { *m.entry(*w).or_insert(0) += 1; }
    m
}
''',
    r'''package main

import (
	"fmt"
	"strings"
)

type Server struct{ Addr string; Handlers map[string]func() error }

func main() {
	s := &Server{Addr: ":8080"}
	fmt.Println(strings.ToUpper(s.Addr), len(s.Handlers), '\u00e9')
}
''',
    r'''export async function fetchJson<T = unknown>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, { ...init, headers: { 'Content-Type': 'application/json' } });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  return (await res.json()) as T;
}
const xs = [1, 2, 3].map((x) => x ** 2) ?? [];
console.log(`sum=${xs.reduce((a, b) => a + b, 0)}`, typeof xs, xs?.length);
''',
    r'''public final class Main {
    public static void main(String[] args) throws Exception {
        var list = new java.util.ArrayList<String>();
        for (String a : args) list.add(a.trim());
        System.out.printf("%d%n", list.size());
    }
}
''',
    r'''using System;
using System.Linq;

public record Point(int X, int Y) { public double Norm => Math.Sqrt(X * X + Y * Y); }
var pts = Enumerable.Range(0, 10).Select(i => new Point(i, -i)).Where(p => p.X % 2 == 0);
Console.WriteLine($"{pts.Count()} points; first={pts.FirstOrDefault()?.Norm:F3}");
''',
    r'''SELECT u.id, u.name, COUNT(o.id) AS n_orders, SUM(o.total_cents) / 100.0 AS revenue
FROM users u
LEFT JOIN orders o ON o.user_id = u.id AND o.created_at >= '2026-01-01'
WHERE u.email NOT LIKE '%@example.com' AND u.deleted_at IS NULL
GROUP BY u.id, u.name HAVING COUNT(o.id) > 0 ORDER BY revenue DESC LIMIT 25;
''',
    r'''#!/usr/bin/env bash
set -euo pipefail
for f in "${@:-.}"; do
  [[ -d "$f" ]] && find "$f" -type f -name '*.py' -print0 | xargs -0 wc -l | tail -n1
done
echo "done: $(date +%F) \$HOME=${HOME} ${arr[@]:0:2}" >&2
''',
    r'''param([string]$Path = "C:\tmp", [switch]$Force)
$items = Get-ChildItem -LiteralPath $Path -Recurse -File | Where-Object { $_.Length -gt 1MB }
foreach ($i in $items) { "{0,-40} {1:N0}" -f $i.FullName, $i.Length }
if ($Force) { Write-Host "@{a=1; b='x'}" -ForegroundColor Green }
''',
    r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Demo &amp; test</title>
<style>body{margin:0;font:14px/1.4 "Segoe UI",sans-serif}.a>.b+.c~p::after{content:"\2192"}</style>
</head><body><!-- comment --><p class=x data-v='1'>Hello&nbsp;<b>world</b> &copy; 2026</p></body></html>
''',
    r'''{
  "model": "qwen4",
  "messages": [{"role": "user", "content": "Hi \u00e9 \"q\" \\ /"}],
  "temperature": 0.7e-1, "stop": null, "tools": [], "n": 1, "seed": -42
}
''',
    r'''name: ci
on: {push: {branches: [main]}, pull_request: }
jobs:
  test:
    runs-on: [self-hosted, linux]
    steps:
      - uses: actions/checkout@v4
        with: {fetch-depth: 0}
      - run: |
          python -m pytest -q --maxfail=1 "tests/test_*.py"
        env: {PYTHONHASHSEED: "0", TOKENIZERS_PARALLELISM: 'false'}
''',
    r'''\documentclass[11pt]{article}
\usepackage{amsmath}
\begin{document}
\section*{Euler} $e^{i\pi} + 1 = 0$, $\sum_{k=1}^{\infty} \frac{1}{k^2} = \frac{\pi^2}{6}$
\begin{align} \nabla \cdot \vec{E} &= \rho/\varepsilon_0 \\ \oint \vec{B}\cdot d\vec{l} &= \mu_0 I \end{align}
\end{document}
''',
    r'''(defun fact (n &optional (acc 1))
  "Tail-recursive factorial."
  (if (<= n 1) acc (fact (1- n) (* n acc))))
(let ((xs '(1 2 #\a "s" 3.5)))
  (format t "~{~a~^, ~}~%" (mapcar #'princ-to-string xs)))
''',
    r'''module Main where
import qualified Data.Map.Strict as M
data Shape = Circle { radius :: Double } | Rect Double Double deriving (Show, Eq)
area :: Shape -> Double
area (Circle r) = pi * r ^ 2
area (Rect w h) = w * h
main = mapM_ (print . area) [Circle 1.0, Rect 2 3] >> print (M.toList $ M.fromList [(1::Int,"a")])
''',
    r'''^(?P<user>[A-Za-z0-9._%+-]+)@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}$
(?<=\d{3})-(?!0000)\d{4}\b|\\[nrt]|[^\x00-\x7F]+|(a|b)*?c{2,5}+
\p{Lu}\p{Ll}+ (?i)colou?r \k<name> ^\s*#.*$
''',
    r'''CC := gcc
CFLAGS ?= -O2 -Wall -std=c11
SRC := $(wildcard src/*.c)
OBJ := $(SRC:src/%.c=build/%.o)
build/%.o: src/%.c | build
	$(CC) $(CFLAGS) -c $< -o $@
all: $(OBJ)
	@echo "linked $(words $(OBJ)) objects"
.PHONY: all clean
''',
    r'''diff --git a/scripts/x.py b/scripts/x.py
index 3f2a1b0..9c8d7e6 100644
--- a/scripts/x.py
+++ b/scripts/x.py
@@ -10,7 +10,8 @@ def main():
-    print("old")
+    print("new \u2192 value")
     return 0
+# added line with tab	and CRLF
''',
]

SPECIAL_TEXTS = [
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
    "<|video_pad|>", "<|vision_pad|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>",
    "<|object_ref_start|>", "<|object_ref_end|>", "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
    "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>",
]
NEAR_MISS = [
    "<|im_start|", "<|im_start", "<|IM_START|>", "<|im_end|", "<think >", "< think>", "</think >", "<|im_start|><|im_start|>",
    "<|im_end|><|im_end|>", "<|endoftext|", "<tool_call >", "</tool_call", "<|vision_start|", "<|image_pad|",
    "<|fim_prefix|", "<|reserved_token_5|>", "<|reserved_token_248320|>", "<|reserved_token_248050|>",
    "<|reserved_token_248319|>", "<|im_start|>assistant\n<think>\n\n</think>\n\n", "<|object_ref_start|",
    "<THINK>", "<|Im_end|>", "<||>", "<|>", "|im_end|>", "<im_end>", "<|im_end|\n>", "<|endoftext|><|endoftext|>",
]
ZERO_LEN_STRINGS = ["", "", "\u200b", "\ufeff"]


def _pick(rng, seq):
    return seq[rng.randrange(len(seq))]


def _case(rng, s):
    k = rng.randrange(3)
    if k == 0:
        return s.lower()
    if k == 1:
        return s.upper()
    return s.title()


def _rand_cp(rng):
    while True:
        cp = rng.randrange(0, MAX_CP + 1)
        if not (SURR_LO <= cp <= SURR_HI):
            return cp


def _zalgo(rng, base):
    return base + "".join(chr(rng.randint(0x300, 0x36F)) for _ in range(rng.randint(1, 8)))


def _emoji(rng):
    k = rng.randrange(9)
    if k == 0:
        return "\u200d".join([_pick(rng, EMOJI_PEOPLE), _pick(rng, EMOJI_PEOPLE), "👧", "👦"])
    if k == 1:
        return _pick(rng, EMOJI_PEOPLE) + "\u200d" + _pick(rng, EMOJI_JOBS)
    if k == 2:
        return _pick(rng, EMOJI_HANDS) + _pick(rng, SKIN_TONES)
    if k == 3:
        cc = _pick(rng, ["US", "FR", "JP", "BR", "DE", "ZZ", "TW", "CN"])
        return "".join(chr(0x1F1E6 + ord(c) - 65) for c in cc)
    if k == 4:
        return _pick(rng, "0123456789#*") + "\ufe0f\u20e3"
    if k == 5:
        return _pick(rng, ["❤", "☺", "✈", "⚠", "♀", "♂"]) + _pick(rng, ["\ufe0f", "\ufe0e", ""])
    if k == 6:
        return "🏳\ufe0f\u200d🌈"
    if k == 7:
        return "🏴\U000E0067\U000E0062\U000E0065\U000E006E\U000E0067\U000E007F"
    return "".join(_pick(rng, ["😀", "🤖", "🧠", "👨‍👩‍👧‍👦", "🇺🇸", "\U0001F1E6"]) for _ in range(rng.randint(1, 5)))


def gen_multilingual(rng):
    n = rng.randint(1, 6)
    pieces = []
    for _ in range(n):
        r = rng.random()
        if r < 0.5:
            p = _pick(rng, MULTI_SEEDS)
        elif r < 0.68:
            p = _emoji(rng)
        elif r < 0.8:
            p = _zalgo(rng, _pick(rng, ZALGO_BASES))
        elif r < 0.9:
            p = _pick(rng, MATH_FULLWIDTH)
        else:
            p = _pick(rng, VIET_SEEDS)
        pieces.append(p)
    out = pieces[0]
    for p in pieces[1:]:
        out += _pick(rng, SEPS) + p
    form = rng.random()
    if form < 0.35:
        out = unicodedata.normalize("NFD", out)
    elif form < 0.7:
        out = unicodedata.normalize("NFC", out)
    elif form < 0.8:
        out = unicodedata.normalize("NFKC", out)
    elif form < 0.9:
        out = unicodedata.normalize("NFKD", out)
    return out


def gen_whitespace(rng):
    ws = [" ", "\t", "\r", "\n", "\r\n", "\u00a0", "\u2028", "\u2029", "\u0085", "\u3000", "\u200b", "\ufeff",
          "\x0b", "\x0c", "\u2003", "\u202f", "\u205f", "\u1680", "\u180e", "\u200d", "\n\n", "\r\n\r\n", "   "]
    toks = ["a", "B", "7", "!", ",", ".", "'", "\u2019", "é", "中", "😀", "_", "-", "(", ")", "s", "Ⅻ", "\u0301", "1"]
    mode = rng.randrange(7)
    if mode == 0:
        return "".join(rng.choice(ws) for _ in range(rng.randint(1, 60)))
    if mode == 1:
        out = []
        for _ in range(rng.randint(1, 30)):
            out.append("".join(rng.choice(ws) for _ in range(rng.randint(1, 8))))
            out.append(_pick(rng, toks))
        return "".join(out)
    if mode == 2:
        lead = "".join(rng.choice(ws) for _ in range(rng.randint(0, 12)))
        trail = "".join(rng.choice(ws) for _ in range(rng.randint(0, 12)))
        mid = "".join(_pick(rng, toks) for _ in range(rng.randint(0, 6)))
        return lead + mid + trail
    if mode == 3:
        lines = [_pick(rng, ["", "\n", "\r\n", "\r", "   ", "\t", "\u3000", "\u00a0", "x", "\u200b"])
                 for _ in range(rng.randint(1, 40))]
        return "".join(ln + rng.choice(["\n", "\r\n", "\r", "\n\n"]) for ln in lines)
    if mode == 4:
        return "".join("a" + c + "b" for c in ws if c not in ("\n", "\r", "\r\n"))
    if mode == 5:
        return "".join(rng.choice(ws + toks) for _ in range(rng.randint(2, 12)))
    return "\n" * rng.randint(1, 200) + "\r\n" * rng.randint(0, 50) + " " * rng.randint(0, 80)


def gen_digits(rng):
    r = rng.randrange(7)
    if r == 0:
        k = rng.randint(1, 300) if rng.random() < 0.9 else rng.randint(300, 3000)
        return "".join(rng.choices("0123456789", k=k))
    if r == 1:
        parts = []
        for _ in range(rng.randint(2, 12)):
            parts.append(_pick(rng, LETTERS_MIX) * rng.randint(0, 3))
            parts.append("".join(rng.choices("0123456789", k=rng.randint(1, 8))))
        return "".join(parts)
    if r == 2:
        return "".join(rng.choices(UNI_DIGIT_CHARS, k=rng.randint(1, 40)))
    if r == 3:
        s = _pick(rng, NUM_FORMATS)
        if rng.random() < 0.5:
            s = _pick(rng, UNI_DIGIT_STRINGS) + s
        return s
    if r == 4:
        out = []
        for _ in range(rng.randint(2, 10)):
            pool = "0123456789" if rng.random() < 0.6 else "".join(UNI_DIGIT_CHARS)
            out.append("".join(rng.choices(pool, k=rng.randint(1, 6))))
            out.append(_pick(rng, ["", " ", ",", ".", "_", "\u202f", "\u00a0", "-", "/", ":", "e", "x", "+"]))
        return "".join(out)
    if r == 5:
        return "%d.%de%d" % (rng.randint(0, 10 ** rng.randint(1, 30)), rng.randint(0, 10 ** 6), rng.randint(-300, 300))
    return "".join(rng.choice(UNI_DIGIT_CHARS + ["²", "⁰", "ⅻ", "½", "a", "x", "%", "Ⅳ"]) for _ in range(rng.randint(1, 25)))


def gen_contraction(rng):
    apos_list = ["'", "\u2019", "'", "'"]
    pieces = []
    for _ in range(rng.randint(1, 12)):
        k = rng.randrange(12)
        apos = _pick(rng, apos_list)
        form = _pick(rng, CONTRACTION_FORMS)
        if k <= 3:
            pieces.append(_case(rng, _pick(rng, CONTRACTION_STEMS)) + apos + _case(rng, form))
        elif k == 4:
            pieces.append(_pick(rng, ["1990", "80", "2026", "7", "100"]) + apos + _case(rng, "s"))
        elif k == 5:
            pieces.append(_pick(rng, [".", "!", ")", "]", '"', "”", "?", "—", "…", ":"]) + apos + _case(rng, form))
        elif k == 6:
            pieces.append(_pick(rng, CONTRACTION_EXTRA))
        elif k == 7:
            pieces.append(_pick(rng, ["dogs", "cats", "Jones", "Charles", "Mrs", "éléphant", "中文"]) + apos)
        elif k == 8:
            pieces.append(apos * rng.randint(1, 4) + _case(rng, form))
        elif k == 9:
            pieces.append(_pick(rng, EMOJI_PEOPLE) + apos + "s")
        elif k == 10:
            pieces.append(_pick(rng, ["é", "ñ", "ü", "ß", "中"]) + apos + _case(rng, "s"))
        else:
            pieces.append(_pick(rng, ENGLISH_WORDS) + _pick(rng, PUNCT_AFTER) + apos + _case(rng, form))
        pieces.append(_pick(rng, [" ", " ", "", "\n", "  ", "\t", "\r\n"]))
    return "".join(pieces)


def _english(rng):
    words = []
    for _ in range(rng.randint(1, 25)):
        w = _pick(rng, ENGLISH_WORDS)
        if rng.random() < 0.1:
            w = _case(rng, w)
        words.append(w + _pick(rng, PUNCT_AFTER))
    return _pick(rng, [" ", " ", "  ", "\n"]).join(words)


def _vary_code(rng, s):
    if rng.random() < 0.3:
        s = s.replace("    ", "\t")
    if rng.random() < 0.3:
        s = s.replace("\n", "\r\n")
    if rng.random() < 0.2:
        ind = "  " * rng.randint(0, 3)
        s = "\n".join(ind + ln for ln in s.split("\n"))
    if rng.random() < 0.1:
        s = s.rstrip()
    return s


def gen_code(rng):
    k = rng.randint(1, 3)
    parts = []
    for _ in range(k):
        s = _vary_code(rng, _pick(rng, CODE_SNIPPETS))
        if rng.random() < 0.2:
            s = s[: rng.randint(0, len(s))]  # truncated mid-token on purpose
        parts.append(s)
    return _pick(rng, ["\n", "\n\n", "\r\n", ""]).join(parts)


def _inject_specials(rng, s):
    for _ in range(rng.randint(1, 3)):
        tok = _pick(rng, SPECIAL_TEXTS if rng.random() < 0.7 else NEAR_MISS)
        if rng.random() < 0.2:
            tok = "<|reserved_token_%d|>" % rng.randint(SPECIAL_BASE, SPECIAL_BASE + NUM_SPECIAL - 1)
        pos = rng.randint(0, len(s))
        glue = _pick(rng, ["", "", "\n", " "])
        s = s[:pos] + glue + tok + glue + s[pos:]
    return s


def _rand_snippet(rng):
    r = rng.random()
    if r < 0.3:
        s = _english(rng)
    elif r < 0.45:
        s = _pick(rng, MULTI_SEEDS)
    elif r < 0.6:
        s = _vary_code(rng, _pick(rng, CODE_SNIPPETS))
    elif r < 0.7:
        s = gen_digits(rng)
    elif r < 0.8:
        s = gen_contraction(rng)
    elif r < 0.88:
        s = gen_whitespace(rng)
    elif r < 0.95:
        s = gen_multilingual(rng)
    else:
        s = "".join(chr(rng.randint(0x20, 0x2FFF)) for _ in range(rng.randint(0, 30)))
    if rng.random() < 0.25:
        s = _inject_specials(rng, s)
    return s


def _im(role, content):
    return "<|im_start|>" + role + "\n" + content + "<|im_end|>\n"


def _tool_call(rng):
    name = _pick(rng, ["get_weather", "search", "run_shell", "read_file", "calc", "python"])
    args = {"query": _rand_snippet(rng)[:200], "n": rng.randint(0, 99), "flag": rng.random() < 0.5}
    body = json.dumps({"name": name, "arguments": args}, ensure_ascii=rng.random() < 0.5)
    return "<tool_call>\n" + body + "\n</tool_call>"


def gen_chat(rng):
    parts = []
    if rng.random() < 0.5:
        parts.append(_im("system", _rand_snippet(rng)))
    for _ in range(rng.randint(1, 4)):
        parts.append(_im("user", _rand_snippet(rng)))
        asst = []
        if rng.random() < 0.5:
            asst.append("<think>\n" + _rand_snippet(rng) + "\n</think>\n\n")
        asst.append(_rand_snippet(rng))
        if rng.random() < 0.3:
            asst.append("\n" + _tool_call(rng))
        parts.append(_im("assistant", "".join(asst)))
        if rng.random() < 0.3:
            if rng.random() < 0.5:
                parts.append(_im("user", "<tool_response>\n" + _rand_snippet(rng) + "\n</tool_response>"))
            else:
                parts.append(_im("tool", _rand_snippet(rng)))
    tail = _pick(rng, ["", "", "<|im_start|>assistant\n", "<|im_start|>assistant\n<think>\n", "<|endoftext|>"])
    text = "".join(parts) + tail
    r = rng.random()
    if r < 0.1:
        text = "<|vision_start|>" + "<|image_pad|>" * rng.randint(1, 20) + "<|vision_end|>" + text
    elif r < 0.15:
        code = _vary_code(rng, _pick(rng, CODE_SNIPPETS))
        text = "<|fim_prefix|>" + code + "<|fim_suffix|>" + code[::-1] + "<|fim_middle|>" + text
    elif r < 0.2:
        text = _pick(rng, SPECIAL_TEXTS) * rng.randint(1, 3) + text
    elif r < 0.25:
        text = text + _pick(rng, NEAR_MISS) + _pick(rng, ["", "\n", "x", "1", " ", "<|im_end|>"])
    elif r < 0.3:
        text = _pick(rng, ["<|im_start|><|im_start|>", "<|im_end|>\n\n", "<|endoftext|>text", "word<|im_end|>",
                           "42<|endoftext|>42", "\n<|im_end|>\n", "<think>\n</think>\n\n", "<|im_start|>user\n"]) + text
    return text


def gen_fuzz(rng, sub):
    if sub == "uniform":
        return "".join(chr(_rand_cp(rng)) for _ in range(rng.randint(1, 40)))
    if sub == "biased":
        ranges = [(0x20, 0x7E, 6), (0x80, 0x24F, 3), (0x250, 0x2FF, 1), (0x300, 0x36F, 3), (0x370, 0x3FF, 2),
                  (0x400, 0x4FF, 2), (0x600, 0x6FF, 2), (0x900, 0x97F, 2), (0xE00, 0xE7F, 1), (0x1E00, 0x1EFF, 1),
                  (0x2000, 0x206F, 2), (0x20A0, 0x20CF, 1), (0x2100, 0x214F, 1), (0x2190, 0x21FF, 1),
                  (0x2460, 0x24FF, 1), (0x2500, 0x27BF, 1), (0x3000, 0x303F, 2), (0x3040, 0x30FF, 2),
                  (0x4E00, 0x9FFF, 3), (0xAC00, 0xD7A3, 2), (0xFE00, 0xFE0F, 1), (0xFF00, 0xFFEF, 2),
                  (0x1D400, 0x1D7FF, 1), (0x1F000, 0x1FAFF, 3), (0xE0000, 0xE007F, 1), (0x0, 0x1F, 2),
                  (0x2028, 0x2029, 1), (0xA0, 0xA0, 1), (0x200B, 0x200F, 1), (0xFEFF, 0xFEFF, 1)]
        weights = [w for _, _, w in ranges]
        out = []
        for _ in range(rng.randint(1, 40)):
            lo, hi, _w = rng.choices(ranges, weights=weights)[0]
            out.append(chr(rng.randint(lo, hi)))
        return "".join(out)
    if sub == "bytes":
        data = rng.randbytes(rng.randint(1, 2000))
        return data.decode("utf-8", "ignore" if rng.random() < 0.5 else "replace")
    if sub == "repeat":
        ch = _pick(rng, ["a", " ", "\n", "1", "!", "\u0301"])
        r = rng.random()
        if r < 0.6:
            n = rng.randint(1, 50)
        elif r < 0.9:
            n = rng.randint(50, 2000)
        else:
            n = rng.randint(2000, 20000)
        return ch * n
    # tiny alphabet, stresses lookahead in the split regex
    alpha = ["a", " ", "\n", "\r", "1", ".", "'", "s", "\u0301", "\u00a0", "\t"]
    return "".join(rng.choice(alpha) for _ in range(rng.randint(1, 40)))


class _SourceSampler:
    def __init__(self, root, rels):
        self.root = root
        self.rels = rels
        self.cache = {}

    def _text(self, rel):
        t = self.cache.get(rel)
        if t is None:
            try:
                raw = (self.root / rel).read_bytes()
            except OSError:
                raw = b""
            if b"\x00" in raw[:8192]:
                t = ""
            else:
                t = raw.decode("utf-8", errors="replace")
            if len(self.cache) >= 256:
                self.cache.clear()
            self.cache[rel] = t
        return t

    def chunk(self, rng):
        for _ in range(20):
            t = self._text(self.rels[rng.randrange(len(self.rels))])
            if not t:
                continue
            r = rng.random()
            if r < 0.7:
                n = rng.randint(1, 800)
            elif r < 0.97:
                n = rng.randint(800, 4000)
            else:
                n = rng.randint(4000, 60000)
            start = rng.randrange(len(t))  # random char offset, usually mid-line
            s = t[start:start + n]
            if s:
                return s
        return None


def _git_source_files(root):
    try:
        p = subprocess.run(["git", "ls-files"], cwd=str(root), capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return []
    if p.returncode != 0:
        return []
    names = [n.rstrip("\r") for n in p.stdout.decode("utf-8", "replace").split("\n")]
    keep = []
    for rel in sorted(set(n for n in names if n)):
        if os.path.splitext(rel)[1].lower() not in SOURCE_EXTS:
            continue
        full = root / rel
        try:
            if full.is_file() and full.stat().st_size <= SOURCE_MAX_FILE:
                keep.append(rel)
        except OSError:
            continue
    return keep


def _intern_pieces(intern_dir):
    out = []
    d = Path(intern_dir)
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.txt")):
        text = p.read_bytes().decode("utf-8")
        if text.startswith("\ufeff"):
            text = text[1:]
        # The file-final newline is not adjacent to a separator; drop it (CRLF counts as one newline).
        if text.endswith("\r\n"):
            text = text[:-2]
        elif text.endswith("\n"):
            text = text[:-1]
        cur = []
        for line in text.split("\n"):
            if line.rstrip("\r") == INTERN_SEP:
                # the newline adjacent to the separator is the one before it (CRLF = one newline)
                if cur and cur[-1].endswith("\r"):
                    cur[-1] = cur[-1][:-1]
                piece = "\n".join(cur)
                if piece:
                    out.append(piece)
                cur = []
            else:
                cur.append(line)
        piece = "\n".join(cur)
        if piece:
            out.append(piece)
    return out


def _fallback_code(rng):
    return gen_code(rng)


def build_corpus(seed=1, target=24000, repo_root=None, intern_dir=None):
    """Return [(category, text)], deterministic for a seed, len >= target (plus intern pieces)."""
    rng = random.Random(seed)
    root = Path(repo_root) if repo_root else REPO_ROOT
    scale = float(target) / float(sum(CATEGORY_WEIGHTS.values()))
    counts = {c: max(1, int(round(w * scale))) for c, w in CATEGORY_WEIGHTS.items() if c != "fuzz"}
    counts["fuzz"] = max(1, int(round(CATEGORY_WEIGHTS["fuzz"] * scale)))

    rels = _git_source_files(root)
    sampler = _SourceSampler(root, rels) if rels else None
    if sampler is None:
        print("WARNING: git ls-files gave no source files; 'source' category uses code snippets.",
              file=sys.stderr)

    out = []
    for _ in range(counts["source"]):
        s = sampler.chunk(rng) if sampler is not None else None
        out.append(("source", s if s is not None else _fallback_code(rng)))

    for _ in range(counts["multilingual"]):
        out.append(("multilingual", gen_multilingual(rng)))
    for _ in range(counts["whitespace"]):
        out.append(("whitespace", gen_whitespace(rng)))
    out.append(("whitespace", ""))  # the empty string itself
    for _ in range(counts["digits"]):
        out.append(("digits", gen_digits(rng)))
    for _ in range(counts["contractions"]):
        out.append(("contractions", gen_contraction(rng)))
    for _ in range(counts["code"]):
        out.append(("code", gen_code(rng)))
    for _ in range(counts["chat"]):
        out.append(("chat", gen_chat(rng)))

    fuzz_n = counts["fuzz"]
    subs = [s for s, _ in FUZZ_SHARES]
    sub_w = [w for _, w in FUZZ_SHARES]
    for _ in range(fuzz_n):
        out.append(("fuzz", gen_fuzz(rng, rng.choices(subs, weights=sub_w)[0])))

    if intern_dir:
        for piece in _intern_pieces(intern_dir):
            out.append(("intern", piece))

    # top up with extra fuzz when short of target
    while len(out) < target:
        out.append(("fuzz", gen_fuzz(rng, rng.choices(subs, weights=sub_w)[0])))

    for _, t in out:
        check_valid_str(t)
    return out


def single_codepoint_corpus(lo=0, hi=MAX_CP):
    """Yield strings for every code point in [lo, hi] (no surrogates), 4 contexts each."""
    for cp in range(lo, hi + 1):
        if SURR_LO <= cp <= SURR_HI:
            continue
        c = chr(cp)
        yield c
        yield "a" + c
        yield " " + c + "a"
        yield "1" + c + "1"


# ---------------------------------------------------------------------------
# Reference (tiktoken) and optional HF reference
# ---------------------------------------------------------------------------

def load_special_names(model_dir) -> dict:
    cfg = json.loads((Path(model_dir) / "tokenizer_config.json").read_text(encoding="utf-8"))
    decl = cfg.get("added_tokens_decoder") or {}
    known = {}
    for k, v in decl.items():
        known[int(k)] = v.get("content") if isinstance(v, dict) else str(v)
    return {tid: known.get(tid, f"<|reserved_token_{tid}|>")
            for tid in range(SPECIAL_BASE, SPECIAL_BASE + NUM_SPECIAL)}


def _load_ranks(model_dir):
    from tiktoken.load import load_tiktoken_bpe
    return load_tiktoken_bpe(str(Path(model_dir) / "tiktoken.model"))


class Reference:
    def __init__(self, model_dir):
        import tiktoken
        ranks = _load_ranks(model_dir)
        if len(ranks) != SPECIAL_BASE:
            raise ValueError(f"unexpected base vocab size {len(ranks)} (want {SPECIAL_BASE})")
        names = load_special_names(model_dir)
        specials = {}
        for tid in sorted(names):
            if names[tid] in specials:
                raise ValueError(f"duplicate special name {names[tid]!r}")
            specials[names[tid]] = tid
        self.specials = specials
        self.id_to_name = {tid: name for name, tid in specials.items()}
        self.enc = tiktoken.Encoding(
            name=Path(model_dir).name, pat_str=PAT_STR, mergeable_ranks=ranks, special_tokens=specials,
        )
        self.n_vocab = self.enc.n_vocab
        if self.n_vocab != EXPECTED_VOCAB:
            raise ValueError(f"unexpected n_vocab {self.n_vocab}")

    def encode(self, text, special):
        if special:
            return self.enc.encode(text, allowed_special="all", disallowed_special=())
        return self.enc.encode(text, disallowed_special=())

    def decode_bytes(self, ids, skip_special):
        dec = self.enc.decode_single_token_bytes
        if skip_special:
            return b"".join(dec(i) for i in ids if i not in self.id_to_name)
        return b"".join(dec(i) for i in ids)


def _bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class HFReference:
    """Informational only: tokenizers.Tokenizer built from the same ranks. Supports special=True only."""

    def __init__(self, model_dir):
        from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
        ranks = _load_ranks(model_dir)
        names = load_special_names(model_dir)
        self.skipped_no_split = 0
        bmap = _bytes_to_unicode()
        vocab = {}
        for tok, rank in ranks.items():
            vocab["".join(bmap[b] for b in tok)] = rank
        for tid, name in names.items():
            if name in vocab:
                raise ValueError(f"special {name!r} collides with a byte-level token")
            vocab[name] = tid
        # tiktoken -> HF merge recovery (same recipe as transformers' generate_merges):
        # every split of a token whose halves are both in the vocab yields a merge.
        scored = []
        for tok, rank in ranks.items():
            if len(tok) < 2:
                continue
            local = []
            for i in range(1, len(tok)):
                a, b = tok[:i], tok[i:]
                ra, rb = ranks.get(a), ranks.get(b)
                if ra is not None and rb is not None:
                    local.append((ra, rb, a, b))
            if not local:
                # tiktoken's vocab is not prefix-closed; such tokens get no merge rule
                self.skipped_no_split += 1
                continue
            local.sort()
            for ra, rb, a, b in local:
                scored.append((rank, ra, rb, a, b))
        scored.sort(key=lambda x: (x[0], x[1], x[2]))
        merges = [("".join(bmap[x] for x in a), "".join(bmap[x] for x in b)) for _, _, _, a, b in scored]
        bpe = models.BPE(vocab=vocab, merges=merges, ignore_merges=True, fuse_unk=False)
        tok = Tokenizer(bpe)
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(PAT_STR), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        tok.decoder = decoders.ByteLevel()
        tok.add_special_tokens([AddedToken(n, special=True, normalized=False) for n in names.values()])
        bad = [(tid, name) for tid, name in names.items() if tok.token_to_id(name) != tid]
        if bad:
            raise ValueError(f"HF special id mismatch for {len(bad)} tokens, e.g. {bad[:3]}")
        self.tok = tok

    def encode(self, text, special=True):
        if not special:
            raise NotImplementedError("HF reference only supports special=True")
        return self.tok.encode(text, add_special_tokens=False).ids


def make_reference(model_dir):
    return Reference(model_dir)


def make_hf_reference(model_dir):
    return HFReference(model_dir)


# ---------------------------------------------------------------------------
# CLI driver
# ---------------------------------------------------------------------------

def _resolve_cli(arg):
    if arg:
        return Path(arg)
    for c in DEFAULT_CLI_CANDIDATES:
        if c.exists():
            return c
    return DEFAULT_CLI_CANDIDATES[0]


def run_cli(cli, model_dir, args, timeout=None):
    cmd = [str(cli), str(model_dir)] + list(args)
    env = dict(os.environ)
    env.update(THREAD_ENV)
    try:
        p = subprocess.run(cmd, capture_output=True, env=env, timeout=timeout)
    except OSError as exc:
        raise CliError(f"cannot run CLI {cli}: {exc}") from exc
    if p.returncode != 0:
        err = p.stderr.decode("utf-8", "replace")[-2000:]
        raise CliError(f"CLI rc={p.returncode}: {' '.join(cmd)}\n{err}")
    return p.stdout.decode("utf-8", "replace")


def cli_encode(cli, model_dir, work, texts, special, tag):
    inp = work / f"cli_in_{tag}.bin"
    out = work / f"cli_out_{tag}.bin"
    write_records_text(inp, texts)
    args = ["encode", str(inp), str(out)] + (["--special"] if special else [])
    run_cli(cli, model_dir, args)
    res = read_records_ids(out)
    if len(res) != len(texts):
        raise CliError(f"CLI encode returned {len(res)} records for {len(texts)} inputs")
    return res


def cli_decode(cli, model_dir, work, id_seqs, skip_special, tag):
    inp = work / f"cli_dec_in_{tag}.bin"
    out = work / f"cli_dec_out_{tag}.bin"
    write_records_ids(inp, id_seqs)
    args = ["decode", str(inp), str(out)] + (["--skip-special"] if skip_special else [])
    run_cli(cli, model_dir, args)
    res = read_records_bytes(out)
    if len(res) != len(id_seqs):
        raise CliError(f"CLI decode returned {len(res)} records for {len(id_seqs)} inputs")
    return res


def cli_bench(cli, model_dir, in_path, iters, special=True):
    out = run_cli(cli, model_dir, ["bench", str(in_path), str(iters)] + (["--special"] if special else []))
    lines = [ln for ln in out.splitlines() if ln.strip()]
    if not lines:
        raise CliError("CLI bench printed nothing")
    return json.loads(lines[-1])


# ---------------------------------------------------------------------------
# Checking
# ---------------------------------------------------------------------------

def _cps(text, limit=40):
    return " ".join("U+%04X" % ord(c) for c in text[:limit])


def _first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else -1


class Checker:
    KINDS = ("encode_special", "encode_nospecial", "decode", "decode_skip", "hf_vs_ref_special")

    def __init__(self, ref, cli, model_dir, work, hf=None, show=10, store_cap=5000):
        self.ref = ref
        self.cli = cli
        self.model_dir = model_dir
        self.work = work
        self.hf = hf
        self.show = show
        self.store_cap = store_cap
        self.stats = {k: {} for k in self.KINDS}
        self.raw_diff = {}
        self.mism = []
        self.mism_total = 0
        self.calls = 0

    def _stat(self, kind, cat, ok):
        st = self.stats[kind].setdefault(cat, [0, 0])
        st[1] += 1
        if ok:
            st[0] += 1

    def _mismatch(self, rec):
        self.mism_total += 1
        if len(self.mism) < self.store_cap:
            self.mism.append(rec)

    def encode(self, items, special, kind, tag):
        """items: list of (global_index, category, text). Returns ref ids as arrays."""
        texts = [it[2] for it in items]
        ref_ids = [array(_U32, self.ref.encode(t, special)) for t in texts]
        if self.hf is not None and special and kind == "encode_special":
            for (g, c, t), rid in zip(items, ref_ids):
                try:
                    hid = array(_U32, self.hf.encode(t, True))
                except Exception:  # informational only
                    hid = None
                self._stat("hf_vs_ref_special", c, hid == rid)
        if self.cli is None:
            return ref_ids
        cli_ids = cli_encode(self.cli, self.model_dir, self.work, texts, special, tag)
        self.calls += 1
        for (g, c, t), rid, cid in zip(items, ref_ids, cli_ids):
            ok = rid == cid
            self._stat(kind, c, ok)
            if not ok:
                self._mismatch({"kind": kind, "category": c, "index": g, "text": t,
                                "ref": rid.tolist(), "cli": cid.tolist(),
                                "first_diff": _first_diff(rid, cid)})
        return ref_ids

    def decode(self, items, ids_list, skip_special, kind, tag):
        """items aligned with ids_list (ids from the reference encoder)."""
        ref_b = [self.ref.decode_bytes(ids, skip_special) for ids in ids_list]
        if self.cli is None:
            return
        cli_b = cli_decode(self.cli, self.model_dir, self.work, ids_list, skip_special, tag)
        self.calls += 1
        for (g, c, t), rb, cb in zip(items, ref_b, cli_b):
            rs = rb.decode("utf-8", "replace")
            cs = cb.decode("utf-8", "replace")
            ok = rs == cs
            self._stat(kind, c, ok)
            if rb != cb:
                self.raw_diff[kind] = self.raw_diff.get(kind, 0) + 1
            if not ok:
                self._mismatch({"kind": kind, "category": c, "index": g, "text": t,
                                "ref_decoded": rs, "cli_decoded": cs,
                                "first_diff": _first_diff(rs, cs)})

    def print_mismatches(self):
        for rec in self.mism[: self.show]:
            print(f"--- MISMATCH [{rec['kind']}] category={rec['category']} index={rec['index']}")
            if "text" in rec and rec["text"] is not None:
                print(f"    text={repr(rec['text'])[:200]}")
                print(f"    code points: {_cps(rec['text'])}")
            if "ref" in rec:
                r, c = rec["ref"], rec["cli"]
                print(f"    ref ids ({len(r)}): {r[:40]}")
                print(f"    cli ids ({len(c)}): {c[:40]}")
                print(f"    first differing index: {rec['first_diff']}")
                if rec["first_diff"] >= 0 and rec["first_diff"] < len(r):
                    lo = max(0, rec["first_diff"] - 3)
                    print(f"    ref around diff: {r[lo:rec['first_diff'] + 4]}  cli: {c[lo:rec['first_diff'] + 4]}")
            else:
                rs, cs = rec["ref_decoded"], rec["cli_decoded"]
                print(f"    ref decoded: {repr(rs)[:200]}")
                print(f"    cli decoded: {repr(cs)[:200]}")
                print(f"    first differing char index: {rec['first_diff']}")

    def write_jsonl(self, path):
        with open(path, "w", encoding="utf-8") as f:
            for rec in self.mism:
                f.write(json.dumps(rec, ensure_ascii=True) + "\n")

    def print_stats(self):
        for kind in self.KINDS:
            table = self.stats[kind]
            if not table:
                continue
            tot_ok = sum(v[0] for v in table.values())
            tot = sum(v[1] for v in table.values())
            label = {"encode_special": "ENCODE special=True", "encode_nospecial": "ENCODE special=False",
                     "decode": "DECODE skip_special=False", "decode_skip": "DECODE skip_special=True",
                     "hf_vs_ref_special": "INFO HF vs tiktoken (special=True, not a gate)"}[kind]
            print(f"{label}: total {tot_ok}/{tot}")
            for cat in sorted(table):
                ok, n = table[cat]
                print(f"    {cat:14s} {ok}/{n}")
            if kind in self.raw_diff:
                print(f"    (raw byte differences with equal decoded text are not counted; raw diffs: "
                      f"{self.raw_diff[kind]})")


def print_corpus_summary(corpus, seed, target):
    agg = {}
    for cat, t in corpus:
        a = agg.setdefault(cat, [0, 0, 0])
        a[0] += 1
        a[1] += len(t)
        a[2] += len(t.encode("utf-8"))
    total_n = len(corpus)
    total_b = sum(a[2] for a in agg.values())
    print(f"corpus seed={seed} target={target} strings={total_n} total_chars={sum(a[1] for a in agg.values())} "
          f"total_bytes={total_b}")
    for cat in CATEGORIES:
        if cat in agg:
            n, ch, by = agg[cat]
            print(f"    {cat:14s} strings={n:6d} chars={ch:10d} bytes={by:10d}")
    return total_b


def run_corpus(args, checker, work, model_dir):
    corpus = build_corpus(args.seed, args.target, REPO_ROOT, args.intern_dir)
    if args.limit:
        corpus = corpus[: args.limit]
    print_corpus_summary(corpus, args.seed, args.target)
    texts = [t for _, t in corpus]
    cats = [c for c, _ in corpus]
    corpus_bin = work / f"corpus_{args.seed}.bin"
    write_records_text(corpus_bin, texts)
    print(f"corpus written: {corpus_bin}")

    items = [(i, cats[i], texts[i]) for i in range(len(texts))]
    t0 = time.perf_counter()
    ref_ids = checker.encode(items, True, "encode_special", "special")
    print(f"reference encode (special=True) {len(items)} strings: {time.perf_counter() - t0:.2f}s")

    nos = [it for it in items if it[1] in NOSPECIAL_CATS]
    if nos:
        checker.encode(nos, False, "encode_nospecial", "nospecial")

    checker.decode(items, ref_ids, False, "decode", "dec_full")
    step = max(1, len(items) // 3000)
    sub = items[::step]
    checker.decode(sub, [ref_ids[g] for g, _, _ in sub], True, "decode_skip", "dec_skip")
    return corpus_bin


def run_bench(args, ref, hf, cli, model_dir, corpus_bin, texts):
    total_bytes = sum(len(t.encode("utf-8")) for t in texts)
    print(f"\nBENCH input: {len(texts)} strings, {total_bytes} bytes ({total_bytes / 1e6:.2f} MB)")

    def best_of(fn, reps=3):
        best = None
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            dt = time.perf_counter() - t0
            best = dt if best is None or dt < best else best
        return best

    dt = best_of(lambda: [ref.encode(t, True) for t in texts])
    print(f"tiktoken single-thread encode (special=True), best of 3: {dt:.3f}s  {total_bytes / dt / 1e6:.3f} MB/s")
    if hf is not None:
        dt = best_of(lambda: [hf.encode(t, True) for t in texts])
        print(f"HF tokenizers encode loop (special=True), best of 3: {dt:.3f}s  {total_bytes / dt / 1e6:.3f} MB/s")
    if cli is None:
        print("CLI bench skipped: CLI not found")
        return
    iters = args.bench_iters
    res = cli_bench(cli, model_dir, corpus_bin, iters, special=True)
    secs = float(res["seconds"])
    n = int(res["bytes"])
    if n == total_bytes * iters:
        nbytes = n
    elif n == total_bytes:
        nbytes = n * iters
    else:
        print(f"WARNING: CLI bench reported bytes={n}; expected {total_bytes} or {total_bytes * iters}")
        nbytes = n * iters
    print(f"CLI bench (iters={iters}): {res}  -> {nbytes / secs / 1e6:.3f} MB/s")


def run_exhaustive(args, checker, work, lo, hi):
    batch_n = 200000
    gen = single_codepoint_corpus(lo, hi)
    gidx = 0
    batches = 0
    t0 = time.perf_counter()
    while True:
        chunk = list(itertools.islice(gen, batch_n))
        if not chunk:
            break
        batches += 1
        items = [(gidx + i, "codepoint", t) for i, t in enumerate(chunk)]
        gidx += len(chunk)
        ref_ids = checker.encode(items, True, "encode_special", "cp%d" % batches)
        checker.decode(items, ref_ids, False, "decode", "cpdec%d" % batches)
        print(f"  batch {batches}: strings so far {gidx}  mismatches so far {checker.mism_total}", flush=True)
    print(f"exhaustive: cp range U+{lo:04X}..U+{hi:04X}, strings={gidx}, {time.perf_counter() - t0:.1f}s")


def build_parser():
    ap = argparse.ArgumentParser(description="tiktoken vs taurus_bpe_cli parity harness (see module docstring)")
    ap.add_argument("--cli", default=None, help="path to taurus_bpe_cli (default native/taurus_bpe_cli.exe)")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--target", type=int, default=24000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--work-dir", default=None,
                    help="default: <tmp>/opencode/bpe_parity (or <tmp>/bpe_parity)")
    ap.add_argument("--intern-dir", default=None, help="dir of *.txt files split by '=====' lines")
    ap.add_argument("--hf", action="store_true", help="also build an HF tokenizers reference (informational)")
    ap.add_argument("--bench", action="store_true", help="time tiktoken, HF (--hf) and the CLI bench")
    ap.add_argument("--bench-iters", type=int, default=3)
    ap.add_argument("--exhaustive-cp", action="store_true",
                    help="run every code point in 4 contexts instead of the corpus")
    ap.add_argument("--cp-range", nargs=2, metavar=("LO", "HI"), default=None,
                    help="hex code point range for --exhaustive-cp, e.g. 0 FFFF")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N corpus strings")
    ap.add_argument("--show", type=int, default=10, help="number of mismatches to print")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    model_dir = Path(args.model_dir)
    if not (model_dir / "tiktoken.model").is_file():
        print(f"ERROR: no tiktoken.model under {model_dir}", file=sys.stderr)
        return 2
    work = Path(args.work_dir) if args.work_dir else default_work_dir()
    work.mkdir(parents=True, exist_ok=True)
    print(f"model_dir={model_dir}\nwork_dir={work}")

    t0 = time.perf_counter()
    ref = make_reference(model_dir)
    print(f"reference ready: n_vocab={ref.n_vocab} specials={len(ref.specials)} ({time.perf_counter() - t0:.2f}s)")

    cli = _resolve_cli(args.cli)
    cli_ok = cli.is_file()
    if not cli_ok:
        print(f"WARNING: CLI not found at {cli}; reference-only run. NOT VERIFIED.")

    hf = None
    if args.hf:
        try:
            hf = make_hf_reference(model_dir)
            print(f"HF reference built (informational; {hf.skipped_no_split} tokens had no merge split).")
        except Exception as exc:  # warn and continue, tiktoken stays the judge
            print(f"WARNING: could not build HF reference, skipping it: {type(exc).__name__}: {exc}")

    checker = Checker(ref, cli if cli_ok else None, model_dir, work, hf=hf, show=args.show)
    texts_for_bench = None
    corpus_bin = None
    if args.exhaustive_cp:
        lo, hi = (int(args.cp_range[0], 16), int(args.cp_range[1], 16)) if args.cp_range else (0, MAX_CP)
        run_exhaustive(args, checker, work, lo, hi)
    else:
        corpus_bin = run_corpus(args, checker, work, model_dir)
        if args.bench:
            texts_for_bench = read_records_text(corpus_bin)

    print()
    checker.print_stats()
    print(f"mismatches total: {checker.mism_total}")
    if checker.mism_total:
        checker.print_mismatches()
        jl = work / "mismatches.jsonl"
        checker.write_jsonl(jl)
        print(f"mismatches written: {jl} (first {len(checker.mism)} records)")

    if args.bench and texts_for_bench is not None:
        run_bench(args, ref, hf, cli if cli_ok else None, model_dir, corpus_bin, texts_for_bench)

    if not cli_ok:
        print("RESULT: NOT VERIFIED (CLI missing)")
        return 2
    if checker.mism_total:
        print("RESULT: FAIL")
        return 1
    print("RESULT: PASS (all compared items matched)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
