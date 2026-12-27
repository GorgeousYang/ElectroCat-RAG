"""Chemistry-aware normalization and tokenization for ElectroCat KB.

Preserves exact electrocatalysis identifiers that standard ASCII regexes destroy:
- Unicode subscripts/superscripts: CO₂ -> co2, H₂O -> h2o, C₂H₄ -> c2h4
- Adsorbates: *CO -> ads_co + co, *COOH -> ads_cooh + cooh
- Metal facets: Cu(111) -> cu_111, Au(110) -> au_110
- Ions with valence: Cs+ -> ion_cs_pos, Cu2+ -> ion_cu2_pos, I- -> ion_i_neg
- Hyphenated comp-chem terms: PBE-D3 -> pbe_d3, C-C -> c_c, GC-DFT -> gc_dft
- Chinese unigrams + bigrams
"""
from __future__ import annotations

import re

_TRANS = str.maketrans({
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "⁺": "+", "⁻": "-",
    "–": "-", "—": "-", "−": "-", "‐": "-", "‑": "-", "‒": "-",
    "×": "x", "·": " ", "Å": "A", "Γ": "Gamma",
})

_ADS_RE = re.compile(r"\*([a-z][a-z0-9]{0,7})(?![a-z0-9])")
_FACET_RE = re.compile(r"(?<![a-z0-9])(cu|au|ag|pt|pd|ni|sn|ir|rh|fe|co|zn|bi|in|ru|mo|w|ti)\s*\((\d{3,4})\)")
_ION_RE = re.compile(
    r"(?<![a-z0-9])(cs|k|na|li|rb|cu|zn|fe|ni|ag|au|h|oh|cl|br|f|i|hco3|co3)(\d?[+-])(?![a-z0-9])"
)
_COMP_HYPHEN_RE = re.compile(
    r"(?<![a-z0-9])(pbe-d3\(bj\)|pbe-d3bj|pbe-d3|rpbe-d3|dft-d3\(bj\)|dft-d3bj|dft-d3|dft-d4|"
    r"beef-vdw|optb86b-vdw|optpbe-vdw|vdw-df2|vdw-df|gc-dft|ci-neb|co-co|c-c|c-o|o-h|c-h|"
    r"fe-n-c|co2rr|co2r|no3rr|pbe\+u|dft\+u|vaspsol\+\+|r2scan|m06-2x)(?![a-z0-9])"
)
_WORD_RE = re.compile(r"[a-z0-9_]+")
_ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_ZH_BIGRAM_RE = re.compile(r"[\u4e00-\u9fff]{2}")
_SAFE_TOK_RE = re.compile(r"^[a-z0-9_\u4e00-\u9fff]+$")

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "have", "has", "had", "been", "being", "can", "could", "will", "would",
    "into", "than", "then", "also", "such", "both", "each", "more", "most",
    "what", "which", "how", "why", "when", "where", "who", "whom", "does",
    "did", "about", "over", "under", "between", "through", "during", "after",
    "before", "their", "there", "these", "those", "here", "some", "only",
    "not", "but", "all", "any", "its", "our", "your", "his", "her", "may",
    "might", "very", "used", "using", "use", "via", "per",
})

_ZH_STOPWORDS = frozenset({
    "的", "了", "在", "是", "有", "没", "不", "这", "那", "上", "下", "中",
    "对", "与", "和", "或", "为", "吗", "呢", "么", "怎", "如", "何", "请",
    "给", "出", "帮", "我", "查", "一", "些", "个", "什", "哪", "问", "题",
    "存", "作", "用", "使", "设", "置", "还", "也", "就", "都", "要", "到",
    "怎么", "如何", "设置", "没有", "存在", "问题", "作用", "影响", "促进",
    "哪些", "一下", "什么", "可以", "应该", "进行", "使用", "计算", "研究",
    "方法", "是否", "帮我", "请问", "给出", "一下", "关于", "以及", "一个",
    "查一", "没有", "文献", "依据", "一下", "上的", "中的", "下的",
})


def normalize_chem(text: str) -> str:
    """Normalize Unicode subscripts, superscripts, dashes, and common symbols."""
    return (text or "").translate(_TRANS)


def _norm_compound(tok: str) -> str:
    return (
        tok.replace("++", "_pp")
        .replace("+", "_u" if tok.endswith("+u") else "_p")
        .replace("(bj)", "bj")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
    )


def tokenize(text: str) -> list[str]:
    """Emit normalized chemistry-aware tokens plus Chinese unigrams & bigrams."""
    low = normalize_chem(text).lower()
    out: list[str] = []

    for m in _ADS_RE.finditer(low):
        sp = m.group(1)
        out.append(f"ads_{sp}")
        out.append(sp)

    for m in _FACET_RE.finditer(low):
        out.append(f"{m.group(1)}_{m.group(2)}")

    for m in _ION_RE.finditer(low):
        sp, chg = m.group(1), m.group(2)
        num = chg[:-1]
        sign = "pos" if chg[-1] == "+" else "neg"
        out.append(f"ion_{sp}{num}_{sign}")

    for m in _COMP_HYPHEN_RE.finditer(low):
        out.append(_norm_compound(m.group(1)))

    out.extend(_WORD_RE.findall(low))
    zh_chars = _ZH_CHAR_RE.findall(low)
    out.extend(zh_chars)
    for i in range(len(low) - 1):
        bg = low[i : i + 2]
        if _ZH_BIGRAM_RE.match(bg):
            out.append(bg)
    return out


def fts_query_tokens(text: str, max_tokens: int = 32) -> list[str]:
    """Return deduplicated, FTS5-safe tokens prioritizing chemistry/specific terms."""
    raw = tokenize(text)
    has_zh_bigrams = any(len(t) == 2 and not t.isascii() and t not in _ZH_STOPWORDS for t in raw)
    seen: set[str] = set()
    priority: list[str] = []
    regular: list[str] = []
    for tok in raw:
        if tok in seen or not _SAFE_TOK_RE.match(tok):
            continue
        if tok in _STOPWORDS or tok in _ZH_STOPWORDS:
            continue
        if len(tok) == 1 and tok.isascii() and not tok.isdigit():
            continue
        # Omit isolated Chinese unigrams when meaningful bigrams exist to prevent
        # common single characters from flooding BM25 against 1.9% Chinese tutorials.
        if has_zh_bigrams and len(tok) == 1 and not tok.isascii():
            continue
        seen.add(tok)
        is_special = (
            tok.startswith(("ads_", "ion_"))
            or ("_" in tok)
            or any(ch.isdigit() for ch in tok)
            or (len(tok) == 2 and not tok.isascii())
        )
        if is_special:
            priority.append(tok)
        else:
            regular.append(tok)
    return (priority + regular)[:max_tokens]
