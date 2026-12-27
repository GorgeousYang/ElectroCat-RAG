"""Shared high-precision computational electrochemistry parameter extractor.

Extracts candidate parameters WITH contiguous verbatim quotes ONLY from
non-reference chunks that have Methods/SI context or computational anchors.
Extraction rules:
- Strips NUL bytes before extraction.
- Allows line breaks in cutoff energy regexes (fixes missed 'cut-off energy is\\nset to be 400 eV').
- Allows hyphen before vacuum (fixes '12 Å-vacuum slab').
- Eliminates confirmed false positives:
  * 'Environ' journal citation (e.g. Energy Environ. Sci.)
  * 'SCCM' gas flow rate (e.g. 20 sccm CO2 flow)
  * 'Gaussian' smearing / math distribution / citation year (e.g. Gaussian 1619)
- Splits water metrics into physically distinct fields (F07):
  * water_thickness_A (Å / nm)
  * water_layer_count (layers / bilayers)
  * solvation_coordination (hydration / solvation / coordination shell count)
  * water_molecule_count (total explicit water molecules)
"""
from __future__ import annotations

import re
from typing import Any

COMP_ANCHOR_RE = re.compile(
    r"(?i)\b(?:DFT|VASP|VASPsol|CP2K|GPAW|AIMD|Quantum\s+ESPRESSO|JDFTx|"
    r"plane[- ]wave|PAW|projector\s+augmented|pseudopotential|slab|supercell|"
    r"k[- ]?point|cut[- ]?off|cutoff|ENCUT|functional|solvation|Monkhorst|"
    r"grand[- ]canonical|constant[- ]potential)\b"
)

METHOD_SECTION_RE = re.compile(
    r"(?i)\b(?:method|computational|simulation|detail|model|theory|experimental|supporting\s+information)\b"
)

# Strictly case-sensitive for functional and electrode names!
_FUNCTIONAL_RE = re.compile(
    r"\b(r2SCAN|r²SCAN|SCAN|BEEF-vdW|optB86b-vdW|optPBE-vdW|vdW-DF2|vdW-DF|"
    r"revPBE|RPBE|PBE0|PBE\+U|DFT\+U|PBE|HSE06|B3LYP|BLYP|PW91|TPSS|M06-2X)\b"
)
_DISPERSION_RE = re.compile(
    r"\b(DFT-D4|DFT-D3\(BJ\)|DFT-D3BJ|DFT-D3-BJ|DFT-D3|PBE-D3\(BJ\)|PBE-D3|"
    r"RPBE-D3|D3\(BJ\)|D3-BJ|D3BJ|Grimme(?:'s)?\s+D[234]|TS-vdW|TS/HI|MBD)\b"
)
_CUTOFF_FWD_RE = re.compile(
    r"(?i)(?:cut[\s-]?off(?:\s+energy)?|ENCUT|kinetic\s+energy\s+cut[\s-]?off|"
    r"plane[\s-]?wave(?:\s+basis)?\s+cut[\s-]?off)[^.;]{0,75}?(\d{2,4}(?:\.\d+)?)\s*(eV|Ry|Ha)\b"
)
_CUTOFF_REV_RE = re.compile(
    r"(?i)\b(\d{2,4}(?:\.\d+)?)\s*(eV|Ry|Ha)\b[^.;]{0,45}?(?:cut[\s-]?off|ENCUT)"
)
_KPOINTS_FWD_RE = re.compile(
    r"(?i)(\d+\s*[x×]\s*\d+\s*[x×]\s*\d+)\s*(?:Monkhorst[- ]Pack\s+)?(?:k[- ]?points?|k[- ]?mesh|mesh|grid)"
)
_KPOINTS_REV_RE = re.compile(
    r"(?i)(?:k[- ]?points?|k[- ]?mesh|Brillouin\s+zone)[^.;]{0,55}?(\d+\s*[x×]\s*\d+\s*[x×]\s*\d+)"
)
_GAMMA_RE = re.compile(r"(?i)(Γ|Gamma)[- ]point\s+only")

_WATER_THICKNESS_RE = re.compile(
    r"(?i)(\d+(?:\.\d+)?)\s*(Å|angstrom|nm)[\s-]+(?:of\s+)?(?:explicit\s+)?(?:water|H2O|H₂O|solvent|electrolyte)\s*(?:layer|slab|film|thickness)\b"
)
_WATER_LAYER_COUNT_FWD_RE = re.compile(
    r"(?i)\b(\d+(?:\.\d+)?|one|two|three|four|five|six|single|double|triple)[\s-]+(?:explicit\s+)?(?:water|H2O|H₂O)\s+(bilayers?|layers?)\b"
)
_WATER_LAYER_COUNT_REV_RE = re.compile(
    r"(?i)\b(\d+(?:\.\d+)?|one|two|three|four|five|six|single|double|triple)[\s-]+(bilayers?|layers?)\s+of\s+(?:explicit\s+)?(?:water|H2O|H₂O)\b"
)
_SOLV_COORD_RE_1 = re.compile(
    r"(?i)(?:first\s+)?(?:hydration|solvation|coordination)\s+shell\s+(?:of|with|containing|consists?\s+of|has)\s+(\d{1,2})\s*(?:water|H2O|H₂O)"
)
_SOLV_COORD_RE_2 = re.compile(
    r"(?i)\b(\d{1,2})\s+(?:explicit\s+)?(?:water|H2O|H₂O)\s+molecules?\s+(?:in|forming)\s+the\s+(?:first\s+)?(?:hydration|solvation|coordination)\s+shell"
)
_SOLV_COORD_RE_3 = re.compile(
    r"(?i)\bcoordinated\s+(?:by|with|to)\s+(\d{1,2})\s*(?:water|H2O|H₂O)"
)
_WATER_MOLECULES_RE = re.compile(
    r"(?i)\b(\d{1,3})\s+(?:explicit\s+)?(?:water|H2O|H₂O)\s+molecules?\b"
)
_SOLV_SHELL_CTX_RE = re.compile(r"(?i)\b(?:hydration|solvation|coordination)\s+shell\b|\bcoordinated\s+(?:by|with|to)\b")
_WORD_NUM = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "single": "1", "double": "2", "triple": "3"}

_VACUUM_FWD_RE = re.compile(
    r"(?i)(\d+(?:\.\d+)?)\s*(Å|angstrom|nm)[\s-]+(?:of\s+)?vacuum\b"
)
_VACUUM_REV_RE = re.compile(
    r"(?i)vacuum\s+(?:layer|region|space|gap|thickness|slab)\s*(?:of|was|is|=|:|at)?\s*(\d+(?:\.\d+)?)\s*(Å|angstrom|nm)\b"
)
# Case-sensitive reference electrodes so random text doesn't match
_POTENTIAL_RE = re.compile(
    r"([−\-+]?\d+(?:\.\d+)?)\s*V\s*(?:vs\.?|versus)?\s*(RHE|SHE|NHE|SCE|Ag/AgCl|Fc\+/Fc|PZC)\b"
)
_SOLVATION_CI_RE = re.compile(
    r"(?i)\b(VASPsol\+\+|VASPsol|Solvated\s+Jellium|SJM|CANDLE|"
    r"explicit\s+water|explicit\s+solvent|implicit\s+solvation|continuum\s+solvation)\b"
)
_ENVIRON_CS_RE = re.compile(r"\b(Environ)\b")
_ENVIRON_JOURNAL_RE = re.compile(
    r"(?i)(?:Energy\s+Environ|Chem\.?\s+Environ|Environ\.?\s+(?:Sci|Chem|Catal|Eng|Pollut|Res|Technol|Lett|Health|Impact|Int)|"
    r"Environ\.\s|Appl\.\s+Catal\.?\s+B)"
)
_ENVIRON_CODE_CTX_RE = re.compile(
    r"(?i)\b(?:Quantum\s+ESPRESSO|QE|SCCS|continuum|solvation|implicit|dielectric|cavity|module|plugin|electrostatic)\b"
)
_SCCM_CS_RE = re.compile(r"\b(SCCM)\b")
_SCCM_FLOW_CTX_RE = re.compile(
    r"(?i)(?:flow|gas|rate|\bml\b|\bmin\b|mass\s+flow|purg|bubbl|inlet|feed|stream|\d+\s*sccm\b|CO2\s+flow|Ar\s+flow|N2\s+flow|H2\s+flow)"
)

_SOFTWARE_RE = re.compile(
    r"\b(VASP|CP2K|Quantum\s+ESPRESSO|GPAW|JDFTx|ORCA|CASTEP|DMol3|ASE|"
    r"DeePMD(?:-kit)?|MACE|NequIP|LAMMPS)\b"
)
_GAUSSIAN_RE = re.compile(r"\bGaussian(?:\s*(03|09|16|98))?\b")
_GAUSSIAN_BAD_CTX_RE = re.compile(
    r"(?i)\b(?:smear\w*|broaden\w*|distribut\w*|fit\w*|noise|filter\w*|function\w*|peak\w*|kernel\w*|"
    r"width\w*|ISMEAR|SIGMA|profile\w*|curve\w*|line\s*shape|envelope|wave|basis|type\s+orbital\w*|GTO|Methfessel|Fermi)\b"
)
_GAUSSIAN_SW_CTX_RE = re.compile(
    r"(?i)(?:\b(?:program|package|software|code|suite)\b|(?:performed|carried\s+out|done|run|implemented|computed)\s+(?:with|using|in)\s+Gaussian|\b(?:using|with|in)\s+Gaussian\b)"
)


def _sentence_quote(text: str, start: int, end: int, max_len: int = 240) -> str:
    """Return a clean contiguous surrounding sentence/window around [start, end]."""
    left = max(0, start - 90)
    right = min(len(text), end + 120)
    seg_l = text[left:start]
    for sep in (". ", "; ", "\n"):
        pos = seg_l.rfind(sep)
        if pos >= 0:
            left = left + pos + len(sep)
            break
    seg_r = text[end:right]
    for sep in (". ", "; ", "\n"):
        pos = seg_r.find(sep)
        if pos >= 0:
            right = end + pos + 1
            break
    q = re.sub(r"\s+", " ", text[left:right]).strip()
    if len(q) > max_len:
        q = q[:max_len].rstrip() + "…"
    return q


def is_param_eligible(text: str, section: str = "", is_si: int = 0, is_reference: int = 0) -> bool:
    if is_reference:
        return False
    if is_si:
        return bool(COMP_ANCHOR_RE.search(text))
    if section and METHOD_SECTION_RE.search(section):
        return True
    return bool(COMP_ANCHOR_RE.search(text))


def extract_params_from_chunk(doc_id: str, chunk: dict[str, Any]) -> list[dict[str, Any]]:
    raw_text = chunk.get("text") or ""
    text = raw_text.replace("\x00", "")
    section = chunk.get("section") or ""
    is_si = int(chunk.get("is_si") or 0)
    is_ref = int(chunk.get("is_reference") or 0)
    if not text or not is_param_eligible(text, section, is_si, is_ref):
        return []
    page = chunk.get("page")
    block_id = chunk.get("id") or ""
    out: list[dict[str, Any]] = []

    def add(field: str, value: str, m: re.Match, unit: str = "", ref_elec: str = ""):
        out.append({
            "doc_id": doc_id,
            "field": field,
            "value": value.strip()[:120],
            "unit": unit,
            "ref_electrode": ref_elec,
            "source_page": page,
            "source_block_id": block_id,
            "is_si": is_si,
            "verified": 0,
            "quote": _sentence_quote(text, m.start(), m.end()),
        })

    # Functional (case-sensitive!)
    for m in _FUNCTIONAL_RE.finditer(text):
        val = m.group(1)
        if val == "SCAN" and re.search(r"\b(?:CT|MRI|AFM|STEM|TEM|SEM|UV|X-ray|EDS|XPS|XRD)\s+SCAN\b", text[max(0, m.start()-10):m.end()+2]):
            continue
        add("functional", val, m)

    # Dispersion
    for m in _DISPERSION_RE.finditer(text):
        add("dispersion", re.sub(r"\s+", " ", m.group(1)), m)

    # Cutoff energy with physical sanity bounds (allows line breaks!)
    for pat in (_CUTOFF_FWD_RE, _CUTOFF_REV_RE):
        for m in pat.finditer(text):
            num_s, unit = m.group(1), m.group(2)
            num = float(num_s)
            ul = unit.lower()
            if ul == "ev" and not (200 <= num <= 1500):
                continue
            if ul == "ry" and not (20 <= num <= 400):
                continue
            if ul == "ha" and not (10 <= num <= 200):
                continue
            canon_unit = "eV" if ul == "ev" else ("Ry" if ul == "ry" else "Ha")
            add("cutoff", num_s, m, unit=canon_unit)

    # k-points
    for pat in (_KPOINTS_FWD_RE, _KPOINTS_REV_RE):
        for m in pat.finditer(text):
            mesh = re.sub(r"\s*[x×]\s*", "x", m.group(1))
            add("kpoints", mesh, m)
    for m in _GAMMA_RE.finditer(text):
        add("kpoints", "Gamma-only", m)

    # Water metrics split by physical quantity (F07)
    for m in _WATER_THICKNESS_RE.finditer(text):
        if "vacuum" in m.group(0).lower():
            continue
        num_s, unit = m.group(1), m.group(2)
        u = "Å" if unit in ("Å", "angstrom", "Angstrom") else "nm"
        num = float(num_s)
        if u == "Å" and not (2 <= num <= 100):
            continue
        if u == "nm" and not (0.2 <= num <= 10):
            continue
        add("water_thickness_A", num_s, m, unit=u)

    for m in _WATER_LAYER_COUNT_FWD_RE.finditer(text):
        raw_n, lbl = m.group(1).lower(), m.group(2).lower()
        val = _WORD_NUM.get(raw_n, raw_n)
        u = "bilayers" if lbl.startswith("bilayer") else "layers"
        try:
            if not (1 <= float(val) <= 30):
                continue
        except ValueError:
            continue
        add("water_layer_count", val, m, unit=u)

    for m in _WATER_LAYER_COUNT_REV_RE.finditer(text):
        raw_n, lbl = m.group(1).lower(), m.group(2).lower()
        val = _WORD_NUM.get(raw_n, raw_n)
        u = "bilayers" if lbl.startswith("bilayer") else "layers"
        try:
            if not (1 <= float(val) <= 30):
                continue
        except ValueError:
            continue
        add("water_layer_count", val, m, unit=u)

    coord_spans: list[tuple[int, int]] = []
    for pat in (_SOLV_COORD_RE_1, _SOLV_COORD_RE_2, _SOLV_COORD_RE_3):
        for m in pat.finditer(text):
            cnt = int(m.group(1))
            if 1 <= cnt <= 40:
                coord_spans.append((m.start(), m.end()))
                add("solvation_coordination", str(cnt), m, unit="molecules")

    for m in _WATER_MOLECULES_RE.finditer(text):
        cnt = int(m.group(1))
        if not (1 <= cnt <= 500):
            continue
        ctx = text[max(0, m.start() - 60): min(len(text), m.end() + 60)]
        in_coord_span = any(not (m.end() < s or m.start() > e) for s, e in coord_spans)
        if in_coord_span or _SOLV_SHELL_CTX_RE.search(ctx):
            continue
        add("water_molecule_count", str(cnt), m, unit="molecules")

    # vacuum_layer (separate field; allows hyphen!)
    for pat in (_VACUUM_FWD_RE, _VACUUM_REV_RE):
        for m in pat.finditer(text):
            num_s, unit = m.group(1), m.group(2)
            num = float(num_s)
            u = "Å" if unit.lower() in ("å", "angstrom") else "nm"
            if u == "Å" and not (5 <= num <= 80):
                continue
            if u == "nm" and not (0.5 <= num <= 8):
                continue
            add("vacuum_layer", num_s, m, unit=u)

    # potential_V (MUST include reference electrode & |V| <= 4.0)
    for m in _POTENTIAL_RE.finditer(text):
        raw_v = m.group(1).replace("−", "-")
        ref_e = m.group(2)
        try:
            vnum = float(raw_v)
        except ValueError:
            continue
        if abs(vnum) > 4.0:
            continue
        add("potential_V", raw_v, m, unit="V", ref_elec=ref_e)

    # solvation_model (with strict Environ & SCCM guards)
    for m in _SOLVATION_CI_RE.finditer(text):
        add("solvation_model", re.sub(r"\s+", " ", m.group(1)), m)
    for m in _ENVIRON_CS_RE.finditer(text):
        ctx_tight = text[max(0, m.start() - 40): min(len(text), m.end() + 40)]
        ctx_wide = text[max(0, m.start() - 100): min(len(text), m.end() + 100)]
        if _ENVIRON_JOURNAL_RE.search(ctx_tight):
            continue
        if not _ENVIRON_CODE_CTX_RE.search(ctx_wide):
            continue
        add("solvation_model", m.group(1), m)
    for m in _SCCM_CS_RE.finditer(text):
        ctx = text[max(0, m.start() - 80): min(len(text), m.end() + 80)]
        if _SCCM_FLOW_CTX_RE.search(ctx):
            continue
        add("solvation_model", m.group(1), m)

    # software (with strict Gaussian guard)
    for m in _SOFTWARE_RE.finditer(text):
        add("software", re.sub(r"\s+", " ", m.group(1)), m)
    for m in _GAUSSIAN_RE.finditer(text):
        ver = m.group(1)
        ctx_bad = text[max(0, m.start() - 60): min(len(text), m.end() + 60)]
        if _GAUSSIAN_BAD_CTX_RE.search(ctx_bad):
            continue
        # Reject trailing non-version digits glued after Gaussian (e.g. "Gaussian 1619")
        tail = text[m.end(): m.end() + 6]
        if not ver and re.match(r"^\s*\d+", tail):
            continue
        if not ver:
            ctx_sw = text[max(0, m.start() - 80): min(len(text), m.end() + 80)]
            if not _GAUSSIAN_SW_CTX_RE.search(ctx_sw):
                continue
        add("software", re.sub(r"\s+", " ", m.group(0)), m)

    return out


def extract_params_for_doc(doc_id: str, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str, str, int]] = set()
    rows: list[dict[str, Any]] = []
    for c in chunks:
        for r in extract_params_from_chunk(doc_id, c):
            key = (r["field"], r["value"].lower(), r["unit"].lower(), r["ref_electrode"], int(r["is_si"]))
            if key in seen:
                continue
            seen.add(key)
            rows.append(r)
    return rows
