from __future__ import annotations

import re

TERM_RE = re.compile(
    r"(?i)\b(?:INCAR|IBRION|POTCAR|KPOINTS|ENCUT|MDALGO|SMASS|TEBEG|POTIM|LVHAR|IDIPOL|LDIPOL|NELECT|IMAGES|LCLIMB|"
    r"LSOL|EB_K|LAMBDA_D_K|VASPsol|B3LYP|PBE0|RPBE|PBE|r2SCAN|BEEF-vdW|D3BJ|SHE|RHE|PZC|CHE|H2O|CO2|CO|H\*|COOH|OH|"
    r"VASPKIT|VASP|CP2K|GPAW|JDFTx|AIMD)\b|\b[A-Z][a-z]?\d*[A-Z][A-Za-z0-9]*\b"
)
COMPARE_RE = re.compile(r"(对比|比较|区别|差异|compare|versus|vs\.?)", re.I)
EXPLAIN_RE = re.compile(r"(为什么|为何|机理|机制|怎么|如何|解释|why|how|mechanism)", re.I)
STAT_RE = re.compile(
    r"(哪些文献|哪些论文|哪些文章|多少篇|列出所有|列出全部|统计一下|全部列出|which papers|which articles|how many papers|按.*筛选|统计.*(?:文献|论文))",
    re.I,
)

# Deduplicated, expanded bilingual dictionary for CO2RR & computational electrochemistry.
DOMAIN_ZH2EN: dict[str, list[str]] = {
    "截断能": ["cutoff energy", "cut-off energy", "ENCUT"],
    "活性位点": ["active site", "adsorption site"],
    "恒电位": ["constant potential", "constant-potential", "grand canonical", "electrode potential"],
    "恒电势": ["constant potential", "constant-potential", "grand canonical", "electrode potential"],
    "巨正则": ["grand canonical", "GC-DFT"],
    "显式水": ["explicit water", "explicit solvent"],
    "显式溶剂": ["explicit solvent", "explicit solvation"],
    "隐式溶剂": ["implicit solvation", "continuum solvation", "VASPsol"],
    "溶剂化": ["solvation", "solvation shell", "implicit solvation"],
    "水界面": ["water interface", "solid-liquid interface", "metal-water interface"],
    "界面水": ["interfacial water", "water interface"],
    "水分子": ["water molecule", "H2O"],
    "水层": ["water layer", "explicit water"],
    "真空层": ["vacuum layer", "vacuum region"],
    "氢键": ["hydrogen bond", "hydrogen bonding", "hydrogen bond network"],
    "密度": ["density profile", "density"],
    "吸附能": ["adsorption energy", "binding energy"],
    "吸附": ["adsorption", "adsorbate"],
    "脱附": ["desorption"],
    "过电位": ["overpotential"],
    "自由能": ["free energy", "Gibbs free energy"],
    "泛函": ["functional", "exchange-correlation functional"],
    "色散": ["dispersion correction", "D3", "D3BJ", "vdW"],
    "基组": ["basis set"],
    "收敛": ["convergence"],
    "轨迹": ["trajectory", "molecular dynamics"],
    "零电荷电势": ["potential of zero charge", "PZC"],
    "零电荷电位": ["potential of zero charge", "PZC"],
    "双电层": ["electrical double layer", "electric double layer", "EDL", "capacitance"],
    "界面电场": ["interfacial electric field", "local electric field"],
    "偶极校正": ["dipole correction", "IDIPOL", "LDIPOL"],
    "功函数": ["work function", "LVHAR"],
    "逸出功": ["work function", "LVHAR", "vacuum level", "Fermi energy"],
    "爬山图像": ["climbing image", "CI-NEB", "LCLIMB"],
    "热浴": ["thermostat", "MDALGO", "SMASS", "TEBEG", "AIMD"],
    "时间步长": ["time step", "POTIM", "AIMD"],
    "介电常数": ["dielectric constant", "EB_K", "VASPsol"],
    "脱溶剂化": ["desolvation", "partial desolvation"],
    "氧朝下": ["oxygen down", "water orientation"],
    "氢朝下": ["hydrogen down", "water orientation"],
    "参比电极": ["reference electrode", "RHE", "SHE"],
    "电极电势": ["electrode potential", "potential"],
    "电位": ["electrode potential", "potential"],
    "电势": ["electrode potential", "potential"],
    "电荷": ["charge", "Bader charge", "NELECT"],
    "阳离子效应": ["cation effect", "alkali cation"],
    "阴离子效应": ["anion effect", "halide ion"],
    "阳离子": ["cation", "alkali cation"],
    "阴离子": ["anion"],
    "碘离子": ["iodide", "iodide ion", "halide"],
    "氯离子": ["chloride", "chloride ion", "halide"],
    "溴离子": ["bromide", "bromide ion", "halide"],
    "氟离子": ["fluoride", "fluoride ion", "halide"],
    "卤素离子": ["halide ion", "halide"],
    "盐桥": ["salt bridge"],
    "盐溶液": ["electrolyte", "alkali cation", "salt"],
    "金属离子": ["cation", "alkali metal cation", "metal ion"],
    "电解液": ["electrolyte"],
    "界面": ["interface", "interfacial"],
    "二氧化碳": ["CO2", "carbon dioxide", "CO2RR", "CO2 reduction"],
    "一氧化碳": ["CO", "carbon monoxide"],
    "乙烯": ["ethylene", "C2H4", "C2 products"],
    "乙醇": ["ethanol", "C2H5OH"],
    "甲酸": ["formate", "formic acid", "HCOOH"],
    "甲烷": ["methane", "CH4"],
    "甲醇": ["methanol", "CH3OH"],
    "析氢": ["hydrogen evolution", "HER"],
    "还原": ["reduction", "electroreduction"],
    "加氢": ["hydrogenation"],
    "偶联": ["coupling", "C-C coupling", "CO-CO coupling", "dimerization"],
    "二聚": ["dimerization", "CO dimerization", "OCCO"],
    "CO–CO": ["CO-CO coupling", "CO dimerization"],
    "CO-CO": ["CO-CO coupling", "CO dimerization"],
    "中间体": ["intermediate", "adsorbed intermediate"],
    "过渡态": ["transition state", "activation barrier", "NEB", "CI-NEB"],
    "能垒": ["barrier", "activation energy", "reaction barrier"],
    "活化能": ["activation energy", "activation barrier"],
    "反应路径": ["reaction pathway", "reaction mechanism", "reaction network"],
    "机理": ["mechanism", "reaction mechanism"],
    "选择性": ["selectivity", "faradaic efficiency"],
    "稳定性": ["stability"],
    "晶面": ["facet", "surface facet", "crystal facet"],
    "表面": ["surface", "slab"],
    "缺陷": ["defect", "vacancy"],
    "覆盖度": ["coverage"],
    "动力学": ["kinetics"],
    "微动力学": ["microkinetic modeling", "microkinetics"],
    "从头算分子动力学": ["ab initio molecular dynamics", "AIMD"],
    "从头算": ["ab initio", "AIMD"],
    "模拟": ["simulation", "molecular dynamics"],
    "机器学习势": ["machine learning potential", "MLIP", "DeePMD", "MACE"],
    "单原子": ["single atom catalyst", "SAC", "M-N-C"],
    "补充材料": ["supporting information", "computational details"],
    "循环伏安": ["cyclic voltammetry"],
    "手册": ["manual", "documentation"],
    "教程": ["tutorial", "guide"],
}


def classify(query: str) -> str:
    if STAT_RE.search(query) and not re.search(r"(判据|方法|为什么|为何|机制|如何|怎么|统计方法)", query):
        return "stat"
    if TERM_RE.search(query):
        return "term"
    if COMPARE_RE.search(query):
        return "compare"
    if EXPLAIN_RE.search(query):
        return "explain"
    return "term"


def rewrite(query: str, mode: str, query_en: str | None = None) -> dict:
    """Produce bilingual search variants (no external network calls)."""
    variants: list[str] = [query]
    if query_en and query_en.strip():
        variants.append(query_en.strip())

    # Match longer Chinese phrases first so sub-phrases don't dominate redundantly
    extra_en: list[str] = []
    matched_zh: list[str] = []
    for zh in sorted(DOMAIN_ZH2EN.keys(), key=len, reverse=True):
        if zh in query:
            # Skip sub-phrase if fully covered by a longer already-matched key
            if any(zh in prev for prev in matched_zh):
                continue
            matched_zh.append(zh)
            extra_en.extend(DOMAIN_ZH2EN[zh])

    if extra_en:
        latin = re.findall(r"[A-Za-z][A-Za-z0-9()/_+.-]*", query)
        if query_en:
            latin.extend(re.findall(r"[A-Za-z][A-Za-z0-9()/_+.-]*", query_en))
        # Deduplicate preserving order
        combined = list(dict.fromkeys([t for t in (latin + extra_en) if t]))
        variants.append(" ".join(combined[:28]))

    return {"mode": mode, "variants": list(dict.fromkeys(v.strip() for v in variants if v.strip()))}
