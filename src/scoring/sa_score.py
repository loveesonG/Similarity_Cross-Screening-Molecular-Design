# scoring/sa_score.py
# SA Score 计算 + PAINS / 结构警报检查。
# 三个模块级缓存变量在主进程 prepare_items_from_df 阶段首次触发初始化，
# fork 后 worker 进程直接继承，无需重新加载模型。

import math

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

from configs.params import FP_RADIUS
from configs.schema import FALLBACK_STRUCTURAL_ALERTS

try:
    from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
except Exception:
    FilterCatalog = None
    FilterCatalogParams = None

# ── 模块级惰性缓存（不要移入函数内部） ──────────────────────────────────────────
_fscores = None
_pains_catalog = None
_fallback_alert_patterns = None
_morgan_count_gen = GetMorganGenerator(radius=FP_RADIUS)


def _load_sa_model():
    """加载 SA Score 片段频率表，失败时返回 None。"""
    try:
        import gzip
        import os
        import pickle

        from rdkit.Chem import RDConfig

        sa_path = os.path.join(RDConfig.RDContribDir, "SA_Score", "fpscores.pkl.gz")
        with gzip.open(sa_path) as f:
            data = pickle.load(f)

        out_dict = {}
        for item in data:
            for i in range(1, len(item)):
                out_dict[item[i]] = float(item[0])
        return out_dict
    except Exception:
        return None


def get_sa_model():
    global _fscores
    if _fscores is None:
        _fscores = _load_sa_model()
    return _fscores


def calculate_sa_score(mol):
    """
    计算 SA Score。
    1 = 易合成，10 = 难合成。
    若官方模型无法加载，则退回 BertzCT 代理分数。
    """
    fscores = get_sa_model()
    if fscores is None:
        ct = Descriptors.BertzCT(mol)
        return round(min(10.0, max(1.0, 1.0 + ct / 300.0)), 2)

    try:
        fp = AllChem.GetMorganFingerprint(mol, FP_RADIUS)
        fps = fp.GetNonzeroElements()
        score1 = sum(fscores.get(bit, -4.0) * count for bit, count in fps.items())
        score1 /= float(max(1, mol.GetNumAtoms()))

        ri = mol.GetRingInfo()
        n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
        n_bridged = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
        ring_penalty = sum(1 for ring in ri.AtomRings() if len(ring) > 6)
        score2 = 0.0 - n_spiro - n_bridged - ring_penalty

        n_stereo = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
        score3 = 0.0 - math.log10(n_stereo + 1)

        n_atoms = mol.GetNumAtoms()
        score4 = 0.0 - math.log10(n_atoms) if n_atoms > 45 else 0.0

        sa = score1 + score2 + score3 + score4
        sa = 11.0 - (sa + 5.0) / 1.5
        sa = min(10.0, max(1.0, sa))
        return round(sa, 2)
    except Exception:
        ct = Descriptors.BertzCT(mol)
        return round(min(10.0, max(1.0, 1.0 + ct / 300.0)), 2)


def get_pains_catalog():
    global _pains_catalog
    if _pains_catalog is not None:
        return _pains_catalog

    if FilterCatalog is None or FilterCatalogParams is None:
        _pains_catalog = False
        return _pains_catalog

    try:
        params = FilterCatalogParams()
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_A)
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_B)
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_C)
        _pains_catalog = FilterCatalog(params)
    except Exception:
        _pains_catalog = False
    return _pains_catalog


def get_fallback_alert_patterns():
    global _fallback_alert_patterns
    if _fallback_alert_patterns is None:
        patterns = {}
        for name, smarts in FALLBACK_STRUCTURAL_ALERTS.items():
            patt = Chem.MolFromSmarts(smarts)
            if patt is not None:
                patterns[name] = patt
        _fallback_alert_patterns = patterns
    return _fallback_alert_patterns


def check_pains_or_alerts(mol):
    """优先使用 RDKit PAINS catalog；不可用时退回简化结构警报。"""
    pains_catalog = get_pains_catalog()
    if pains_catalog:
        try:
            entry = pains_catalog.GetFirstMatch(mol)
            if entry is not None:
                return False, f"PAINS:{entry.GetDescription()}"
            return True, "Pass"
        except Exception:
            pass

    hits = []
    for name, patt in get_fallback_alert_patterns().items():
        if mol.HasSubstructMatch(patt):
            hits.append(name)

    if hits:
        return False, "FallbackAlert:" + ";".join(hits)
    return True, "Pass"
