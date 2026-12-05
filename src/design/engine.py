# design/engine.py
# 分子验证（硬过滤）+ MCS/BRICSBuild 设计引擎。

from rdkit import Chem, DataStructs
from rdkit.Chem import BRICS, Descriptors, Lipinski, rdFMCS
from rdkit.Chem.Scaffolds import MurckoScaffold

from configs.params import (
    MAX_MOL_WEIGHT,
    MAX_ROTATABLE_BONDS,
    MIN_HEAVY_ATOMS,
    MIN_MOL_WEIGHT,
    MIN_ROTATABLE_BONDS,
    MCS_TIMEOUT,
    MIN_MCS_ATOMS,
    QED_CUTOFF,
    SA_SCORE_CUTOFF,
)
from mol_utils.chem import (
    build_fp,
    calculate_props,
    safe_smiles,
    strip_dummy_atoms,
    try_embed_3d,
)
from scoring.sa_score import check_pains_or_alerts


# ── 分子验证 ─────────────────────────────────────────────────────────────────

def validate_designed_mol(mol, props=None):
    """按工作流执行硬性门槛过滤。"""
    if mol is None:
        return False, "NoneMolecule"

    try:
        smi = safe_smiles(mol)
        check = Chem.MolFromSmiles(smi)
        if check is None:
            return False, "InvalidSMILES"
        mol = check
    except Exception:
        return False, "SMILESError"

    props = props or calculate_props(mol)
    mw = props.get("MW", 0.0)
    qed = props.get("QED", 0.0)
    sa = props.get("SA_Score", 10.0)
    rb = props.get("RotBonds", 999)
    heavy = props.get("HeavyAtoms", 0)

    if heavy < MIN_HEAVY_ATOMS:
        return False, f"TooSmall_HeavyAtoms<{MIN_HEAVY_ATOMS}"
    if mw < MIN_MOL_WEIGHT:
        return False, f"TooSmall_MW<{MIN_MOL_WEIGHT}"
    if mw > MAX_MOL_WEIGHT:
        return False, f"TooBig_MW>{MAX_MOL_WEIGHT}"
    if rb < MIN_ROTATABLE_BONDS:
        return False, f"TooRigid_RotBonds<{MIN_ROTATABLE_BONDS}"
    if rb > MAX_ROTATABLE_BONDS:
        return False, f"TooFlexible_RotBonds>{MAX_ROTATABLE_BONDS}"
    if sa > SA_SCORE_CUTOFF:
        return False, f"SA_Score>{SA_SCORE_CUTOFF}"
    if qed < QED_CUTOFF:
        return False, f"QED<{QED_CUTOFF}"

    is_safe, alert_msg = check_pains_or_alerts(mol)
    if not is_safe:
        return False, alert_msg

    if not try_embed_3d(mol):
        return False, "Invalid3DGeometry"

    return True, "Pass"


def get_murcko_scaffold_smiles(mol):
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if scaffold is None or scaffold.GetNumAtoms() == 0:
            return ""
        return safe_smiles(scaffold)
    except Exception:
        return ""


# ── MCS 辅助 ─────────────────────────────────────────────────────────────────

def extract_mcs_fragment(mol, core_query):
    match = mol.GetSubstructMatch(core_query)
    if not match:
        return None

    try:
        frag_smi = Chem.MolFragmentToSmiles(
            mol,
            atomsToUse=list(match),
            isomericSmiles=True,
            canonical=True,
        )
        frag = Chem.MolFromSmiles(frag_smi)
        if frag is None:
            return None
        Chem.SanitizeMol(frag)
        return frag
    except Exception:
        return None


def pick_attachment_atom(mol):
    """寻找一个带隐式价的连接位点，尽量选择非环且保留 H 的原子。"""
    candidates = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            continue
        free_valence = atom.GetTotalNumHs()
        if free_valence <= 0:
            continue
        score = (
            1 if not atom.IsInRing() else 0,
            atom.GetTotalNumHs(),
            1 if atom.GetAtomicNum() == 6 else 0,
            -atom.GetDegree(),
        )
        candidates.append((score, atom.GetIdx()))

    if not candidates:
        return None

    candidates.sort(reverse=True)
    return candidates[0][1]


def link_fragments_with_single_bond(frag_a, frag_b):
    idx_a = pick_attachment_atom(frag_a)
    idx_b = pick_attachment_atom(frag_b)
    if idx_a is None or idx_b is None:
        return None

    try:
        combo = Chem.CombineMols(frag_a, frag_b)
        rw = Chem.RWMol(combo)
        offset = frag_a.GetNumAtoms()
        rw.AddBond(idx_a, idx_b + offset, Chem.BondType.SINGLE)
        merged = rw.GetMol()
        Chem.SanitizeMol(merged)
        return merged
    except Exception:
        return None


# ── BRICS 辅助 ────────────────────────────────────────────────────────────────

def _count_dummy_atoms(mol):
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0)


def _score_brics_fragment(frag):
    return (
        _count_dummy_atoms(frag),
        frag.GetNumHeavyAtoms(),
        -Descriptors.NumRotatableBonds(frag),
        -Lipinski.RingCount(frag),
    )


def _collect_brics_fragments(mol):
    frags = list(BRICS.BRICSDecompose(mol, returnMols=True))
    filtered = []
    for frag in frags:
        if frag is None or frag.GetNumAtoms() == 0:
            continue
        if _count_dummy_atoms(frag) == 0:
            continue
        filtered.append(frag)
    return filtered


def _rank_brics_fragments(frags, limit=3):
    ranked = sorted(frags, key=_score_brics_fragment, reverse=True)
    return ranked[:limit]


def _sanitize_candidate(mol):
    try:
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        return None


def _gather_brics_products(seed_frags, reagent_frags, max_products=20):
    products = []
    seen = set()

    if not seed_frags or not reagent_frags:
        return products

    for seed in seed_frags:
        try:
            gen = BRICS.BRICSBuild(
                reagent_frags,
                seeds=[seed],
                onlyCompleteMols=True,
                uniquify=True,
                scrambleReagents=False,
                maxDepth=1,
            )
            for prod in gen:
                if prod is None:
                    continue
                prod = _sanitize_candidate(prod)
                if prod is None:
                    continue
                smi = Chem.MolToSmiles(prod, isomericSmiles=True, canonical=True)
                if smi in seen:
                    continue
                seen.add(smi)
                products.append(prod)
                if len(products) >= max_products:
                    return products
        except Exception:
            continue

    return products


def _pick_best_brics_product(products, mol_a, mol_b):
    if not products:
        return None

    fp_a = build_fp(mol_a)
    fp_b = build_fp(mol_b)

    ranked = []
    for prod in products:
        try:
            props = calculate_props(prod)
            if props.get("RotBonds", 999) > MAX_ROTATABLE_BONDS:
                continue
            fp_p = build_fp(prod)
            sim_a = DataStructs.TanimotoSimilarity(fp_p, fp_a)
            sim_b = DataStructs.TanimotoSimilarity(fp_p, fp_b)
            ranked.append((
                min(sim_a, sim_b),
                (sim_a + sim_b) / 2.0,
                -props.get("SA_Score", 10.0),
                props.get("QED", 0.0),
                -props.get("RotBonds", 0),
                Chem.MolToSmiles(prod, isomericSmiles=True, canonical=True),
                prod,
            ))
        except Exception:
            continue

    if not ranked:
        return None

    ranked.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4], x[5]), reverse=True)
    return ranked[0][-1]


def _generate_brics_linker(mol_a, mol_b):
    frags_a = _rank_brics_fragments(_collect_brics_fragments(mol_a), limit=3)
    frags_b = _rank_brics_fragments(_collect_brics_fragments(mol_b), limit=3)

    candidates = []
    candidates.extend(_gather_brics_products(frags_a[:2], frags_b, max_products=20))
    candidates.extend(_gather_brics_products(frags_b[:2], frags_a, max_products=20))

    parent_smis = {
        Chem.MolToSmiles(mol_a, isomericSmiles=True, canonical=True),
        Chem.MolToSmiles(mol_b, isomericSmiles=True, canonical=True),
    }
    filtered = [
        prod for prod in candidates
        if Chem.MolToSmiles(prod, isomericSmiles=True, canonical=True) not in parent_smis
    ]

    best = _pick_best_brics_product(filtered, mol_a, mol_b)
    if best is not None:
        return best, "Fragment_Linker_BRICS"

    return None, "BRICSBuild_failed"


# ── 公开 API ─────────────────────────────────────────────────────────────────

def design_engine(mol_a, mol_b, strategy="MCS"):
    """
    设计引擎：
    - MCS / Scaffold_Merge: 提取最大公共子结构作为高保守骨架候选
    - Linker / Fragment_Linker: BRICSBuild 增强片段连接，失败回退到基础单键连接
    """
    try:
        if strategy == "MCS":
            mcs = rdFMCS.FindMCS(
                [mol_a, mol_b],
                ringMatchesRingOnly=True,
                completeRingsOnly=True,
                timeout=MCS_TIMEOUT,
            )
            if mcs.numAtoms < MIN_MCS_ATOMS:
                return None, "MCS_too_small"

            core_query = Chem.MolFromSmarts(mcs.smartsString)
            if core_query is None:
                return None, "MCS_invalid_smarts"

            frag_a = extract_mcs_fragment(mol_a, core_query)
            frag_b = extract_mcs_fragment(mol_b, core_query)
            for frag in (frag_a, frag_b):
                if frag is not None:
                    return frag, "Scaffold_Merge"
            return None, "MCS_extract_failed"

        if strategy == "Linker":
            # BRICSBuild 增强策略
            mol_des, note = _generate_brics_linker(mol_a, mol_b)
            if mol_des is not None:
                return mol_des, note

            # 回退到基础单键连接
            frags_a = list(BRICS.BRICSDecompose(mol_a, returnMols=True))
            frags_b = list(BRICS.BRICSDecompose(mol_b, returnMols=True))
            if not frags_a or not frags_b:
                return None, "BRICS_empty"

            clean_frags_a = [strip_dummy_atoms(frag) for frag in frags_a]
            clean_frags_b = [strip_dummy_atoms(frag) for frag in frags_b]
            clean_frags_a = [frag for frag in clean_frags_a if frag is not None]
            clean_frags_b = [frag for frag in clean_frags_b if frag is not None]

            if not clean_frags_a or not clean_frags_b:
                return None, "BRICS_clean_failed"

            frag_a = sorted(clean_frags_a, key=lambda x: x.GetNumHeavyAtoms(), reverse=True)[0]
            frag_b = sorted(clean_frags_b, key=lambda x: x.GetNumHeavyAtoms(), reverse=True)[0]

            merged = link_fragments_with_single_bond(frag_a, frag_b)
            if merged is None:
                return None, "Linker_invalid"

            if Descriptors.NumRotatableBonds(merged) > MAX_ROTATABLE_BONDS:
                return None, "Linker_too_flexible"

            return merged, "Fragment_Linker"
    except Exception:
        return None, "DesignEngineError"

    return None, "UnsupportedStrategy"
