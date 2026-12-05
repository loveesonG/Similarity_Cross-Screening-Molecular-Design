# mol_utils/chem.py
# 分子处理基础工具：指纹、SMILES 规范化、标准化、3D 嵌入、分子属性计算。
# remover 单例必须定义在模块顶层，以便 fork 后 worker 进程直接继承。

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Lipinski
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.Chem.SaltRemover import SaltRemover

from configs.params import (
    FP_NBITS,
    FP_RADIUS,
    MAX_INPUT_ATOMS,
    MAX_INPUT_MOL_WEIGHT,
)
from scoring.sa_score import calculate_sa_score

# ── 模块级单例（不要移入函数内部） ───────────────────────────────────────────────
remover = SaltRemover()
_morgan_gen = GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_NBITS)


def build_fp(mol):
    return _morgan_gen.GetFingerprint(mol)


def safe_smiles(mol):
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def standardize_mol_worker(smi):
    if pd.isna(smi):
        return None, None

    try:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            return None, None

        if mol.GetNumHeavyAtoms() > MAX_INPUT_ATOMS:
            return None, None

        mol = remover.StripMol(mol)
        if mol is None or mol.GetNumAtoms() == 0:
            return None, None

        if Descriptors.MolWt(mol) > MAX_INPUT_MOL_WEIGHT:
            return None, None

        Chem.SanitizeMol(mol)
        can_smi = safe_smiles(mol)
        if not can_smi:
            return None, None

        clean_mol = Chem.MolFromSmiles(can_smi)
        return clean_mol, can_smi
    except Exception:
        return None, None


def get_connected_largest_fragment(mol):
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if not frags:
        return None
    return sorted(frags, key=lambda x: x.GetNumHeavyAtoms(), reverse=True)[0]


def strip_dummy_atoms(mol):
    try:
        mol = Chem.Mol(mol)
        dummy = Chem.MolFromSmarts("[#0]")
        clean = Chem.DeleteSubstructs(mol, dummy)
        clean = get_connected_largest_fragment(clean)
        if clean is None or clean.GetNumAtoms() == 0:
            return None
        Chem.SanitizeMol(clean)
        return clean
    except Exception:
        return None


def calculate_props(mol):
    if mol is None:
        return {}

    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    rot = Descriptors.NumRotatableBonds(mol)
    heavy = mol.GetNumHeavyAtoms()
    lip_viol = sum([mw > 500, logp > 5, hbd > 5, hba > 10])

    return {
        "SA_Score": calculate_sa_score(mol),
        "MW": round(mw, 2),
        "LogP": round(logp, 2),
        "QED": round(Descriptors.qed(mol), 3),
        "HBD": hbd,
        "HBA": hba,
        "TPSA": round(Descriptors.TPSA(mol), 2),
        "Lipinski_Violations": lip_viol,
        "RotBonds": rot,
        "HeavyAtoms": heavy,
    }


def try_embed_3d(mol):
    try:
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        res = AllChem.EmbedMolecule(mol_h, params)
        return res == 0
    except Exception:
        return False
