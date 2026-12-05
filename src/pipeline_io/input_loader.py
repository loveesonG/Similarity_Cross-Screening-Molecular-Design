# io/input_loader.py
# 输入文件加载、SMILES/靶点列检测、分子标准化与分子池准备。

import time
from pathlib import Path

import pandas as pd

from configs.schema import SMILES_COLUMN_ALIASES, TARGET_COLUMN_ALIASES
from mol_utils.chem import build_fp, standardize_mol_worker


def find_first_existing(columns, aliases):
    for col in aliases:
        if col in columns:
            return col
    return None


def load_input_table(path):
    return pd.read_csv(path, sep=None, engine="python")


def detect_smiles_column(df):
    smiles_col = find_first_existing(df.columns, SMILES_COLUMN_ALIASES)
    if smiles_col is not None:
        return smiles_col
    for col in df.columns:
        if "smile" in str(col).lower():
            return col
    return None


def infer_target_label(df, fallback_label):
    target_col = find_first_existing(df.columns, TARGET_COLUMN_ALIASES)
    if target_col is None:
        return fallback_label

    values = []
    for value in df[target_col].dropna().tolist():
        text = str(value).strip()
        if text:
            values.append(text)

    if not values:
        return fallback_label

    unique_values = sorted(set(values))
    if len(unique_values) == 1:
        return unique_values[0]
    return fallback_label


def prepare_items_from_df(df, target_label, source_tag):
    smiles_col = detect_smiles_column(df)
    if smiles_col is None:
        raise ValueError(
            "输入文件缺少可识别的 SMILES 列。"
            f" 支持列名: {SMILES_COLUMN_ALIASES} 或任意包含 'smile' 的列名。"
        )

    items = []
    dropped_count = 0
    t0 = time.perf_counter()

    for idx, row in df.iterrows():
        smi = row[smiles_col]
        mol, can_smi = standardize_mol_worker(smi)
        if mol is None:
            dropped_count += 1
            continue

        items.append(
            {
                "Idx": idx,
                "Target_ID": target_label,
                "SMILES": can_smi,
                "Mol": mol,
                "FP": build_fp(mol),
                "N_Atoms": mol.GetNumHeavyAtoms(),
            }
        )

    elapsed = time.perf_counter() - t0
    print(f"[预处理] {source_tag}: {len(items)} 分子, 丢弃 {dropped_count} ({elapsed:.1f}s)")

    items.sort(key=lambda x: x["N_Atoms"])
    return items, len(items), dropped_count, smiles_col


def prepare_dual_input_pool(input_files):
    file_a, file_b = input_files
    df_a = load_input_table(file_a)
    df_b = load_input_table(file_b)

    fallback_a = f"{Path(file_a).stem}_A"
    fallback_b = f"{Path(file_b).stem}_B"
    target_a = infer_target_label(df_a, fallback_a)
    target_b = infer_target_label(df_b, fallback_b)

    if target_a == target_b:
        target_a = f"{target_a}_A"
        target_b = f"{target_b}_B"

    items_a, valid_a, drop_a, smiles_col_a = prepare_items_from_df(df_a, target_a, "FileA")
    items_b, valid_b, drop_b, smiles_col_b = prepare_items_from_df(df_b, target_b, "FileB")

    data_pool = {
        target_a: items_a,
        target_b: items_b,
    }
    stats = {
        "target_a": target_a,
        "target_b": target_b,
        "valid_a": valid_a,
        "valid_b": valid_b,
        "drop_a": drop_a,
        "drop_b": drop_b,
        "smiles_col_a": smiles_col_a,
        "smiles_col_b": smiles_col_b,
        "file_a": file_a,
        "file_b": file_b,
    }
    return data_pool, stats
