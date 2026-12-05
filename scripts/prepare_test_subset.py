# scripts/prepare_test_subset.py
# 从全量输入文件中筛选适合 BRICS 拼接的小分子子集，用于快速测试 ADMET/PLAPT 流程。
#
# 筛选逻辑：
#   - MW ≤ 400 Da（拼接后产物才能 ≤ 800 Da）
#   - RotBonds ∈ [2, 8]（拼接后满足 [2, 10]）
#   - SA_Score ≤ 5.5（拼接后不超过 7.5）
#   - QED ≥ 0.40（拼接后不低于 0.35）
# 按 Tanimoto_Avg 降序取 top-N，保存到 tests/ 目录。
#
# 用法：
#   python scripts/prepare_test_subset.py [--top-n 500]

import argparse
import sys
from pathlib import Path

# 确保 src/ 在路径中
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from tqdm import tqdm

from scoring.sa_score import calculate_sa_score

RDLogger.DisableLog("rdApp.*")

INPUT_FILES = {
    "Q96RI1": _ROOT / "data/processed/merged_results_Q96RI1_v2.csv",
    "P04035": _ROOT / "data/processed/merged_results_P04035_v2.csv",
}
OUTPUT_DIR = _ROOT / "tests"

# 筛选阈值
MAX_MW = 400
MIN_ROTBONDS = 2
MAX_ROTBONDS = 8
MAX_SA = 5.5
MIN_QED = 0.40


def score_molecule(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    mw = Descriptors.MolWt(mol)
    rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
    qed = Descriptors.qed(mol)
    sa = calculate_sa_score(mol)
    return mw, rot, sa, qed


def _filter_and_rank(path, target_id, top_n, max_mw, max_sa, min_qed):
    df = pd.read_csv(path, sep=None, engine="python")
    results = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Scoring {target_id}"):
        smi = str(row.get("Hit_SMILES", ""))
        props = score_molecule(smi)
        if props is None:
            continue
        mw, rot, sa, qed = props
        if (mw <= max_mw
                and MIN_ROTBONDS <= rot <= MAX_ROTBONDS
                and sa <= max_sa
                and qed >= min_qed):
            results.append({
                **row.to_dict(),
                "MW": round(mw, 2),
                "RotBonds": rot,
                "SA_Score": round(sa, 3),
                "QED": round(qed, 3),
            })

    if not results:
        print(f"  [{target_id}] WARNING: 0 molecules passed filters — consider relaxing thresholds.")
        return pd.DataFrame()

    result_df = pd.DataFrame(results).sort_values("Tanimoto_Avg", ascending=False)
    selected = result_df.head(top_n).reset_index(drop=True)
    print(
        f"  [{target_id}] {len(df)} input → {len(results)} passed filters → "
        f"top {len(selected)} selected (Tanimoto_Avg range: "
        f"{selected['Tanimoto_Avg'].min():.3f}–{selected['Tanimoto_Avg'].max():.3f})"
    )
    return selected


def main():
    parser = argparse.ArgumentParser(
        description="Pre-filter input molecules for fast ADMET/PLAPT pipeline testing."
    )
    parser.add_argument("--top-n", type=int, default=2500,
                        help="Number of molecules to select per target (default: 2500)")
    parser.add_argument("--max-mw", type=float, default=MAX_MW)
    parser.add_argument("--max-sa", type=float, default=MAX_SA)
    parser.add_argument("--min-qed", type=float, default=MIN_QED)
    args = parser.parse_args()

    # Use parsed thresholds throughout
    max_mw = args.max_mw
    max_sa = args.max_sa
    min_qed = args.min_qed
    top_n = args.top_n

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[prepare_test_subset] Filters: MW≤{max_mw}, RotBonds∈[{MIN_ROTBONDS},{MAX_ROTBONDS}], "
          f"SA≤{max_sa}, QED≥{min_qed}")
    print(f"[prepare_test_subset] Selecting top-{top_n} per target → {OUTPUT_DIR}/\n")

    for target_id, path in INPUT_FILES.items():
        out_path = OUTPUT_DIR / f"merged_results_{target_id}_v2_filtered.csv"
        filtered = _filter_and_rank(path, target_id, top_n, max_mw, max_sa, min_qed)
        filtered.to_csv(out_path, index=False)
        print(f"  → saved: {out_path}\n")

    print("[prepare_test_subset] Done.")
    print("\nTo run the pipeline with filtered data:")
    print(f"  python main.py design \\")
    print(f"    --input-files tests/merged_results_Q96RI1_v2_filtered.csv \\")
    print(f"                  tests/merged_results_P04035_v2_filtered.csv \\")
    print(f"    --out-file outputs/test_filtered/Result_filtered_handoff.csv \\")
    print(f"    --uniprot-a Q96RI1 --uniprot-b P04035 \\")
    print(f"    --fasta-a src/custom/uniprot_sprot.fasta")


if __name__ == "__main__":
    main()
