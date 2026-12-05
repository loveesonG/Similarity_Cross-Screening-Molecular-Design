# generation/candidates.py
# 候选分子生成 + 多进程 worker。
# process_chunk 通过 `import design.engine as engine_mod` 调用 design_engine，
# 而非 `from design.engine import design_engine`，以保留 monkey-patch 能力：
# 在 Pool 创建前替换 engine_mod.design_engine，fork 后所有 worker 均继承新函数。

from rdkit import Chem, DataStructs

import design.engine as engine_mod
from mol_utils.chem import build_fp, calculate_props, safe_smiles
from design.engine import get_murcko_scaffold_smiles, validate_designed_mol


def pair_id_of(target_a, target_b):
    return f"{target_a}__{target_b}"


def make_candidate_entry(item_a, item_b, mol_des, method, parent_pair_similarity, pair_label):
    can_smi = safe_smiles(mol_des)
    mol_des = Chem.MolFromSmiles(can_smi)
    if mol_des is None:
        return None

    props = calculate_props(mol_des)
    is_valid, reason = validate_designed_mol(mol_des, props=props)
    status = "Pass" if is_valid else "Fail"

    des_fp = build_fp(mol_des)
    sim_a = DataStructs.TanimotoSimilarity(des_fp, item_a["FP"])
    sim_b = DataStructs.TanimotoSimilarity(des_fp, item_b["FP"])

    return {
        "Pair_ID": pair_label,
        "Target_A": item_a["Target_ID"],
        "Target_B": item_b["Target_ID"],
        "Parent_A_Idx": item_a["Idx"],
        "Parent_B_Idx": item_b["Idx"],
        "Parent_A_SMILES": item_a["SMILES"],
        "Parent_B_SMILES": item_b["SMILES"],
        "Parent_Pair_Similarity": round(parent_pair_similarity, 4),
        "Design_SMILES": can_smi,
        "Method": method,
        "Filter_Status": status,
        "Filter_Reason": reason,
        "Sim_A": round(sim_a, 4),
        "Sim_B": round(sim_b, 4),
        "Mean_Similarity": round((sim_a + sim_b) / 2.0, 4),
        "Balance_Similarity": round(min(sim_a, sim_b), 4),
        "Murcko_Scaffold": get_murcko_scaffold_smiles(mol_des),
        "SA_Score": props.get("SA_Score", ""),
        "MW": props.get("MW", ""),
        "LogP": props.get("LogP", ""),
        "QED": props.get("QED", ""),
        "HBD": props.get("HBD", ""),
        "HBA": props.get("HBA", ""),
        "TPSA": props.get("TPSA", ""),
        "Lipinski_Violations": props.get("Lipinski_Violations", ""),
        "RotBonds": props.get("RotBonds", ""),
        "HeavyAtoms": props.get("HeavyAtoms", ""),
    }


def process_chunk(args_pack):
    subset_a_data, list_b_data, threshold, meta = args_pack
    target_a, target_b = meta
    pair_label = pair_id_of(target_a, target_b)
    local_results = []
    fps_b = [item["FP"] for item in list_b_data]

    for item_a in subset_a_data:
        fp_a = item_a["FP"]
        mol_a = item_a["Mol"]
        sims = DataStructs.BulkTanimotoSimilarity(fp_a, fps_b)

        for j, parent_sim in enumerate(sims):
            if parent_sim < threshold:
                continue

            item_b = list_b_data[j]
            mol_b = item_b["Mol"]

            strategies = [("MCS", "Scaffold_Merge")]
            if parent_sim < 0.85:
                strategies.append(("Linker", "Fragment_Linker"))

            for strategy_code, _ in strategies:
                # 通过模块引用调用，保留 monkey-patch 能力
                mol_des, note = engine_mod.design_engine(mol_a, mol_b, strategy=strategy_code)
                if mol_des is None:
                    continue

                entry = make_candidate_entry(
                    item_a=item_a,
                    item_b=item_b,
                    mol_des=mol_des,
                    method=note,
                    parent_pair_similarity=parent_sim,
                    pair_label=pair_label,
                )
                if entry is not None:
                    local_results.append(entry)

    return local_results
