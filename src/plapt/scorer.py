# plapt/scorer.py
# PLAPT 亲和力打分：模型懒加载、批量预测、靶点序列获取。

import io
import os
import sys
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import requests

CUSTOM_DIR = Path(__file__).resolve().parent.parent / "custom"
PLAPT_VENDOR_DIR = CUSTOM_DIR / "plapt_vendor"

NUMERIC_NA = float("nan")

_plapt_runtime = {
    "model": None,
    "state": "uninitialized",
    "reason": "",
}


def _configure_plapt_environment():
    import logging
    os.environ.setdefault("TRANSFORMERS_IGNORE_TORCH_LOAD_VULNERABILITY", "1")
    hf_cache_path = str(PLAPT_VENDOR_DIR / "hf_cache")
    if "HUGGINGFACE_HUB_CACHE" not in os.environ:
        os.environ["HUGGINGFACE_HUB_CACHE"] = hf_cache_path
    # 有本地缓存时强制离线模式，避免 huggingface.co 连接超时重试
    if (PLAPT_VENDOR_DIR / "hf_cache" / "models--Rostlab--prot_bert").is_dir():
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    # 屏蔽 ONNX Runtime C++ 层 Warning（graph initializer 警告）
    import onnxruntime as ort
    ort.set_default_logger_severity(3)  # 3 = ERROR only
    # 屏蔽 huggingface_hub / transformers 的 retry 日志
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    logging.getLogger("transformers").setLevel(logging.ERROR)


def _safe_float(value, default=NUMERIC_NA):
    try:
        return round(float(value), 4)
    except Exception:
        return default


def _numeric_nan_list(length):
    return [NUMERIC_NA] * length


def get_plapt():
    global _plapt_runtime
    if _plapt_runtime["state"] == "uninitialized":
        try:
            _configure_plapt_environment()
            from plapt.plapt import Plapt

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                model = Plapt()
            _plapt_runtime = {
                "model": model,
                "state": "ready",
                "reason": "",
            }
            print("[PLAPT] model loaded")
        except ImportError as exc:
            reason = f"ImportError: {exc}"
            print(f"[PLAPT] model unavailable: {reason}")
            _plapt_runtime = {
                "model": False,
                "state": "model_unavailable",
                "reason": reason,
            }
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            print(f"[PLAPT] model load failed: {reason}")
            _plapt_runtime = {
                "model": False,
                "state": "model_unavailable",
                "reason": reason,
            }
    return _plapt_runtime


def predict_affinity_batch(smiles_list, target_seq, target_name):
    """
    批量预测亲和力。
    返回: (status, reason, [affinity_values])
    """
    if not target_seq:
        return (
            "NotRun_TargetSequenceMissing",
            f"{target_name}_SequenceMissing",
            _numeric_nan_list(len(smiles_list)),
        )

    runtime = get_plapt()
    if runtime["state"] != "ready":
        return (
            "NotRun_ModelUnavailable",
            runtime["reason"] or "PLAPT model unavailable",
            _numeric_nan_list(len(smiles_list)),
        )

    try:
        sequences = [target_seq] * len(smiles_list)
        results = runtime["model"].predict_affinity(sequences, smiles_list)
        values = []
        for result in results:
            if isinstance(result, dict):
                value = result.get(
                    "neg_log10_affinity_M",
                    result.get("affinity", next(iter(result.values()), NUMERIC_NA)),
                )
            else:
                value = result
            values.append(_safe_float(value))
        return "Pass", "Pass", values
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        print(f"[PLAPT] batch prediction failed for {target_name}: {reason}")
        return "NotRun_PredictionError", reason, _numeric_nan_list(len(smiles_list))


def get_target_sequence(uniprot_id, local_fasta_path=None):
    """
    查找靶点蛋白序列。
    优先顺序：本地 FASTA → UniProt REST API
    返回: (sequence_str, source, reason)
    """
    sequence = ""
    source = "Missing"
    reason = "SequenceNotFound"

    if local_fasta_path and os.path.exists(local_fasta_path):
        with open(local_fasta_path, "r", encoding="utf-8", errors="ignore") as handle:
            found = False
            for line in handle:
                if line.startswith(">"):
                    if f"|{uniprot_id}|" in line or line.split()[0].endswith(uniprot_id):
                        found = True
                        continue
                    if found:
                        break
                if found:
                    sequence += line.strip()
        if sequence:
            source = "LocalFASTA"
            reason = "Pass"

    if not sequence and uniprot_id:
        try:
            url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
            resp = requests.get(url, timeout=15)
            if resp.ok:
                sequence = "".join(resp.text.splitlines()[1:])
                source = "UniProt"
                reason = "Pass"
            else:
                reason = f"HTTP_{resp.status_code}"
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            print(f"[UniProt] fetch failed for {uniprot_id}: {reason}")

    return sequence, source, reason


def combine_plapt_status(status_a, reason_a, status_b, reason_b):
    if status_a == "Pass" and status_b == "Pass":
        return "Pass", "Pass"

    reasons = []
    if status_a != "Pass":
        reasons.append(f"Target_A:{reason_a}")
    if status_b != "Pass":
        reasons.append(f"Target_B:{reason_b}")

    statuses = {status_a, status_b}
    if "NotRun_TargetSequenceMissing" in statuses:
        return "NotRun_TargetSequenceMissing", "; ".join(reasons)
    if "NotRun_ModelUnavailable" in statuses:
        return "NotRun_ModelUnavailable", "; ".join(reasons)
    return "NotRun_PredictionError", "; ".join(reasons)


def combine_affinity_metrics(score_1, score_2):
    import pandas as pd
    balance = []
    diff = []
    for a, b in zip(score_1, score_2):
        if pd.isna(a) or pd.isna(b):
            balance.append(NUMERIC_NA)
            diff.append(NUMERIC_NA)
        else:
            balance.append(round(min(float(a), float(b)), 4))
            diff.append(round(abs(float(a) - float(b)), 4))
    return balance, diff


def run_affinity_scoring(pass_df, target_meta_a, target_meta_b):
    """
    对候选分子执行 PLAPT 亲和力打分，返回带有 Score_1/Score_2/Affinity_Balance/Affinity_Diff 列的 DataFrame。
    """
    if pass_df.empty:
        return pass_df

    smiles_list = pass_df["Design_SMILES"].tolist()
    status_a, reason_a, score_1 = predict_affinity_batch(
        smiles_list,
        target_meta_a["sequence"],
        target_meta_a["id"],
    )
    status_b, reason_b, score_2 = predict_affinity_batch(
        smiles_list,
        target_meta_b["sequence"],
        target_meta_b["id"],
    )
    plapt_status, plapt_reason = combine_plapt_status(status_a, reason_a, status_b, reason_b)
    affinity_balance, affinity_diff = combine_affinity_metrics(score_1, score_2)

    out = pass_df.copy()
    out["PLAPT_Status"] = plapt_status
    out["PLAPT_Reason"] = plapt_reason
    out["Score_1"] = score_1
    out["Score_2"] = score_2
    out["Affinity_Balance"] = affinity_balance
    out["Affinity_Diff"] = affinity_diff
    return out
