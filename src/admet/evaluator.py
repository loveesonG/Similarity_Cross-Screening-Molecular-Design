# admet/evaluator.py
# ADMET 模型懒加载、评估、硬红线过滤。
# 依赖：src/custom/admet_vendor/（admet_ai 本地安装）

import argparse
import importlib.util
import io
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import QED, rdMolDescriptors

NUMERIC_NA = float("nan")

CUSTOM_DIR = Path(__file__).resolve().parent.parent / "custom"
ADMET_VENDOR_DIR = CUSTOM_DIR / "admet_vendor"

_admet_runtime = {
    "model": None,
    "state": "uninitialized",
    "reason": "",
}


def _ensure_admet_import_path():
    if ADMET_VENDOR_DIR.exists() and str(ADMET_VENDOR_DIR) not in sys.path:
        sys.path.insert(0, str(ADMET_VENDOR_DIR))


def _safe_float(value, default=NUMERIC_NA):
    try:
        return round(float(value), 4)
    except Exception:
        return default


def _admet_default_props():
    return {
        "HIA": NUMERIC_NA,
        "QED": NUMERIC_NA,
        "hERG": NUMERIC_NA,
        "AMES": NUMERIC_NA,
        "DILI": NUMERIC_NA,
        "BBB": NUMERIC_NA,
        "Fsp3": NUMERIC_NA,
    }


def get_admet_model():
    """懒加载 ADMET 模型（全局单例）。"""
    global _admet_runtime
    if _admet_runtime["state"] == "uninitialized":
        try:
            _ensure_admet_import_path()
            import numpy
            import torch

            if hasattr(torch.serialization, "add_safe_globals"):
                torch.serialization.add_safe_globals(
                    [
                        argparse.Namespace,
                        numpy.core.multiarray._reconstruct,
                        numpy.ndarray,
                        numpy.dtype,
                    ]
                )

            from admet_ai import ADMETModel

            # 屏蔽 chemprop 模型加载时的 "Loading pretrained parameter" 打印
            with redirect_stdout(io.StringIO()):
                model = ADMETModel()

            _admet_runtime = {
                "model": model,
                "state": "ready",
                "reason": "",
            }
            print("[ADMET] model loaded")
        except ImportError as exc:
            reason = f"ImportError: {exc}"
            print(f"[ADMET] model unavailable: {reason}")
            _admet_runtime = {"model": False, "state": "model_unavailable", "reason": reason}
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            print(f"[ADMET] model load failed: {reason}")
            _admet_runtime = {"model": False, "state": "model_unavailable", "reason": reason}
    return _admet_runtime


def evaluate_admet(smiles):
    """
    对单个 SMILES 执行 ADMET 评估。
    硬红线：AMES / hERG / DILI / BBB_Penetration > 0.5 → Fail。
    返回 (status, reason, props)。
    """
    runtime = get_admet_model()
    base_props = _admet_default_props()

    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        try:
            base_props["QED"] = round(float(QED.qed(mol)), 4)
        except Exception:
            pass
        try:
            base_props["Fsp3"] = round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 4)
        except Exception:
            pass

    if runtime["state"] != "ready":
        return "NotRun_ModelUnavailable", runtime["reason"] or "ADMET model unavailable", base_props

    try:
        pred = runtime["model"].predict(smiles=smiles)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        print(f"[ADMET] prediction failed for one molecule: {reason}")
        return "NotRun_PredictionError", reason, base_props

    reasons = []
    if float(pred.get("AMES", 0.0)) > 0.5:
        reasons.append("AMES_Toxic")
    if float(pred.get("hERG", 0.0)) > 0.5:
        reasons.append("hERG_Risk")
    if float(pred.get("DILI", 0.0)) > 0.5:
        reasons.append("DILI_Risk")
    if float(pred.get("BBB_Martini", pred.get("BBB_Penetration", 0.0))) > 0.5:
        reasons.append("BBB_Penetration")

    props = {
        "HIA":  _safe_float(pred.get("HIA_Hou", NUMERIC_NA)),
        "QED":  _safe_float(pred.get("QED", base_props["QED"]), default=base_props["QED"]),
        "hERG": _safe_float(pred.get("hERG", NUMERIC_NA)),
        "AMES": _safe_float(pred.get("AMES", NUMERIC_NA)),
        "DILI": _safe_float(pred.get("DILI", NUMERIC_NA)),
        "BBB":  _safe_float(pred.get("BBB_Martini", pred.get("BBB_Penetration", NUMERIC_NA))),
        "Fsp3": _safe_float(pred.get("Fsp3", base_props["Fsp3"]), default=base_props["Fsp3"]),
    }

    if reasons:
        return "Fail", ",".join(reasons), props
    return "Pass", "Pass", props


def run_admet_filter(pass_df):
    """对 pass_df 中所有分子批量执行 ADMET 评估，返回含 ADMET 列的新 DataFrame。"""
    if pass_df.empty:
        return pass_df

    smiles_list = pass_df["Design_SMILES"].tolist()
    hia_vals, qed_vals, herg_vals, ames_vals, dili_vals, bbb_vals, fsp3_vals = (
        [], [], [], [], [], [], [],
    )
    statuses, reasons = [], []

    for smi in smiles_list:
        status, reason, props = evaluate_admet(smi)
        statuses.append(status)
        reasons.append(reason)
        hia_vals.append(props.get("HIA", NUMERIC_NA))
        qed_vals.append(props.get("QED", NUMERIC_NA))
        herg_vals.append(props.get("hERG", NUMERIC_NA))
        ames_vals.append(props.get("AMES", NUMERIC_NA))
        dili_vals.append(props.get("DILI", NUMERIC_NA))
        bbb_vals.append(props.get("BBB", NUMERIC_NA))
        fsp3_vals.append(props.get("Fsp3", NUMERIC_NA))

    out = pass_df.copy()
    out["ADMET_Status"] = statuses
    out["ADMET_Reason"] = reasons
    out["HIA"] = hia_vals
    out["ADMET_QED"] = qed_vals
    out["hERG_prob"] = herg_vals
    out["AMES_prob"] = ames_vals
    out["DILI_prob"] = dili_vals
    out["BBB_prob"] = bbb_vals
    out["Fsp3"] = fsp3_vals
    return out
