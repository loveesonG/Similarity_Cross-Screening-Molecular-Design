# main.py
# 多靶点分子设计与评价统一入口。
# 子命令：
#   design   — 双靶点完整 pipeline（相似性交叉筛选 → 分子设计 → ADMET → PLAPT → Pareto）
#   evaluate — 独立评价模块（ADMET + PLAPT + Pareto，无生成步骤，支持 single/double）

import argparse
import logging
import multiprocessing
import os
import sys
import warnings
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

# 屏蔽第三方库噪音（torch FutureWarning、CUDA UserWarning）
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, message=".*CUDA initialization.*")

# chemprop 的 "Loading pretrained parameter" 通过 print 输出（无 logger 时），
# 无法通过 logging 级别控制；在 admet/evaluator.py 中通过 redirect_stdout 屏蔽。
logging.getLogger("chemprop").setLevel(logging.ERROR)

# sys.path 初始化：
#   - src/                  → 项目封装层（plapt.scorer、admet.evaluator 等）
#   - src/custom/admet_vendor → admet_ai 包所在目录
# 注意：src/custom 本身不加入顶层路径，避免命名冲突
_CUSTOM_DIR = Path(__file__).resolve().parent / "src" / "custom"
_SRC_DIR = Path(__file__).resolve().parent / "src"
for _p in [_CUSTOM_DIR / "admet_vendor", _SRC_DIR]:
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# 屏蔽 RDKit C++ 层噪音（non-ring aromatic / Can't kekulize / Pre-condition Violation）
# fork 后 worker 进程继承此设置
RDLogger.DisableLog("rdApp.*")


def _check_required_dependencies():
    """启动时检查 ADMET / PLAPT 所需包，任何缺失立即打印诊断信息并终止程序。"""
    script_dir = Path(__file__).resolve().parent
    custom_dir = script_dir / "src" / "custom"
    _admet_path = custom_dir / "admet_vendor"
    if _admet_path.exists() and str(_admet_path) not in sys.path:
        sys.path.insert(0, str(_admet_path))
    os.environ.setdefault("TRANSFORMERS_IGNORE_TORCH_LOAD_VULNERABILITY", "1")

    checks = [
        ("chemfunc",     "import chemfunc",                 "ADMET (admet_ai 内部依赖)"),
        ("admet_ai",     "from admet_ai import ADMETModel", "ADMET 模型"),
        ("transformers", "import transformers",             "PLAPT / HuggingFace"),
        ("plapt.plapt",  "from plapt.plapt import Plapt",   "PLAPT 模型"),
    ]

    missing = []
    for name, stmt, desc in checks:
        try:
            exec(stmt, {})  # noqa: S102
        except ImportError as exc:
            missing.append((name, desc, str(exc)))

    if missing:
        lines = [
            "",
            "*** 依赖检查失败，程序终止 ***",
            "以下必需包在当前环境中缺失：",
            "",
        ]
        for name, desc, err in missing:
            lines.append(f"  ✗  {name:<22} ({desc})")
            lines.append(f"       {err}")
        lines += [
            "",
            "修复建议：",
            "  conda activate mol-desg",
            "  pip install chemfunc transformers",
            "  # 或参考 environment.yml 重建环境",
            "",
        ]
        print("\n".join(lines), file=sys.stderr)
        sys.exit(1)

    print("[INIT] Dependency check passed.")


# ── 共用模块 ─────────────────────────────────────────────────────────────────
from configs.params import (
    CLUSTER_SIMILARITY_THRESHOLD,
    HANDOFF_SIZE,
    PARETO_TOP_N,
    REPRESENTATIVES_PER_CLUSTER,
)
from plapt.scorer import get_target_sequence


def _build_target_meta(label, uniprot_id, fasta_path):
    """构建 target_meta dict，包含 id / sequence / sequence_source。"""
    seq, source, reason = get_target_sequence(
        uniprot_id=uniprot_id,
        local_fasta_path=fasta_path if fasta_path else None,
    )
    uid = uniprot_id or label or "Unknown"
    print(f"[PLAPT] Target {label} ({uid}): source={source}, reason={reason}, len={len(seq) if seq else 0}")
    return {"id": label or uniprot_id or "Unknown", "sequence": seq}


# ── design 子命令 ─────────────────────────────────────────────────────────────

def _add_design_args(subparser):
    subparser.add_argument(
        "--input-files", nargs=2, required=True,
        metavar=("FILE_A", "FILE_B"),
        help="两个输入 CSV/TSV 文件路径（靶点 A 和靶点 B）",
    )
    subparser.add_argument(
        "--out-file", required=True,
        help="输出 CSV 路径（同目录下自动生成 5 个衍生文件）",
    )
    subparser.add_argument(
        "--threshold", type=float, default=0.4,
        help="Tanimoto 相似度筛选阈值（默认 0.4）",
    )
    subparser.add_argument(
        "--workers", type=int, default=0,
        help="进程数（0 = CPU 核心数，默认 0）",
    )
    subparser.add_argument(
        "--pareto-top-n", type=int, default=PARETO_TOP_N,
        help=f"Pareto 池大小（默认 {PARETO_TOP_N}）",
    )
    subparser.add_argument(
        "--cluster-similarity", type=float, default=CLUSTER_SIMILARITY_THRESHOLD,
        help=f"Butina 聚类相似度阈值（默认 {CLUSTER_SIMILARITY_THRESHOLD}）",
    )
    subparser.add_argument(
        "--reps-per-cluster", type=int, default=REPRESENTATIVES_PER_CLUSTER,
        help=f"每簇代表数（默认 {REPRESENTATIVES_PER_CLUSTER}）",
    )
    subparser.add_argument(
        "--handoff-size", type=int, default=HANDOFF_SIZE,
        help=f"最终交付分子数上限（默认 {HANDOFF_SIZE}）",
    )
    subparser.add_argument("--uniprot-a", default="", help="靶点 A 的 UniProt ID")
    subparser.add_argument("--uniprot-b", default="", help="靶点 B 的 UniProt ID")
    subparser.add_argument("--fasta-a", default="", help="本地 FASTA 文件路径（靶点 A）")
    subparser.add_argument("--fasta-b", default="", help="本地 FASTA 文件路径（靶点 B）")
    subparser.add_argument("--target-a-label", default="", help="靶点 A 显示名称（留空则从输入文件自动推断）")
    subparser.add_argument("--target-b-label", default="", help="靶点 B 显示名称（留空则从输入文件自动推断）")


def _run_design(args):
    from tqdm import tqdm
    from generation.candidates import process_chunk
    from pipeline_io.input_loader import prepare_dual_input_pool
    from postprocess.output import (
        analyze_pair_results,
        build_delivery_wide_table,
        build_output_paths,
    )

    _check_required_dependencies()

    n_workers = args.workers if args.workers > 0 else multiprocessing.cpu_count()

    from configs.params import (
        MIN_MOL_WEIGHT, MAX_MOL_WEIGHT, MIN_HEAVY_ATOMS,
        MIN_ROTATABLE_BONDS, MAX_ROTATABLE_BONDS, SA_SCORE_CUTOFF, QED_CUTOFF,
    )
    print(f"[*] Multi-Target Design | Workers: {n_workers}")
    print(f"[*] Input A: {args.input_files[0]}")
    print(f"[*] Input B: {args.input_files[1]}")
    print(f"[*] Tanimoto threshold: >= {args.threshold}")
    print(
        f"[*] Hard filters: MW=[{MIN_MOL_WEIGHT},{MAX_MOL_WEIGHT}], "
        f"HeavyAtoms>={MIN_HEAVY_ATOMS}, RotBonds=[{MIN_ROTATABLE_BONDS},{MAX_ROTATABLE_BONDS}], "
        f"SA<={SA_SCORE_CUTOFF}, QED>={QED_CUTOFF}"
    )
    print(
        f"[*] Post-processing: ParetoTopN={args.pareto_top_n}, "
        f"ClusterSimilarity={args.cluster_similarity}, "
        f"RepsPerCluster={args.reps_per_cluster}, HandoffSize={args.handoff_size}"
    )

    # 解析靶点序列
    target_a_label = args.target_a_label or args.uniprot_a or "Target_A"
    target_b_label = args.target_b_label or args.uniprot_b or "Target_B"
    target_meta_a = _build_target_meta(target_a_label, args.uniprot_a, args.fasta_a)
    target_meta_b = _build_target_meta(target_b_label, args.uniprot_b, args.fasta_b)

    # 加载输入
    data_pool, pool_stats = prepare_dual_input_pool(args.input_files)
    if not data_pool:
        print("[*] No valid pairs found. Exiting.")
        sys.exit(0)

    print(
        f"[*] Target A={pool_stats['target_a']} | valid={pool_stats['valid_a']} | "
        f"dropped={pool_stats['drop_a']} | smiles_col={pool_stats['smiles_col_a']}"
    )
    print(
        f"[*] Target B={pool_stats['target_b']} | valid={pool_stats['valid_b']} | "
        f"dropped={pool_stats['drop_b']} | smiles_col={pool_stats['smiles_col_b']}"
    )

    # 构建任务列表
    (target_a_label, items_a), (target_b_label, items_b) = list(data_pool.items())
    pair_label = f"{target_a_label}__{target_b_label}"
    chunk_size = max(1, len(items_a) // n_workers)
    tasks = [
        (items_a[i : i + chunk_size], items_b, args.threshold, (target_a_label, target_b_label))
        for i in range(0, len(items_a), chunk_size)
    ]
    total_tasks = len(tasks)

    print(f"\n>>> Pair: {pair_label} | nA={len(items_a)} vs nB={len(items_b)}")

    # 多进程生成候选
    all_results = []
    with multiprocessing.Pool(processes=n_workers) as pool:
        for chunk_results in tqdm(
            pool.imap_unordered(process_chunk, tasks),
            total=total_tasks,
            desc=f"Generate {pair_label}",
        ):
            all_results.extend(chunk_results)

    if not all_results:
        print("   [*] No candidates generated.")
        sys.exit(0)

    raw_df = pd.DataFrame(all_results)

    # 输出路径
    out_paths = build_output_paths(args.out_file)
    Path(out_paths["handoff"]).parent.mkdir(parents=True, exist_ok=True)

    # 逐 Pair 后处理
    all_candidates_list = []
    clustered_list = []
    handoff_list = []
    summary_list = []

    for pair_id, pair_df in raw_df.groupby("Pair_ID"):
        all_w, clustered, handoff, summary = analyze_pair_results(
            pair_df=pair_df.reset_index(drop=True),
            pareto_top_n=args.pareto_top_n,
            cluster_similarity=args.cluster_similarity,
            reps_per_cluster=args.reps_per_cluster,
            handoff_size=args.handoff_size,
            target_meta_a=target_meta_a,
            target_meta_b=target_meta_b,
        )
        all_candidates_list.append(all_w)
        if not clustered.empty:
            clustered_list.append(clustered)
        if not handoff.empty:
            handoff_list.append(handoff)
        summary_list.append(summary)

        print(
            f"   [*] Generated={summary['Generated_Total']} | "
            f"Unique={summary['Unique_After_Dedup']} | "
            f"Pass={summary['HardFilter_Pass']} | "
            f"ADMET_Pass={summary['ADMET_Pass']} | "
            f"PLAPT_Run={summary['PLAPT_Run']} | "
            f"ParetoPool={summary['Pareto_Pool_Size']} | "
            f"Clusters={summary['Clusters']} | "
            f"Handoff={summary['Handoff_Selected']}"
        )

    # 合并输出
    all_candidates_df = pd.concat(all_candidates_list, ignore_index=True) if all_candidates_list else pd.DataFrame()
    clustered_df = pd.concat(clustered_list, ignore_index=True) if clustered_list else pd.DataFrame()
    handoff_df = pd.concat(handoff_list, ignore_index=True) if handoff_list else pd.DataFrame()
    summary_df = pd.DataFrame(summary_list)

    # 写出 CSV
    wide_df = build_delivery_wide_table(handoff_df)
    wide_df.to_csv(out_paths["wide_table"], index=False)
    all_candidates_df.to_csv(out_paths["all_candidates"], index=False)
    clustered_df.to_csv(out_paths["pareto_pool"], index=False)
    handoff_df.to_csv(out_paths["handoff"], index=False)
    summary_df.to_csv(out_paths["pair_summary"], index=False)

    total_pass = 0 if all_candidates_df.empty else int(
        (all_candidates_df.get("Final_Status", pd.Series()) == "Pass").sum()
    )
    print(f"\n[SUCCESS] Pipeline complete.")
    print(f"  Final Pass (Chem+ADMET+PLAPT): {total_pass}")
    print(f"  Handoff candidates: {len(handoff_df)}")
    print(f"  Output: {out_paths['handoff']}")


# ── evaluate 子命令 ───────────────────────────────────────────────────────────

def _add_evaluate_args(subparser):
    subparser.add_argument("--input-file", required=True, help="输入 CSV 文件（必须含 Design_SMILES 列）")
    subparser.add_argument(
        "--mode", required=True, choices=["single", "double"],
        help="评价模式：single（单靶）或 double（双靶）",
    )
    subparser.add_argument("--out-file", required=True, help="输出 CSV 路径（自动生成 5 个衍生文件）")
    subparser.add_argument("--pareto-top-n", type=int, default=PARETO_TOP_N)
    subparser.add_argument("--cluster-similarity", type=float, default=CLUSTER_SIMILARITY_THRESHOLD)
    subparser.add_argument("--reps-per-cluster", type=int, default=REPRESENTATIVES_PER_CLUSTER)
    subparser.add_argument("--handoff-size", type=int, default=HANDOFF_SIZE)
    subparser.add_argument("--uniprot-a", default="", help="靶点 A 的 UniProt ID")
    subparser.add_argument("--uniprot-b", default="", help="靶点 B 的 UniProt ID（double 模式必填）")
    subparser.add_argument("--fasta-a", default="", help="本地 FASTA 文件路径（靶点 A）")
    subparser.add_argument("--fasta-b", default="", help="本地 FASTA 文件路径（靶点 B）")
    subparser.add_argument("--target-a-label", default="", help="靶点 A 显示名称")
    subparser.add_argument("--target-b-label", default="", help="靶点 B 显示名称")
    subparser.add_argument(
        "--smiles-col", default="Design_SMILES",
        help="输入文件中 SMILES 列的列名（默认 Design_SMILES）",
    )


def _run_evaluate(args):
    from postprocess.evaluator import (
        build_delivery_wide_table_single,
        evaluate_molecules,
    )
    from postprocess.output import build_delivery_wide_table, build_output_paths

    # 验证双靶必要参数
    if args.mode == "double" and not (args.uniprot_b or args.fasta_b):
        print("[ERROR] double 模式需要 --uniprot-b 或 --fasta-b", file=sys.stderr)
        sys.exit(1)

    # 读取输入文件
    input_path = Path(args.input_file)
    if not input_path.exists():
        print(f"[ERROR] 输入文件不存在: {input_path}", file=sys.stderr)
        sys.exit(1)

    sep = "\t" if input_path.suffix.lower() in (".tsv", ".txt") else ","
    df = pd.read_csv(input_path, sep=sep, low_memory=False)
    print(f"[eval] 读取 {len(df)} 行，来自 {input_path.name}")

    # 统一 SMILES 列名为 Design_SMILES
    if args.smiles_col != "Design_SMILES" and args.smiles_col in df.columns:
        df = df.rename(columns={args.smiles_col: "Design_SMILES"})
    if "Design_SMILES" not in df.columns:
        print(f"[ERROR] 找不到 SMILES 列（指定列名：{args.smiles_col}）", file=sys.stderr)
        sys.exit(1)

    # 丢弃 SMILES 为空的行
    df = df[df["Design_SMILES"].notna() & (df["Design_SMILES"].str.strip() != "")].reset_index(drop=True)
    print(f"[eval] 有效 SMILES 行数：{len(df)}")

    if df.empty:
        print("[eval] 无有效输入，退出。")
        sys.exit(0)

    # 构建靶点 meta
    label_a = args.target_a_label or args.uniprot_a or "Target_A"
    label_b = args.target_b_label or args.uniprot_b or "Target_B"
    target_meta_a = _build_target_meta(label_a, args.uniprot_a, args.fasta_a)
    target_meta_b = _build_target_meta(label_b, args.uniprot_b, args.fasta_b) if args.mode == "double" else None

    # 执行评价
    print(f"[eval] 开始评价（模式：{args.mode}）…")
    all_df, clustered_df, handoff_df, summary = evaluate_molecules(
        df=df,
        mode=args.mode,
        target_meta_a=target_meta_a,
        target_meta_b=target_meta_b,
        pareto_top_n=args.pareto_top_n,
        cluster_similarity=args.cluster_similarity,
        reps_per_cluster=args.reps_per_cluster,
        handoff_size=args.handoff_size,
    )

    print("[eval] 评价完成。汇总：")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    # 构建输出路径并写出
    out_paths = build_output_paths(args.out_file)
    Path(out_paths["handoff"]).parent.mkdir(parents=True, exist_ok=True)

    # wide table：single 用精简列，double 用完整列
    if args.mode == "single":
        wide_df = build_delivery_wide_table_single(handoff_df)
    else:
        wide_df = build_delivery_wide_table(handoff_df)

    wide_df.to_csv(out_paths["wide_table"], index=False)
    print(f"[eval] Wide table → {out_paths['wide_table']} ({len(wide_df)} rows)")

    if not all_df.empty:
        all_df.to_csv(out_paths["all_candidates"], index=False)
        print(f"[eval] All candidates → {out_paths['all_candidates']} ({len(all_df)} rows)")

    if not clustered_df.empty:
        clustered_df.to_csv(out_paths["pareto_pool"], index=False)
        print(f"[eval] Pareto pool → {out_paths['pareto_pool']} ({len(clustered_df)} rows)")

    if not handoff_df.empty:
        handoff_df.to_csv(out_paths["handoff"], index=False)
        print(f"[eval] Handoff → {out_paths['handoff']} ({len(handoff_df)} rows)")

    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(out_paths["pair_summary"], index=False)
    print(f"[eval] Summary → {out_paths['pair_summary']}")
    print("[eval] Done.")


# ── 入口 ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="MASH 多靶点分子设计与评价"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    design_parser = subparsers.add_parser("design", help="双靶点完整设计 pipeline")
    _add_design_args(design_parser)

    eval_parser = subparsers.add_parser("evaluate", help="独立评价模块（ADMET + PLAPT + Pareto）")
    _add_evaluate_args(eval_parser)

    args = parser.parse_args()
    if args.command == "design":
        _run_design(args)
    elif args.command == "evaluate":
        _run_evaluate(args)


if __name__ == "__main__":
    main()
