"""Generate report-ready figures, environment metrics, and Markdown summary."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import add_common_args, ensure_output_dirs, load_config_from_args
from src.utils.io import save_csv
from src.utils.metrics import format_metrics_table, per_environment_metrics
from src.utils.plotting import (
    plot_ablation_detector,
    plot_ablation_geoaisnet,
    plot_correction_vectors,
    plot_environment_rmse,
    plot_method_comparison,
    plot_training_curve,
)


def _read_table(path: Path) -> pd.DataFrame:
    """Read a table if it exists; return an empty dataframe otherwise."""
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _section_from_table(title: str, df: pd.DataFrame) -> str:
    """Return a Markdown section for a dataframe."""
    if df.empty:
        return f"## {title}\n\n未生成该表格。\n"
    return f"## {title}\n\n{format_metrics_table(df)}\n"


def make_report_assets(cfg: dict) -> Path:
    """Create all figures and the course_report_results.md summary."""
    tables_dir = Path(cfg["paths"]["tables"])
    figures_dir = Path(cfg["paths"]["figures"])
    outputs_dir = Path(cfg["paths"]["outputs"])
    pred_path = outputs_dir / "geoaisnet_predictions.csv"
    pred_df = pd.read_csv(pred_path) if pred_path.exists() else pd.DataFrame()
    env_df = pd.DataFrame()
    if not pred_df.empty:
        env_df = per_environment_metrics(pred_df)
        save_csv(env_df, tables_dir / "table_5_2_environment_metrics.csv")
        plot_correction_vectors(pred_df, figures_dir / "correction_vectors.png")
        plot_environment_rmse(env_df, figures_dir / "environment_rmse_bar.png")

    method_df = _read_table(tables_dir / "table_5_3_method_comparison.csv")
    detector_df = _read_table(tables_dir / "table_5_4_detector_ablation.csv")
    geo_df = _read_table(tables_dir / "table_5_4_geoaisnet_ablation.csv")
    unc_df = _read_table(tables_dir / "table_uncertainty.csv")
    train_log = _read_table(Path(cfg["paths"]["logs"]) / "train_log.csv")
    if not method_df.empty:
        plot_method_comparison(method_df, figures_dir / "method_comparison_bar.png")
    if not detector_df.empty:
        plot_ablation_detector(detector_df, figures_dir / "ablation_detector_f1.png")
    if not geo_df.empty:
        plot_ablation_geoaisnet(geo_df, figures_dir / "ablation_geoaisnet_rmse.png")
    if not train_log.empty:
        plot_training_curve(train_log, figures_dir / "training_curve.png")

    report = [
        "# GeoAISNet Course Report Results",
        "",
        "## 工程简介",
        "本工程复现《AIS 数据引导的海洋遥感影像高精度地理定位校正方法》中的 GeoAISNet 思路，用 synthetic demo dataset 完成 AIS 清洗、模糊匹配、多模态回归、基准对比、鲁棒性、消融和不确定性实验。",
        "",
        "## 数据描述",
        f"- 样本数：{cfg['num_samples']}",
        f"- 图像尺寸：{cfg['image_size']} x {cfg['image_size']}",
        "- 字段包括 image_patch、旋转检测框、AIS 点、环境标签、真实偏移 true_dx/true_dy 和校正坐标。",
        "- 环境包括 calm_sea、bad_weather、night、dense_traffic。",
        "",
        "## 软件结构",
        "- `src/data/`：数据生成、AIS 预处理、坐标转换、Dataset。",
        "- `src/matching/`：Cauchy 隶属函数模糊匹配。",
        "- `src/models/`：CBAM、深度可分离卷积、检测特征模块、GeoAISNet、BNN 和基准模型。",
        "- `src/training/`：损失函数、训练器和评价器。",
        "- `src/uncertainty/`：MC Dropout、Bayesian head、Input Perturbation Propagation。",
        "- `scripts/`：完整实验流水线脚本。",
        "",
        "## 运行命令",
        "```bash",
        "python run_all.py --quick",
        "python run_all.py --config configs/default.yaml",
        "pytest tests",
        "```",
        "",
        _section_from_table("表 5-2 不同环境鲁棒性", env_df),
        _section_from_table("表 5-3 方法对比", method_df),
        _section_from_table("表 5-4 检测模块消融", detector_df),
        _section_from_table("表 5-4 GeoAISNet 框架消融", geo_df),
        _section_from_table("不确定性估计", unc_df),
        "## 主要发现",
        "- GeoAISNet 利用图像分支与 AIS/几何属性分支融合，通常比单一仿射、多项式或单模态模型更能适应非线性偏移。",
        "- bad_weather、night 与 dense_traffic 条件下误差通常高于 calm_sea，说明环境扰动会降低定位校正稳定性。",
        "- 方向参数、CBAM 和深度可分离卷积分别增强方向建模、显著区域选择和轻量化特征表达。",
        "- concat 融合、LayerNorm 与较浅 FC 回归头在 quick demo 中提供更稳定的训练和更少参数。",
        "- MC Dropout、BNN 和 IPP 均可给出预测离散度；误差与不确定性相关性越高，越适合报告中的风险解释。",
        "",
        "## 声明",
        "- 当前 demo 使用 synthetic dataset，目的是保证课程代码可运行、可复现。",
        "- 接入真实遥感图像和 AIS 数据时，可替换 `data/raw/`，保持 README 中的字段格式后运行同一流水线。",
        "",
    ]
    report_path = outputs_dir / "course_report_results.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    return report_path


def main() -> None:
    """CLI entry point."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = load_config_from_args(args)
    ensure_output_dirs(cfg)
    path = make_report_assets(cfg)
    print(f"Report assets written. Summary: {path}")


if __name__ == "__main__":
    main()
