# GeoAISNet Course Report Code

GitHub upload notes: see `docs/github_upload_checklist.md`.

对应课程：《高级机器学习理论》

本项目是课程报告配套的可复现实验工程，主题是 **AIS 船舶轨迹辅助海洋遥感影像地理定位校正**。工程实现 GeoAISNet 思路：AIS 清洗与时间对齐、遥感旋转检测框与 AIS 点的 Cauchy 隶属函数模糊匹配、轻量检测特征模块、多模态深度回归、基准对比、鲁棒性实验、消融实验、不确定性估计和课程提交审计。

它不是线上生产系统，也不声称 synthetic demo 结果等同真实海域实验结论。

## 方法总览

```mermaid
flowchart LR
  A[AIS CSV] --> B[清洗/标准化/Kalman 平滑]
  C[遥感 patch + OBB 检测框] --> D[检测几何特征]
  B --> E[时间对齐]
  D --> E
  E --> F[Cauchy 模糊匹配]
  F --> G[samples.csv]
  G --> H[图像 CNN + CBAM/depthwise]
  G --> I[AIS/几何 MLP]
  H --> J[concat/add 融合]
  I --> J
  J --> K[预测 dx, dy]
  K --> L[表格/图像/报告/审计]
```

## 工程结构

```text
GeoAISNet_CourseReport_Code/
├── configs/                  # quick/default/ablation 配置
├── data/                     # demo、raw、processed 数据
├── docs/                     # 架构、schema、实验协议和提交清单
├── outputs/                  # 表格、图像、日志、checkpoint 和报告
├── scripts/                  # 分步骤脚本与扩展实验脚本
├── src/
│   ├── data/                 # 数据生成、AIS 预处理、坐标与 Dataset
│   ├── matching/             # Cauchy 模糊匹配
│   ├── models/               # GeoAISNet、baseline、CBAM、depthwise
│   ├── training/             # loss、trainer、evaluator
│   ├── uncertainty/          # MC Dropout、BNN head、输入扰动
│   ├── experiments/          # 多种子、交叉验证、搜索、聚合
│   ├── analysis/             # 误差分解、残差诊断、鲁棒性和失败案例
│   ├── realdata/             # 真实数据 schema、manifest 和候选配准对
│   ├── evaluation/           # 扩展指标、CI、统计检验、排名、LaTeX 表
│   ├── visualization/        # 扩展 matplotlib 图像
│   ├── validation/           # 配置/数据/输出/提交审计
│   └── cli/                  # 统一 CLI
└── tests/                    # pytest 测试
```

## 环境配置

```bash
conda create -n geoaisnet python=3.10 -y
conda activate geoaisnet
pip install -r requirements.txt
```

所有脚本支持 CPU；当 PyTorch 检测到 GPU 时，`device: auto` 会自动使用 GPU。

## 一键 Quick

```bash
python run_all.py --quick
```

该命令保持原始 8 阶段流程：生成 demo 数据、预处理、训练 GeoAISNet、baseline、消融、不确定性、报告资产和 quick 检查。

## 一键 Extended

```bash
python run_all.py --quick --extended
```

extended 会在 quick 后追加：

- 多随机种子稳定性；
- environment 分层交叉验证；
- 小型超参数搜索；
- 误差分析和扩展图像；
- 提交审计；
- 代码清单。

quick extended 仍然以 CPU 可运行为目标，训练轮数和搜索组合数都做了限制。

## 完整运行

```bash
python run_all.py --config configs/default.yaml
```

## 分步骤运行

```bash
python scripts/00_generate_demo_data.py --config configs/quick.yaml
python scripts/01_preprocess_data.py --config configs/quick.yaml
python scripts/02_train_geoaisnet.py --config configs/quick.yaml
python scripts/03_run_baselines.py --config configs/quick.yaml
python scripts/04_run_ablation.py --config configs/quick.yaml
python scripts/05_run_uncertainty.py --config configs/quick.yaml
python scripts/06_make_report_assets.py --config configs/quick.yaml
python scripts/08_run_multiseed.py --config configs/quick.yaml --quick
python scripts/09_run_cross_validation.py --config configs/quick.yaml --quick
python scripts/10_run_hyperparameter_sweep.py --config configs/quick.yaml --quick
python scripts/11_analyze_errors.py --config configs/quick.yaml
python scripts/12_validate_submission.py --config configs/quick.yaml
python scripts/14_generate_code_inventory.py
```

## CLI 运行

```bash
python -m src.cli.geoaisnet_cli generate-data --config configs/quick.yaml
python -m src.cli.geoaisnet_cli preprocess --config configs/quick.yaml
python -m src.cli.geoaisnet_cli train --config configs/quick.yaml
python -m src.cli.geoaisnet_cli baselines --config configs/quick.yaml
python -m src.cli.geoaisnet_cli ablation --config configs/quick.yaml
python -m src.cli.geoaisnet_cli uncertainty --config configs/quick.yaml
python -m src.cli.geoaisnet_cli analyze-errors --config configs/quick.yaml
python -m src.cli.geoaisnet_cli audit --config configs/quick.yaml
python -m src.cli.geoaisnet_cli all --quick
python -m src.cli.geoaisnet_cli all --quick --extended
```

## 输出说明

- 表格：`outputs/tables/`
- 图像：`outputs/figures/`
- 训练日志：`outputs/logs/`
- 模型权重：`outputs/checkpoints/best_geoaisnet.pt`
- 报告摘要：`outputs/course_report_results.md`
- 扩展摘要：`outputs/course_report_results_extended.md`
- 提交审计：`outputs/submission_audit_report.md`
- 代码清单：`outputs/code_inventory.md`
- LaTeX 表：`outputs/report_latex_tables/`

## Synthetic Demo Dataset

如果没有真实遥感图像和 AIS 数据，`scripts/00_generate_demo_data.py` 会自动生成可运行的 synthetic demo dataset：

- `data/demo/images/*.png`
- `data/demo/ais.csv`
- `data/demo/detections.csv`
- `data/demo/labels.csv`
- `data/demo/meta.json`

每条样本包括 `image_patch`、旋转检测框 `cx, cy, w, h, theta`、AIS 信息、原始遥感位置、真实偏移 `true_dx, true_dy`、校正位置和环境标签 `calm_sea / bad_weather / night / dense_traffic`。图像中使用旋转矩形模拟船体，bad_weather 会加入噪声和模糊，night 会降低亮度，dense_traffic 会生成相邻船舶干扰。

## 真实数据接入

推荐真实数据目录：

```text
data/raw/
├── images/
├── ais.csv
├── detections.csv
└── labels.csv
```

生成真实数据 manifest：

```bash
python scripts/13_build_realdata_manifest.py --raw-dir data/raw --out-dir data/processed
```

标准 AIS 字段会被归一到：

```text
mmsi,timestamp,lon,lat,ais_x,ais_y,speed,course,heading
```

如果只有 `MMSI,Lon,Lat,a,b,c,d` 这类标定表，工程不会把它伪装成严格监督真值，而是生成候选配准对，便于人工核验或补充 `image_id/timestamp/true_dx/true_dy` 后进入监督训练。

## 实验表格说明

常用表格包括：

- `table_5_2_environment_metrics.csv`：不同环境误差；
- `table_5_3_method_comparison.csv`：原始方法对比；
- `table_baselines_extended.csv`：扩展 classical baseline；
- `table_5_4_detector_ablation.csv`：检测模块消融；
- `table_5_4_geoaisnet_ablation.csv`：GeoAISNet 框架消融；
- `table_uncertainty.csv`：不确定性估计；
- `multiseed_metrics.csv`：多随机种子稳定性；
- `cross_validation_metrics.csv`：分层交叉验证；
- `hyperparameter_sweep.csv`：小型超参数搜索；
- `model_ranking.csv`：综合排名。

## 图像说明

常用图像包括 training curve、method comparison、environment RMSE、correction vectors、uncertainty calibration、feature sensitivity、failure cases、AIS cleaning trajectory、fuzzy matching heatmap、error vector field 和 prediction-vs-target。

## 测试

```bash
pytest -q
```

## 与课程报告章节对应关系

- 数据构建与预处理：`src/data/`、`src/realdata/`、`docs/data_schema.md`
- 模糊匹配：`src/matching/fuzzy_match.py`
- 模型结构：`src/models/geoaisnet.py`、`src/models/cbam.py`、`src/models/depthwise.py`
- 训练与损失：`src/training/`
- 对比实验：`scripts/03_run_baselines.py`
- 消融实验：`scripts/04_run_ablation.py`
- 不确定性：`scripts/05_run_uncertainty.py`
- 扩展误差分析：`src/analysis/`
- 可复现性和提交检查：`src/validation/`、`docs/reproducibility_checklist.md`

## 常见问题

**没有真实数据能运行吗？**  
可以。quick 流程会生成 synthetic demo dataset。

**detector_stub 是完整 YOLOv8-OBB 吗？**  
不是。它是课程实验中的轻量旋转框特征模块。若要接入真实 YOLOv8-OBB，应先生成符合 schema 的 `detections.csv`。

**真实数据字段不完整怎么办？**  
使用 `scripts/13_build_realdata_manifest.py` 检查。字段不足时只生成候选配准对，不生成伪监督标签。

**extended 太慢怎么办？**  
quick extended 已限制 epoch 和组合数。如果仍慢，可单独运行需要的扩展脚本。

## 程序提交说明

- 上传整个 `GeoAISNet_CourseReport_Code` 文件夹。
- 报告中填写仓库或网盘链接。
- 保留 `data/demo` 作为测试输入样例。
- 在报告中写明 quick 命令、环境配置、测试命令和 synthetic demo 局限性。

报告中程序下载链接可填写：

```text
程序下载链接：<GitHub 或网盘 URL>
```

## 最终提交包与自检日志

最终课程提交包为：

```text
GeoAISNet_CourseReport_Code_final.zip
```

压缩包 SHA256 校验值记录在：

```text
outputs/final_package_sha256.txt
```

最终自检日志位于：

```text
outputs/final_logs/
```

包含以下命令输出：

- `run_quick.log`：`python run_all.py --quick`
- `run_extended.log`：`python run_all.py --quick --extended`
- `pytest.log`：`pytest -q`
- `submission_audit.log`：`python scripts/12_validate_submission.py --config configs/quick.yaml`
- `code_inventory.log`：`python scripts/14_generate_code_inventory.py`

最终提交 manifest 位于：

```text
outputs/final_submission_manifest.csv
```

这些文件用于证明程序可运行、测试可通过、输出产物齐全，上传 GitHub 或网盘时应一并保留。

## 局限性声明

- 当前 quick demo 使用 synthetic dataset，主要用于可运行和可复现实验检查。
- `detector_stub.py` 不是完整 YOLOv8-OBB 检测器。
- 真实数据如果缺少 `image_id/timestamp/true_dx/true_dy`，只能生成候选配准对。
- 报告中应如实说明数据来源、字段完整性和实验边界。
