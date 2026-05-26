# GeoAISNet: AIS-Guided Remote-Sensing Geolocation Correction

定位：海洋遥感影像与 AIS 轨迹多源融合的地理定位校正工程基线。

本项目是面向 **AIS 船舶轨迹辅助海洋遥感影像地理定位校正** 的工程化实验框架。工程实现 GeoAISNet 思路，覆盖 AIS 清洗与时间对齐、遥感旋转检测框与 AIS 点的 Cauchy 隶属函数模糊匹配、轻量检测特征模块、多模态深度回归、基准对比、鲁棒性实验、消融实验、不确定性估计和自动化质量审计。

仓库提供开箱即用的 synthetic demo 数据流、标准化 real-data schema、统一 CLI、可复现实验脚本、pytest 测试和 GitHub Actions 配置，可直接作为遥感-AIS 多源融合定位校正任务的工程基线，用于快速验证算法链路、替换真实数据、扩展检测器和开展模型迭代。

## 工程能力概览

GeoAISNet 按完整算法工程链路组织代码，不只包含模型定义，还覆盖数据、匹配、训练、评估、分析、可视化和质量审计等环节。

| 工程层级 | 已实现能力 |
| --- | --- |
| 数据接入 | synthetic demo 生成、真实 AIS 标准化、遥感图像 patch 导入、real-data manifest 构建 |
| 数据治理 | AIS 清洗、时间对齐、坐标投影、标定表扩展、候选配准对生成、schema 校验 |
| 目标关联 | 基于 Cauchy 隶属函数的检测框-AIS 模糊匹配，支持位置、航向和速度联合评分 |
| 模型体系 | GeoAISNet 多模态回归网络、AIS-only、Image-only、SimpleFusion、仿射/多项式等 baseline |
| 训练评估 | 统一 Trainer/Evaluator、可配置损失函数、CPU/GPU 自动选择、checkpoint 管理 |
| 实验管理 | quick/default/ablation 配置、多随机种子、分层交叉验证、小型超参搜索、结果聚合 |
| 误差分析 | 环境分组指标、残差诊断、误差分解、鲁棒性切片、失败案例挖掘、特征敏感性分析 |
| 不确定性 | MC Dropout、Bayesian head、Input Perturbation Propagation 三类估计链路 |
| 可视化资产 | 训练曲线、方法对比、环境误差、校正向量、模糊匹配热力图、预测-目标散点图 |
| 工程质量 | 统一 CLI、一键流水线、pytest 测试、配置/数据/输出审计、GitHub Actions CI |

## 项目规模

当前仓库按可维护工程结构拆分，核心实现分布在多个独立模块中：

| 目录 | 规模与用途 |
| --- | --- |
| `src/` | 82 个已跟踪源代码文件，覆盖 data、matching、models、training、uncertainty、experiments、analysis、evaluation、visualization、validation、realdata、cli |
| `scripts/` | 18 个分步骤脚本，覆盖数据生成、预处理、训练、baseline、消融、不确定性、扩展实验、真实数据 manifest 和代码清单 |
| `tests/` | 14 个测试模块、22 个 pytest 用例，覆盖模型前向、数据流水线、配置校验、输出校验、真实数据 schema 和质量审计 |
| `docs/` | 7 份工程文档，覆盖架构、数据 schema、实验协议、真实数据接入、可复现性和 GitHub 上传检查 |
| `run_all.py` | 一键编排 quick 与 extended 两条流水线，适合本地复现和 CI 验证 |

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
  K --> L[指标/图像/运行摘要/质量审计]
```

## 工程结构

```text
GeoAISNet/
├── configs/                  # quick/default/ablation 配置
├── data/                     # demo、raw、processed 数据
├── docs/                     # 架构、schema、实验协议和交付清单
├── outputs/                  # 表格、图像、日志、checkpoint 和分析摘要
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
│   ├── validation/           # 配置/数据/输出/质量审计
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

该命令保持 8 阶段工程流水线：生成 demo 数据、预处理、训练 GeoAISNet、baseline、消融、不确定性、分析资产和 quick 检查。

## 一键 Extended

```bash
python run_all.py --quick --extended
```

extended 会在 quick 后追加：

- 多随机种子稳定性；
- environment 分层交叉验证；
- 小型超参数搜索；
- 误差分析和扩展图像；
- 质量审计；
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
- 运行摘要：`outputs/course_report_results.md`
- 扩展摘要：`outputs/course_report_results_extended.md`
- 质量审计：`outputs/submission_audit_report.md`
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

## 核心模块索引

- 数据构建与预处理：`src/data/`、`src/realdata/`、`docs/data_schema.md`
- 模糊匹配：`src/matching/fuzzy_match.py`
- 模型结构：`src/models/geoaisnet.py`、`src/models/cbam.py`、`src/models/depthwise.py`
- 训练与损失：`src/training/`
- 对比实验：`scripts/03_run_baselines.py`
- 消融实验：`scripts/04_run_ablation.py`
- 不确定性：`scripts/05_run_uncertainty.py`
- 扩展误差分析：`src/analysis/`
- 可复现性和质量检查：`src/validation/`、`docs/reproducibility_checklist.md`

## 常见问题

**没有真实数据能运行吗？**  
可以。quick 流程会生成 synthetic demo dataset。

**detector_stub 的工程定位是什么？**
它是内置轻量旋转框几何特征模块，用于在无外部检测器依赖时完成端到端流程验证。工程接入时可将 YOLOv8-OBB 或其他遥感目标检测器的输出转换为符合 schema 的 `detections.csv`，再复用后续匹配、训练和评估流水线。

**真实数据字段不完整怎么办？**  
使用 `scripts/13_build_realdata_manifest.py` 检查。字段不足时只生成候选配准对，不生成伪监督标签。

**extended 太慢怎么办？**  
quick extended 已限制 epoch 和组合数。如果仍慢，可单独运行需要的扩展脚本。

## GitHub 发布说明

- 以当前目录作为仓库根目录发布，GitHub 仓库名建议使用 `GeoAISNet`。
- 项目说明或交付文档中填写 GitHub 仓库链接。
- 保留 `data/demo` 作为测试输入样例。
- 在交付文档中写明 quick 命令、环境配置、测试命令和 synthetic demo 的数据构建方式与验证范围。

交付文档中的程序链接可填写：

```text
程序下载链接：<GitHub 或网盘 URL>
```

## 发布包与自检日志

可选发布归档为：

```text
GeoAISNet_release.zip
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

最终发布 manifest 位于：

```text
outputs/final_submission_manifest.csv
```

这些文件用于证明程序可运行、测试可通过、输出产物齐全，上传 GitHub 或网盘时应一并保留。

## 工程适配说明

- quick demo 提供可复现的 synthetic dataset，适合用于环境检查、流程验证、模型调试和基准复现实验。
- `detector_stub.py` 提供轻量旋转框几何特征能力；接入工程检测器时，推荐将 YOLOv8-OBB、Rotated R-CNN 或其他 OBB 检测器输出统一转换为 `detections.csv`。
- 真实数据接入需要满足 `image_id/timestamp/true_dx/true_dy` 等监督字段；字段不完整时，系统会生成候选配准对，便于人工复核或补充标签后进入训练流程。
- 面向真实项目部署时，建议固定数据 schema、保留审计日志，并结合目标海域、传感器分辨率和 AIS 采样频率重新运行 quick/extended 评估。
