# Architecture

GeoAISNet_CourseReport_Code is a reproducible course-report experiment project for AIS-guided marine remote-sensing geolocation correction. It is not a deployed production system. The main design goal is to keep a runnable quick pipeline while exposing the data, model, evaluation, and reporting steps in separate modules.

```mermaid
flowchart LR
  A[Synthetic or real AIS] --> B[AIS cleaning and standardization]
  C[Remote-sensing patches and rotated boxes] --> D[Detection feature table]
  B --> E[Temporal alignment]
  D --> E
  E --> F[Cauchy fuzzy matching]
  F --> G[Processed samples.csv]
  G --> H[GeoAISNet image branch]
  G --> I[AIS and geometry branch]
  H --> J[Fusion head]
  I --> J
  J --> K[dx/dy correction]
  K --> L[Metrics, analysis, figures, report tables]
```

## Data Flow

The quick workflow generates a synthetic dataset under `data/demo`. The preprocessing step writes `data/processed/samples.csv`, which contains image paths, AIS features, detection features, fuzzy-match scores, split labels, and ground-truth correction offsets.

Real data can be scanned through the real-data adapter. If strict labels are missing, the adapter writes candidate alignment pairs instead of pretending that supervised training labels exist.

## Model Flow

`GeoAISNet` contains:

- an image CNN branch with optional depthwise separable convolution and CBAM attention;
- an AIS/detection MLP branch;
- a configurable fusion head using concat or add fusion;
- a two-dimensional correction output `dx, dy`.

## Experiment Flow

The default `run_all.py --quick` path executes the original course pipeline. The optional `--extended` path adds multi-seed stability, stratified cross-validation, hyperparameter sweep, error analysis, validation audit, and code inventory.
