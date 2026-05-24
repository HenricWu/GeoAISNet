# Experiment Protocol

## Quick Pipeline

`python run_all.py --quick` is the required smoke-test path. It uses a small synthetic dataset and short training schedule so the project can be checked on CPU.

## Baselines

The baseline protocol uses the same structured features for each classical model: normalized AIS features plus normalized detection and fuzzy matching features. The extended baseline table includes fixed offsets, affine and polynomial regression, ridge/lasso, robust regressors, tree ensembles, SVR, and KNN.

## Ablations

Detector-feature ablation toggles direction conditioning, depthwise convolution, and CBAM. GeoAISNet framework ablation toggles fusion type, FC depth, and LayerNorm.

## Uncertainty

The base uncertainty script compares MC Dropout, a Bayesian head, and input perturbation. The extended calibration analysis computes bucketed reliability from available prediction and match-quality signals.

## Multi-Seed Stability

The multi-seed runner trains the same quick configuration under seeds 2024, 2025, and 2026. Quick mode uses two epochs per seed.

## Cross-Validation

The cross-validation runner uses environment-stratified folds. Quick mode uses three folds and a light structured correction baseline so the check remains CPU-friendly.

## Hyperparameter Sweep

The sweep searches learning rate, dropout, fusion mode, CBAM, depthwise convolution, and FC depth. Quick mode is capped to six configurations.
