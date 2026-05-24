# Reproducibility Checklist

- Python 3.10 environment is available.
- Dependencies are installed with `pip install -r requirements.txt`.
- `python run_all.py --quick` completes.
- `pytest -q` completes.
- `configs/quick.yaml` and `configs/default.yaml` are included.
- Random seeds are recorded in YAML configs.
- Synthetic demo data is included or can be regenerated.
- Output tables are under `outputs/tables`.
- Output figures are under `outputs/figures`.
- Checkpoints are under `outputs/checkpoints`.
- The report summary is available at `outputs/course_report_results.md`.
- Extended audit can be generated with `python scripts/12_validate_submission.py --config configs/quick.yaml`.
- Code inventory can be generated with `python scripts/14_generate_code_inventory.py`.
