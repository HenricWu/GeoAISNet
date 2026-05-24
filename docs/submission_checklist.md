# Submission Checklist

## Code

- Include `src`, `scripts`, `configs`, `tests`, `requirements.txt`, and README.
- Keep `data/demo` or provide instructions to regenerate it.

## Running Process

- Required quick command: `python run_all.py --quick`.
- Optional extended command: `python run_all.py --quick --extended`.
- Tests: `pytest -q`.

## Outputs

- Tables: `outputs/tables`.
- Figures: `outputs/figures`.
- Summary: `outputs/course_report_results.md`.
- Extended summary: `outputs/course_report_results_extended.md`.

## Report Honesty

- State that the quick demo uses synthetic data.
- State that `detector_stub.py` is a lightweight rotated-box feature module, not a complete YOLOv8-OBB detector.
- State that real data without image identity or timestamp can only produce candidate pairs.

## Upload

- Upload the whole `GeoAISNet_CourseReport_Code` directory to GitHub or shared storage.
- Include the quick command and environment instructions in the course report.
