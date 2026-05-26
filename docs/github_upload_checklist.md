# GitHub Upload Checklist

Use `GeoAISNet_CourseReport_Code` as the repository root. Do not upload the parent `C:\GeoAISNet` directory because it contains duplicate extracted folders and large zip archives.

## Files Prepared

- `README.md`: project overview, setup, run commands, data notes, and limitations.
- `.gitignore`: excludes generated outputs, raw/processed data, checkpoints, archives, caches, local environments, and secrets.
- `.gitattributes`: normalizes line endings and marks binary artifacts.
- `.github/workflows/ci.yml`: installs dependencies and runs `pytest` on GitHub Actions.
- `requirements.txt`, `environment.yml`, `pyproject.toml`: environment and package metadata.
- `docs/`: architecture, schemas, protocols, reproducibility, and submission notes.
- `tests/`: pytest checks for the runnable experiment pipeline.

## Before Upload

Run these commands from `GeoAISNet_CourseReport_Code`:

```bash
git status --short
git ls-files | wc -l
git ls-files | grep -E "(outputs/|data/raw/|data/processed/|\\.zip$|\\.pt$|\\.pth$|\\.ckpt$)" || true
python -m pytest -q
```

Expected:

- `git status --short` only shows intentional changes.
- The grep command prints nothing, unless you deliberately decide to version a small sample artifact.
- Tests pass in the Python environment with dependencies installed.

## Create GitHub Repository

```bash
git remote add origin https://github.com/<your-user-or-org>/<repo-name>.git
git push -u origin main
```

If a remote already exists, update it with:

```bash
git remote set-url origin https://github.com/<your-user-or-org>/<repo-name>.git
git push -u origin main
```

## Release Notes

- Keep `data/demo/` if you want the quick demo to be runnable immediately after clone.
- Keep real datasets, generated reports, trained checkpoints, and final zip packages outside Git. Use GitHub Releases, cloud storage, or Git LFS only if those artifacts must be distributed.
- No open-source license has been selected in this cleanup. Add a `LICENSE` file before publishing publicly if you want to grant reuse rights.
