# Real Data Adapter

The real-data adapter is designed to be honest about missing fields. It standardizes and validates inputs, then reports whether the data supports strict supervised training, weak candidate alignment, or visualization only.

## Expected Raw Layout

```text
data/raw/
  images/
  ais.csv
  detections.csv
  labels.csv
```

Run:

```bash
python scripts/13_build_realdata_manifest.py --raw-dir data/raw --out-dir data/processed
```

## AIS Standardization

Common aliases are normalized:

- `MMSI` or `mmsi` -> `mmsi`
- `Lon`, `longitude` -> `lon`
- `Lat`, `latitude` -> `lat`
- `SOG` -> `speed`
- `COG` -> `course`
- `Heading` -> `heading`

## Candidate Alignment

When labels are incomplete, candidate pairs are built from MMSI, time difference, and spatial distance. Candidate pairs are written to `data/processed/real_candidate_pairs.csv`.

## Limitation

Candidate pairs are not supervised labels. A course report should state that such records support inspection or weak alignment only unless image identity, timestamp, and correction target fields are supplied.
