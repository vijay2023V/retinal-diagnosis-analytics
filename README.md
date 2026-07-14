# ODIR-5K Analytics

Tabular analytics on the [ODIR-5K](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k) patient metadata — no image classification, just stats and export for BI tools.

## What it does
- Downloads the dataset via `kagglehub`
- Cleans patient age/sex fields and buckets patients into age bands
- Computes diagnosis frequency by age band
- Builds a disease co-occurrence matrix and finds top comorbid pairs
- Prints descriptive stats (age, sex split, disease prevalence)
- Exports three CSVs for Power BI:
  - `odir5k_patient_level.csv` — one row per patient
  - `odir5k_diagnosis_by_age.csv` — pre-aggregated, long format
  - `odir5k_comorbid_pairs.csv` — comorbidity pairs, sorted by frequency

## Usage
Run in a Kaggle or Colab notebook (or locally with Kaggle API access):

```bash
python odir5k_analytics.py
```

## Requirements
- pandas
- numpy
- kagglehub

## Power BI files & screenshots
The Power BI report file and dashboard screenshots live on the [`assets`](https://github.com/vijay2023V/retinal-diagnosis-analytics/tree/assets) branch (kept off `main` to keep this branch lightweight).
