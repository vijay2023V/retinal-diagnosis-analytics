import kagglehub
import pandas as pd
import numpy as np
import os

path = kagglehub.dataset_download("andrewmvd/ocular-disease-recognition-odir5k")
print("Path to dataset files:", path)

# find full_df.csv since it can be nested
csv_path = None
for root, dirs, files in os.walk(path):
    for f in files:
        if f.lower() == "full_df.csv":
            csv_path = os.path.join(root, f)
            break
if csv_path is None:
    raise FileNotFoundError("full_df.csv not found under downloaded dataset path.")

df = pd.read_csv(csv_path)
print(f"Loaded {len(df)} rows, columns: {list(df.columns)}")

label_cols = ["N", "D", "G", "C", "A", "H", "M", "O"]
label_names = {
    "N": "Normal", "D": "Diabetes", "G": "Glaucoma", "C": "Cataract",
    "A": "AMD", "H": "Hypertension", "M": "Myopia", "O": "Other"
}

df = df.dropna(subset=["Patient Age"]).copy()
df["Patient Age"] = df["Patient Age"].astype(int)
df["Patient Sex"] = df["Patient Sex"].str.strip().str.title()

bins = [0, 20, 40, 60, 80, 120]
band_labels = ["0-20", "21-40", "41-60", "61-80", "81+"]
df["Age Band"] = pd.cut(df["Patient Age"], bins=bins, labels=band_labels, right=True)

diag_by_age = df.groupby("Age Band")[label_cols].sum().rename(columns=label_names)
diag_by_age_pct = diag_by_age.div(diag_by_age.sum(axis=1), axis=0).round(3) * 100
print("\n--- Diagnosis counts by age band ---")
print(diag_by_age)

df["Num_Diagnoses"] = df[label_cols].sum(axis=1)
comorbid_df = df[df["Num_Diagnoses"] >= 2]
print(f"\nPatients with 2+ diagnoses: {len(comorbid_df)} ({len(comorbid_df)/len(df)*100:.1f}%)")

label_matrix = df[label_cols].values
cooccurrence = pd.DataFrame(
    label_matrix.T @ label_matrix,
    index=[label_names[c] for c in label_cols],
    columns=[label_names[c] for c in label_cols]
)
print("\n--- Co-occurrence matrix ---")
print(cooccurrence)

pairs = []
diseases_only = [c for c in label_cols if c != "N"]
for i, a in enumerate(diseases_only):
    for b in diseases_only[i+1:]:
        count = int(((df[a] == 1) & (df[b] == 1)).sum())
        if count > 0:
            pairs.append((label_names[a], label_names[b], count))
pairs_df = pd.DataFrame(pairs, columns=["Disease A", "Disease B", "Co-occurring Patients"])
pairs_df = pairs_df.sort_values("Co-occurring Patients", ascending=False).reset_index(drop=True)
print("\n--- Top comorbid pairs ---")
print(pairs_df.head(10))

desc_stats = df["Patient Age"].describe()
print("\n--- Age descriptive stats ---")
print(desc_stats)

sex_split = df["Patient Sex"].value_counts(normalize=True).round(3) * 100
print("\n--- Sex split (%) ---")
print(sex_split)

disease_prevalence = df[label_cols].sum().rename(index=label_names).sort_values(ascending=False)
disease_prevalence_pct = (disease_prevalence / len(df) * 100).round(2)
print("\n--- Disease prevalence (%) ---")
print(disease_prevalence_pct)

# export csvs for Power BI
out_dir = "/kaggle/working" if os.path.exists("/kaggle/working") else "."

patient_level = df[["ID", "Patient Age", "Patient Sex", "Age Band", "Num_Diagnoses"] + label_cols].copy()
patient_level = patient_level.rename(columns=label_names)
patient_level.to_csv(os.path.join(out_dir, "odir5k_patient_level.csv"), index=False)

diag_by_age_long = diag_by_age.reset_index().melt(
    id_vars="Age Band", var_name="Diagnosis", value_name="Count"
)
diag_by_age_long.to_csv(os.path.join(out_dir, "odir5k_diagnosis_by_age.csv"), index=False)

pairs_df.to_csv(os.path.join(out_dir, "odir5k_comorbid_pairs.csv"), index=False)

print(f"\nExported 3 CSVs to {out_dir}")
