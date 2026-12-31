# Imports standard libraries for paths, tables, and TF-IDF.
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Looks for any CSV report file inside datasets/radiology_reports/.
report_files = list(Path("datasets/radiology_reports").rglob("*.csv"))

# Uses your dataset if present, or 4 sample reports so you can test immediately.
if report_files:
    df = pd.read_csv(report_files[0])
    # Picks the first text column automatically.
    text_col = next((c for c in df.columns if "report" in c.lower() or "text" in c.lower()), df.columns[0])
    reports = df[text_col].dropna().astype(str).tolist()[:50]
    print(f"Loaded {len(reports)} reports from {report_files[0]} (column: {text_col})")
else:
    print("No CSV found in datasets/radiology_reports/ yet. Using 4 sample reports to test the pipeline:")
    reports = [
        "Abnormal lesion observed in the frontal lobe with surrounding edema.",
        "No evidence of intracranial mass, tumor, or acute hemorrhage.",
        "Well-defined meningioma in the parietal region without midline shift.",
        "Pituitary adenoma suspected; further clinical correlation recommended."
    ]

# Simple list of medical terms and negation words to flag.
medical_terms = ["tumor", "tumour", "lesion", "mass", "edema", "meningioma", "glioma", "pituitary", "adenoma", "hemorrhage", "frontal", "parietal"]
negation_words = ["no", "not", "without", "absent", "negative"]

# Cleans text lightly (keeps negation words like 'no' and 'not' because they flip the meaning).
cleaned_reports = []
for text in reports:
    cleaned = text.lower().strip()
    cleaned_reports.append(cleaned)

# Converts the radiology reports into TF-IDF numerical features.
vectorizer = TfidfVectorizer(max_features=100)
tfidf_matrix = vectorizer.fit_transform(cleaned_reports)
print(f"TF-IDF matrix shape: {tfidf_matrix.shape} (reports x words)")

# Extracts medical terms and checks for negation in each report.
rows = []
for text in cleaned_reports:
    words = text.replace(".", "").replace(",", "").split()
    found_terms = [t for t in medical_terms if t in text]
    has_negation = any(n in words for n in negation_words)
    rows.append({
        "report": text,
        "found_terms": ", ".join(found_terms) if found_terms else "none",
        "has_negation": has_negation
    })

# Saves the structured NLP output to outputs/nlp_summary.csv.
Path("outputs").mkdir(exist_ok=True)
summary_df = pd.DataFrame(rows)
summary_df.to_csv("outputs/nlp_summary.csv", index=False)

print("\n=== Sample NLP Results ===")
print(summary_df.head(5).to_string(index=False))
print("\nSaved NLP output to outputs/nlp_summary.csv")
