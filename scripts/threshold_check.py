import joblib
import pandas as pd

art = joblib.load("models/candidates/candidate.joblib")
pipe = art["pipeline"] if isinstance(art, dict) else art
df = pd.read_csv("data/processed/validation.csv")
x = df.drop(columns=["label"])
order = list(art.get("feature_order", x.columns)) if isinstance(art, dict) else list(x.columns)
is_phish = (df["label"] == 0).astype(int)
probs = pipe.predict_proba(x[order])[:, 1]

print("threshold  recall  false_alarm_rate  precision")
for t in [0.005, 0.05, 0.1, 0.2, 0.3, 0.5]:
    pred = (probs >= t).astype(int)
    tp = int(((pred == 1) & (is_phish == 1)).sum())
    fp = int(((pred == 1) & (is_phish == 0)).sum())
    recall = tp / int((is_phish == 1).sum())
    fpr = fp / int((is_phish == 0).sum())
    precision = tp / max(tp + fp, 1)
    print(f"{t:<10} {recall:.4f}  {fpr:.4f}            {precision:.4f}")