import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_csv("wesad_features_with_hrv.csv")
df = df.dropna()  # 혹시 모를 NaN 행 제거

feature_sets = {
    "ACC only": ["acc_mean", "acc_std", "acc_max"],
    "ACC+EDA": ["acc_mean", "acc_std", "acc_max", "eda_mean", "eda_std", "eda_slope"],
    "ACC+EDA+HR": ["acc_mean", "acc_std", "acc_max", "eda_mean", "eda_std", "eda_slope", "hr_mean", "hr_std"],
    "ACC+EDA+HR+HRV": ["acc_mean", "acc_std", "acc_max", "eda_mean", "eda_std", "eda_slope", "hr_mean", "hr_std", "rmssd"],
}

subjects = df["subject"].unique()
summary = []

for set_name, cols in feature_sets.items():
    accs, f1s = [], []
    for test_subject in subjects:
        train_df = df[df["subject"] != test_subject]
        test_df = df[df["subject"] == test_subject]
        if len(test_df) == 0:
            continue

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(train_df[cols], train_df["label"])
        y_pred = model.predict(test_df[cols])

        accs.append(accuracy_score(test_df["label"], y_pred))
        f1s.append(f1_score(test_df["label"], y_pred, pos_label=2))

    summary.append({
        "feature_set": set_name,
        "avg_accuracy": np.mean(accs),
        "avg_f1": np.mean(f1s),
    })
    print(f"[{set_name}] accuracy={np.mean(accs):.3f}, f1={np.mean(f1s):.3f}")

summary_df = pd.DataFrame(summary)
summary_df.to_csv("feature_comparison_results.csv", index=False)
print("\n저장 완료: feature_comparison_results.csv")