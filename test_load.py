import pickle
import numpy as np
import os
import pandas as pd

SUBJECTS = [f"S{i}" for i in [2,3,4,5,6,7,8,9,10,11,13,14,15,16,17]]
DATA_DIR = "."  

acc_fs = 32
eda_fs = 4
label_fs = 700
window_size_sec = 60
window_size_acc = acc_fs * window_size_sec
window_size_eda = eda_fs * window_size_sec

def get_window_label(window_idx, window_size_sec, label_fs, labels):
    start_idx = int(window_idx * window_size_sec * label_fs)
    end_idx = int((window_idx + 1) * window_size_sec * label_fs)
    window_labels = labels[start_idx:end_idx]
    if len(window_labels) == 0:
        return -1
    vals, counts = np.unique(window_labels, return_counts=True)
    return vals[np.argmax(counts)]

def process_subject(subject_id):
    file_path = os.path.join(DATA_DIR, subject_id, f"{subject_id}.pkl")
    with open(file_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")

    acc_data = data["signal"]["wrist"]["ACC"]
    eda_data = data["signal"]["wrist"]["EDA"]
    labels = data["label"]

    num_windows = len(acc_data) // window_size_acc

    acc_windows, eda_windows, window_labels = [], [], []
    for i in range(num_windows):
        acc_win = acc_data[i*window_size_acc:(i+1)*window_size_acc]
        eda_win = eda_data[i*window_size_eda:(i+1)*window_size_eda]
        label = get_window_label(i, window_size_sec, label_fs, labels)
        acc_windows.append(acc_win)
        eda_windows.append(eda_win)
        window_labels.append(label)

    window_labels = np.array(window_labels)
    target_labels = [1]
    valid_idx = [i for i, l in enumerate(window_labels) if l in target_labels]

    return {
        "subject": subject_id,
        "acc_windows": [acc_windows[i] for i in valid_idx],
        "eda_windows": [eda_windows[i] for i in valid_idx],
        "labels": window_labels[valid_idx],
        "window_indices": valid_idx
    }

all_data = [process_subject(s) for s in SUBJECTS]

total_stress = sum(np.sum(d["labels"] == 2) for d in all_data)
total_amuse = sum(np.sum(d["labels"] == 3) for d in all_data)
print(f"전체 피험자 합산 — stress: {total_stress}개, amusement: {total_amuse}개")

def extract_features(acc_win, eda_win):
    acc_mag = np.sqrt(np.sum(acc_win**2, axis=1))
    eda_flat = eda_win.flatten()
    return {
        "acc_mean": np.mean(acc_mag),
        "acc_std": np.std(acc_mag),
        "acc_max": np.max(acc_mag),
        "eda_mean": np.mean(eda_flat),
        "eda_std": np.std(eda_flat),
        "eda_slope": np.polyfit(np.arange(len(eda_flat)), eda_flat, 1)[0],
    }

rows = []
for d in all_data:
    for acc_win, eda_win, label, window_idx in zip(
        d["acc_windows"],
        d["eda_windows"],
        d["labels"],
        d["window_indices"]
    ):
        feat = extract_features(acc_win, eda_win)
        feat["subject"] = d["subject"]
        feat["label"] = label
        feat["start_sec"] = window_idx * window_size_sec
        feat["end_sec"] = (window_idx + 1) * window_size_sec
        rows.append(feat)

df = pd.DataFrame(rows)
print(df.shape)
print(df.head())
print(df["label"].value_counts())

df = pd.DataFrame(rows)
print(df.shape)
print(df.head())
print(df["label"].value_counts())

# 결측치/이상치 체크
print(df.isna().sum())
print(df.describe())

df.to_csv("wesad_baseline_features.csv", index=False)
print("저장 완료:", df.shape)