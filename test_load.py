"""
WESAD 전처리: 손목 ACC·EDA·BVP -> 60초 윈도우 피처 (stress=2 / amusement=3)

출력
  wesad_features_with_hrv.csv : 피처 9개 + subject + label  (기존과 같은 열 구성 -> exp1 그대로 사용 가능)
  wesad_window_meta.csv       : 같은 행 순서의 진단 정보 (윈도우 번호, 라벨 순도, 유효 박동 비율)
                                -> 피처가 아니므로 별도 파일로 저장 (5번 한계 분석에서 사용)

변경점 (이전 버전 대비)
  - BVP 피크를 그대로 쓰지 않고, 생리적으로 불가능한 박동 간격(IBI)을 걸러낸 뒤 HR/HRV 계산
  - 유효 박동이 70% 미만인 윈도우는 HR/HRV를 NaN 처리 (신뢰할 수 없는 값을 쓰지 않기 위해)
"""
import os
import pickle

import neurokit2 as nk
import numpy as np
import pandas as pd

SUBJECTS = [f"S{i}" for i in [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]]
DATA_DIR = "."

acc_fs = 32
eda_fs = 4
bvp_fs = 64
label_fs = 700
window_size_sec = 60

window_size_acc = acc_fs * window_size_sec
window_size_eda = eda_fs * window_size_sec
window_size_bvp = bvp_fs * window_size_sec

TARGET_LABELS = [2, 3]

# BVP 품질 기준
IBI_MIN_MS = 300        # 200 bpm
IBI_MAX_MS = 1500       # 40 bpm
IBI_JUMP = 0.3          # 윈도우 중앙값에서 30% 넘게 벗어난 간격은 오검출로 간주
MIN_VALID_RATIO = 0.7   # 유효 박동 비율이 이보다 낮으면 윈도우의 HR/HRV를 버림
MIN_BEATS = 10


def get_window_label(window_idx, window_size_sec, label_fs, labels):
    """윈도우 구간의 다수결 라벨과 그 라벨이 차지하는 비율(순도)을 반환"""
    start_idx = int(window_idx * window_size_sec * label_fs)
    end_idx = int((window_idx + 1) * window_size_sec * label_fs)
    window_labels = labels[start_idx:end_idx]
    if len(window_labels) == 0:
        return -1, 0.0
    vals, counts = np.unique(window_labels, return_counts=True)
    k = np.argmax(counts)
    return vals[k], counts[k] / len(window_labels)


def detect_peaks(bvp_win, fs):
    sig = nk.ppg_clean(bvp_win.flatten(), sampling_rate=fs)
    try:
        _, info = nk.ppg_peaks(sig, sampling_rate=fs, correct_artifacts=True)
    except TypeError:   # 구버전 neurokit2에는 correct_artifacts 옵션이 없음
        _, info = nk.ppg_peaks(sig, sampling_rate=fs)
    return np.asarray(info["PPG_Peaks"])


def extract_hrv_features(bvp_win, fs):
    """BVP 한 윈도우 -> HR 평균/표준편차, RMSSD, 유효 박동 비율"""
    empty = {"hr_mean": np.nan, "hr_std": np.nan, "rmssd": np.nan}
    try:
        peaks = detect_peaks(bvp_win, fs)
        if len(peaks) < MIN_BEATS + 1:
            return empty, 0.0

        ibi = np.diff(peaks) / fs * 1000                      # 박동 간격 (ms)
        ok = (ibi > IBI_MIN_MS) & (ibi < IBI_MAX_MS)          # 생리적 범위 밖 제거
        if ok.sum() < MIN_BEATS:
            return empty, ok.mean()

        med = np.median(ibi[ok])
        ok &= np.abs(ibi - med) < IBI_JUMP * med              # 갑자기 튀는 간격 제거
        ratio = ok.mean()
        if ratio < MIN_VALID_RATIO or ok.sum() < MIN_BEATS:
            return empty, ratio

        hr = 60000 / ibi[ok]
        pair = ok[1:] & ok[:-1]                               # 연속한 두 간격이 모두 유효할 때만
        sd = np.diff(ibi)[pair]
        rmssd = np.sqrt(np.mean(sd ** 2)) if len(sd) >= MIN_BEATS else np.nan
        return {"hr_mean": hr.mean(), "hr_std": hr.std(), "rmssd": rmssd}, ratio
    except Exception:
        return empty, 0.0


def extract_acc_eda_features(acc_win, eda_win):
    acc_mag = np.sqrt(np.sum(acc_win ** 2, axis=1))
    eda_flat = eda_win.flatten()
    return {
        "acc_mean": np.mean(acc_mag),
        "acc_std": np.std(acc_mag),
        "acc_max": np.max(acc_mag),
        "eda_mean": np.mean(eda_flat),
        "eda_std": np.std(eda_flat),
        "eda_slope": np.polyfit(np.arange(len(eda_flat)), eda_flat, 1)[0],
    }


def process_subject(subject_id):
    file_path = os.path.join(DATA_DIR, subject_id, f"{subject_id}.pkl")
    with open(file_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")

    acc_data = data["signal"]["wrist"]["ACC"]
    eda_data = data["signal"]["wrist"]["EDA"]
    bvp_data = data["signal"]["wrist"]["BVP"]
    labels = data["label"]

    num_windows = len(acc_data) // window_size_acc

    rows, metas = [], []
    for i in range(num_windows):
        label, purity = get_window_label(i, window_size_sec, label_fs, labels)
        if label not in TARGET_LABELS:
            continue

        acc_win = acc_data[i * window_size_acc:(i + 1) * window_size_acc]
        eda_win = eda_data[i * window_size_eda:(i + 1) * window_size_eda]
        bvp_win = bvp_data[i * window_size_bvp:(i + 1) * window_size_bvp]

        feat = extract_acc_eda_features(acc_win, eda_win)
        hrv, ratio = extract_hrv_features(bvp_win, bvp_fs)
        feat.update(hrv)
        feat["subject"] = subject_id
        feat["label"] = int(label)
        rows.append(feat)
        metas.append({"subject": subject_id, "window_idx": i, "label": int(label),
                      "label_purity": purity, "ibi_valid_ratio": ratio})

    n_bad = sum(np.isnan(r["hr_mean"]) for r in rows)
    print(f"{subject_id} 완료 — {len(rows)}개 윈도우 (BVP 품질 미달 {n_bad}개)")
    return rows, metas


if __name__ == "__main__":
    all_rows, all_meta = [], []
    for s in SUBJECTS:
        r, m = process_subject(s)
        all_rows.extend(r)
        all_meta.extend(m)

    cols = ["acc_mean", "acc_std", "acc_max", "eda_mean", "eda_std", "eda_slope",
            "hr_mean", "hr_std", "rmssd", "subject", "label"]
    df = pd.DataFrame(all_rows)[cols]
    meta = pd.DataFrame(all_meta)

    print("\n최종 데이터 크기:", df.shape)
    print("라벨 분포:", df["label"].value_counts().to_dict())
    print("\n결측 개수:\n", df.isna().sum()[["hr_mean", "hr_std", "rmssd"]])

    print("\n=== BVP 피처 확인 (정상 범위: hr_mean 50~120, rmssd 대략 20~150ms) ===")
    print(df[["hr_mean", "hr_std", "rmssd"]].describe().round(1))
    print("\n참가자별 BVP 품질 미달 비율:")
    print(df.groupby("subject")["hr_mean"].apply(lambda x: x.isna().mean()).round(2).to_string())

    df.to_csv("wesad_features_with_hrv.csv", index=False)
    meta.to_csv("wesad_window_meta.csv", index=False)
    print("\n저장 완료: wesad_features_with_hrv.csv, wesad_window_meta.csv")