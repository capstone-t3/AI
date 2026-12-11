
import numpy as np
import pandas as pd

from scipy.signal import welch
from scipy.stats import entropy

HR_QUALITY_THRESHOLD = 0.7
ACC_FS = 32
HR_FS = 1
WINDOW_SEC = 10


def extract_acc_extended(acc_window, fs=32):

    xyz = acc_window[["x", "y", "z"]].to_numpy(
        dtype=float
    )

    mag = np.linalg.norm(xyz, axis=1)
    centered = mag - mag.mean()

    # 움직임 강도
    dynamic_rms = np.sqrt(np.mean(centered ** 2))

    # 주파수 분석
    freqs, psd = welch(
        centered,
        fs=fs,
        nperseg=min(len(centered), 256)
    )

    mask = (freqs >= 0.5) & (freqs <= 8)

    f = freqs[mask]
    p = psd[mask]

    if len(p) > 1 and p.sum() > 0:

        dominant_frequency = f[np.argmax(p)]

        normalized_psd = p / p.sum()

        spectral_entropy = (
            entropy(normalized_psd) / np.log(len(p))
        )

        peak_power_ratio = p.max() / p.sum()

    else:

        dominant_frequency = 0.0
        spectral_entropy = 0.0
        peak_power_ratio = 0.0

    # 자기상관 기반 반복성 분석
    acf = np.correlate(
        centered,
        centered,
        mode="full"
    )[len(centered) - 1:]

    if acf[0] > 0:

        acf = acf / acf[0]

        min_lag = int(fs * 0.25)
        max_lag = min(int(fs * 2), len(acf))

        autocorr_peak = (
            np.max(acf[min_lag:max_lag])
            if max_lag > min_lag else 0.0
        )

    else:

        autocorr_peak = 0.0

    return {
        "acc_mean": np.mean(mag),
        "acc_std": np.std(mag, ddof=1),
        "acc_max": np.max(mag),

        "acc_dynamic_rms": dynamic_rms,
        "acc_dominant_freq": dominant_frequency,
        "acc_spectral_entropy": spectral_entropy,
        "acc_peak_power_ratio": peak_power_ratio,
        "acc_autocorr_peak": autocorr_peak
    }


def extract_signal_features(
    window, signal, fs, window_sec=10
):

    values = window[signal].to_numpy(dtype=float)
    times = window["timestamp"].to_numpy(dtype=float)

    valid = np.isfinite(values)

    if signal == "hr":
        valid &= values > 0
    else:
        valid &= values >= 0

    values = values[valid]
    times = times[valid]

    # 유효 데이터 비율
    quality = min(
        len(values) / (fs * window_sec),
        1.0
    )

    # HR 품질 기준 70% 유지
    usable = (
        len(values) >= 2
        and (
            signal != "hr"
            or quality >= HR_QUALITY_THRESHOLD
        )
    )

    if usable:

        mean = np.mean(values)
        std = np.std(values)

        slope = np.polyfit(
            times - times[0],
            values,
            1
        )[0]

    else:

        mean = np.nan
        std = np.nan
        slope = np.nan

    return {
        f"{signal}_mean": mean,
        f"{signal}_std": std,
        f"{signal}_slope": slope,
        f"{signal}_quality": quality
    }




def extract_exercise_windows(acc, hr, start_sec):

    windows = []

    for i in range(6):

        start = start_sec + i * WINDOW_SEC
        end = start + WINDOW_SEC

        acc_window = acc.loc[
            (acc["timestamp"] >= start)
            & (acc["timestamp"] < end)
        ].sort_values("timestamp")

        hr_window = hr.loc[
            (hr["timestamp"] >= start)
            & (hr["timestamp"] < end)
        ].sort_values("timestamp")

        # ACC는 32Hz로 전처리된 데이터 사용
        if len(acc_window) != ACC_FS * WINDOW_SEC:
            return None

        if not np.isfinite(
            acc_window[["x", "y", "z"]]
            .to_numpy(dtype=float)
        ).all():
            return None

        acc_features = extract_acc_extended(
            acc_window,
            fs=ACC_FS
        )

        hr_features = extract_signal_features(
            hr_window,
            signal="hr",
            fs=HR_FS,
            window_sec=WINDOW_SEC
        )

        windows.append({
            **acc_features,
            **hr_features
        })

    return windows
