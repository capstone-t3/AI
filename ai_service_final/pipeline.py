import math
import os
import numpy as np
import pandas as pd
from deployment_final.exercise_features import extract_acc_extended, extract_signal_features

from stages import integrated_model_updated as im
from stages.detector_store import DetectorStore
from stages.stress import StressModel, make_baseline

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("STRESS_MODEL", os.path.join(HERE, "models", "final_model.joblib"))
RECORD_TH = float(os.environ.get("STRESS_RECORD_TH", 0.4))
ALERT_TH = float(os.environ.get("STRESS_ALERT_TH", 0.8))
MIN_BASELINE_WINDOWS = int(os.environ.get("MIN_BASELINE_WINDOWS", 5))

_stress = StressModel(MODEL_PATH)
store = DetectorStore()


def _to_b_window(w):
    """서버 요청 윈도우 -> 친구 코드가 기대하는 dict"""
    hr = w.get("bvp_hr")
    if hr is None:
        hr = w.get("hr_mean")           # bvp_hr가 없으면 hr_mean을 같은 값으로 본다 (팀 확인 필요)
    b = {k: float(w[k]) for k in im.BASE_FEATURES}
    b["bvp_hr"] = float("nan") if hr is None else float(hr)
    b[im.QUALITY_COL] = bool(w.get(im.QUALITY_COL))
    if not all(math.isfinite(b[k]) for k in im.BASE_FEATURES):
        raise ValueError("Non-finite base features")
    rows = w.get("acc_10s_windows")
    if rows is not None:
        rows = [{k: v for k, v in row.items() if v is not None} for row in rows]
    if w.get("acc_raw") is not None:
        fs = w.get("acc_fs") or 32
        raw = np.asarray(w["acc_raw"], dtype=float)
        if fs != 32 or raw.shape != (1920, 3) or not np.isfinite(raw).all():
            raise ValueError("acc_raw must be finite 1920x3 at 32 Hz (E4 units)")
        hr = w.get("hr_raw")
        if hr is not None and len(hr) != 60:
            raise ValueError("hr_raw must contain 60 aligned 1 Hz samples")
        rows = []
        for i in range(6):
            row = extract_acc_extended(pd.DataFrame(raw[i*320:(i+1)*320], columns=["x","y","z"]), fs=32)
            if hr is not None:
                h = pd.DataFrame({"timestamp": np.arange(10), "hr": np.asarray(hr[i*10:(i+1)*10], dtype=float)})
                row.update(extract_signal_features(h, "hr", 1))
            rows.append(row)
    b["acc_10s_windows"] = rows
    return b


def _classify(window, baseline, quality_pass=True):
    cw = {k: window[k] for k in ["acc_mean", "acc_std", "acc_max", "eda_mean", "eda_std", "eda_slope"]}
    hr_ok = quality_pass and window.get("hr_mean") is not None and window.get("hr_std") is not None
    cw["hr_mean"] = window.get("hr_mean") if hr_ok else None
    cw["hr_std"] = window.get("hr_std") if hr_ok else None
    cl = _stress.predict(cw, baseline=baseline)
    p = cl["prob_stress"]
    return {"record": p >= RECORD_TH, "alert": p >= ALERT_TH, "prob_stress": p, "used_hr": cl["used_hr"],
            "record_threshold": RECORD_TH, "alert_threshold": ALERT_TH}


def classify_only(window, baseline=None):
    """3단계만 실행 (테스트/연결 확인용). 아이 상태를 건드리지 않는다."""
    out = _classify(window, baseline)
    out.update({"status": "classified", "baseline_source": "request" if baseline else "default"})
    return out


def process(child_id, window, baseline=None, request_id=None):
    with store.lock:
        det = store.get(child_id)
        fingerprint = store.fingerprint(window, baseline) if request_id else None
        previous = store.result(child_id, request_id, fingerprint)
        if previous is not None:
            return previous
        try:
            result = _predict(det, child_id, window, baseline)
            store.save(child_id, request_id, fingerprint, result)
        except Exception:
            store.evict(child_id)
            raise
        return result


def _predict(det, child_id, window, baseline):
    an = det.predict(_to_b_window(window))
    if an["next_step"] == "normal" and det.normal_candidates:
        for k in ("acc_raw", "acc_10s_windows", "acc_fs"):
            det.normal_candidates[-1].pop(k, None)
    step = an["next_step"]
    stages = {"anomaly": {"is_anomaly": an["anomaly"], "score": an["anomaly_score"], "threshold": an["threshold"],
                          "active_model": an["active_model"], "normal_count": an["normal_count_after"]}}
    base_out = {"child_id": child_id, "record": False, "alert": False, "prob_stress": None, "stages": stages}
    if step == "normal":
        return {**base_out, "status": "normal"}
    if step == "need_acc_10s":
        raise ValueError("이상으로 판단된 윈도우에는 acc_raw(60초 3축 ACC, 1920x3) 또는 acc_10s_windows(10초 특징 6개)가 필요합니다")
    stages["exercise"] = {"is_exercise": an.get("is_exercise"), "votes": an.get("votes"), "probabilities": an.get("probabilities"), "valid": an.get("exercise_valid", False), "used_models": an.get("used_exercise_models", [])}
    if step == "exercise":
        return {**base_out, "status": "exercise"}

    if baseline is not None:
        base, source = baseline, "request"
    elif len(det.normal_candidates) >= MIN_BASELINE_WINDOWS:
        base, source = make_baseline(det.normal_candidates), f"auto({len(det.normal_candidates)} windows)"
    else:
        base, source = None, "default"
    out = _classify(window, base, quality_pass=bool(window.get(im.QUALITY_COL)))
    return {**base_out, **out, "status": "classified", "baseline_source": source}
