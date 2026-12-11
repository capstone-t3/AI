"""
윈도우 1개 -> 스트레스 확률, 알림 여부. 서비스/통합용 (실험 코드에 의존하지 않음: numpy, scikit-learn, joblib만 필요)

입력 (window: dict)
  acc_mean, acc_std, acc_max, eda_mean, eda_std, eda_slope : 60초 윈도우 특징 (필수)
  hr_mean, hr_std : 심박 특징. 심박 품질을 통과하지 못했으면 None(또는 생략)
  ※ 품질 기준(BVP 품질 0.7 이상)은 특징을 만드는 쪽(팀원 B)에서 적용해서, 통과 못한 윈도우는 hr_*를 비워서 보낸다.
baseline (dict, 선택): 이 아이의 평소 구간 EDA 평균 {"eda_mean":..., "eda_std":..., "eda_slope":...}
  없으면 학습 참가자 평균값으로 대체하고 baseline_used="default"로 표시한다 (정확도 보장 못함. 실험에서 검증 안 함).

출력 (dict)
  prob_stress : 스트레스 확률 (0~1)
  alert       : prob_stress >= threshold
  threshold   : 사용한 기준
  used_hr     : 심박 모델을 썼는지
  baseline_used : "personal" 또는 "default"

예)
  from predict import StressModel, make_baseline
  m = StressModel("model/final_model.joblib")
  b = make_baseline(평소_윈도우_리스트)
  m.predict(window, baseline=b)
"""
import math

import joblib
import numpy as np


def make_baseline(calm_windows):
    """평소(안정) 구간 윈도우들의 EDA 특징 평균. calm_windows: dict 리스트"""
    cols = ["eda_mean", "eda_std", "eda_slope"]
    if not calm_windows:
        raise ValueError("평소 구간 윈도우가 없습니다")
    return {c: float(np.mean([w[c] for w in calm_windows])) for c in cols}


def _valid(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


class StressModel:
    def __init__(self, path="model/final_model.joblib"):
        b = joblib.load(path)
        self.base, self.hr = b["base_rf"], b["hr_rf"]
        self.features, self.hr_features = b["features"], b["hr_features"]
        self.eda_cols = b["eda_cols"]
        self.default_baseline = b["default_baseline"]
        self.threshold = b["threshold"]

    def predict(self, window, baseline=None, threshold=None):
        missing = [f for f in self.features if not _valid(window.get(f))]
        if missing:
            raise ValueError(f"필수 특징이 없습니다: {missing}")
        used_baseline = "personal" if baseline is not None else "default"
        base = baseline if baseline is not None else self.default_baseline
        x = [float(window[f]) for f in self.features]
        for c in self.eda_cols:
            x[self.features.index(c)] -= float(base[c])
        use_hr = all(_valid(window.get(f)) for f in self.hr_features)
        if use_hr:
            xh = x + [float(window[f]) for f in self.hr_features]
            p = float(self.hr.predict_proba([xh])[0, 1])
        else:
            p = float(self.base.predict_proba([x])[0, 1])
        th = self.threshold if threshold is None else threshold
        return {"prob_stress": p, "alert": p >= th, "threshold": th,
                "used_hr": use_hr, "baseline_used": used_baseline}
