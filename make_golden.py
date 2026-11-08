"""
기준 결과(golden) 만들기: 입력 윈도우 10개와, 지금 모델이 낸 확률을 model/golden.json에 저장한다.
통합 후 test_golden.py로 "같은 입력 → 같은 확률"인지 확인한다.

  python make_golden.py          # train_final.py 실행 후
"""
import argparse
import json
import os

import numpy as np

import exp_error_analysis as ea
import exp_improve as ei
from predict import StressModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_csv", default="out_exp_personal/features_with_baseline.csv")
    ap.add_argument("--hrv_csv", default="wesad_features_with_hrv.csv")
    ap.add_argument("--meta_csv", default="wesad_window_meta.csv")
    ap.add_argument("--model", default="model/final_model.joblib")
    ap.add_argument("--out", default="model/golden.json")
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()

    fb, task, y, g, hr_ok, hrdf = ei.base_inputs(args)
    bm = ea.eda_baseline_means(fb)
    m = StressModel(args.model)
    rng = np.random.default_rng(0)
    pool_hr = np.where(hr_ok)[0]
    pool_no = np.where(~hr_ok)[0]
    idx = list(rng.choice(pool_hr, args.n // 2, replace=False)) + list(rng.choice(pool_no, args.n - args.n // 2, replace=False))
    cases = []
    for i in idx:
        r = task.iloc[int(i)]
        w = {f: float(r[f]) for f in ea.BASE}
        w["hr_mean"] = float(r["hr_mean"]) if hr_ok[i] else None
        w["hr_std"] = float(r["hr_std"]) if hr_ok[i] else None
        b = {c: float(bm.loc[r["subject"], c]) for c in ea.EDA_COLS}
        out = m.predict(w, baseline=b)
        cases.append({"subject": str(r["subject"]), "window": w, "baseline": b, "expected": out})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(cases, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"저장: {args.out} ({len(cases)}건, 심박 사용 {sum(c['expected']['used_hr'] for c in cases)}건)")


if __name__ == "__main__":
    main()