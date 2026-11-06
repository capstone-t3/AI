"""
최종 모델 학습·저장 (정책 C + EDA 개인 보정, RF 300그루 x2)

전체 15명 데이터로 한 번 학습해서 model/final_model.joblib 하나로 저장한다.
실험 코드(exp_improve.py, exp_error_analysis.py)와 같은 폴더에서 실행. 서비스에서는 predict.py만 쓰면 된다.

  python train_final.py
  python train_final.py --trees 300 --seed 0 --threshold 0.5

저장되는 것
  base_rf   : ACC+EDA 6개 특징 RF (모든 윈도우에 사용)
  hr_rf     : ACC+EDA 6개 + 심박 2개 RF (심박 품질을 통과한 윈도우에만 사용)
  default_baseline : 학습 참가자들의 평소(label=1) EDA 평균을 다시 평균낸 값 (새 아이의 평소 구간이 없을 때의 임시값)
  threshold : 알림 기준 (기본 0.5)
"""
import argparse
import os
from types import SimpleNamespace

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

import exp_error_analysis as ea
import exp_improve as ei

FEATURES = ea.BASE            # acc_mean, acc_std, acc_max, eda_mean, eda_std, eda_slope
HR_FEATURES = ea.HR           # hr_mean, hr_std
EDA_COLS = ea.EDA_COLS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_csv", default="out_exp_personal/features_with_baseline.csv")
    ap.add_argument("--hrv_csv", default="wesad_features_with_hrv.csv")
    ap.add_argument("--meta_csv", default="wesad_window_meta.csv")
    ap.add_argument("--out", default="model")
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    fb, task, y, g, hr_ok, hrdf = ei.base_inputs(args)
    bmean = ea.eda_baseline_means(fb)
    X = ea.corrected_X(task, bmean).values

    def rf():
        return RandomForestClassifier(n_estimators=args.trees, class_weight="balanced",
                                      random_state=args.seed, n_jobs=-1)

    base = rf().fit(X, y)
    hr = rf().fit(np.hstack([X[hr_ok], hrdf[hr_ok]]), y[hr_ok])

    bundle = {
        "base_rf": base, "hr_rf": hr,
        "features": FEATURES, "hr_features": HR_FEATURES, "eda_cols": EDA_COLS,
        "default_baseline": bmean.mean().to_dict(),
        "threshold": args.threshold,
        "info": {"n_windows": int(len(y)), "n_subjects": int(len(np.unique(g))),
                 "n_hr_windows": int(hr_ok.sum()), "trees": args.trees, "seed": args.seed,
                 "label": "1=스트레스, 0=즐거움(흥분)"},
    }
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "final_model.joblib")
    joblib.dump(bundle, path, compress=3)
    print(f"저장: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    print(f"학습 윈도우 {len(y)}개 / 참가자 {len(np.unique(g))}명 / 심박 사용 {int(hr_ok.sum())}개")
    print("default_baseline:", {k: round(v, 3) for k, v in bundle["default_baseline"].items()})
    print("※ 이 모델은 전체 데이터로 학습했으므로, 같은 데이터로 점수를 내면 부풀려진다. 성능은 LOSO 결과(BalAcc 0.861)를 써라.")


if __name__ == "__main__":
    main()