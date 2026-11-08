"""
통합 후 확인용 테스트. predict.py, model/final_model.joblib, model/golden.json만 있으면 된다 (실험 코드 불필요).

  python test_golden.py
  python test_golden.py --model 경로 --golden 경로
"""
import argparse
import json
import math
import sys

from predict import StressModel, make_baseline

TOL = 1e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model/final_model.joblib")
    ap.add_argument("--golden", default="model/golden.json")
    args = ap.parse_args()
    m = StressModel(args.model)
    fails = []

    def check(name, ok, detail=""):
        print(("통과  " if ok else "실패  ") + name + (f"  {detail}" if detail and not ok else ""))
        if not ok:
            fails.append(name)

    # 1. 기준 결과: 같은 입력이면 같은 확률
    cases = json.load(open(args.golden, encoding="utf-8"))
    worst = 0.0
    for c in cases:
        out = m.predict(c["window"], baseline=c["baseline"])
        worst = max(worst, abs(out["prob_stress"] - c["expected"]["prob_stress"]))
        if out["alert"] != c["expected"]["alert"] or out["used_hr"] != c["expected"]["used_hr"]:
            worst = max(worst, 1.0)
    check(f"기준 결과 {len(cases)}건 일치 (최대 차이 {worst:.2e})", worst < TOL)

    w = dict(cases[0]["window"])
    b = cases[0]["baseline"]
    # 2. 심박 처리
    w_hr = dict(w, hr_mean=80.0, hr_std=5.0)
    w_no = dict(w, hr_mean=None, hr_std=None)
    check("심박 있으면 심박 모델 사용", m.predict(w_hr, baseline=b)["used_hr"] is True)
    check("심박 None이면 기본 모델 사용", m.predict(w_no, baseline=b)["used_hr"] is False)
    check("심박 NaN이면 기본 모델 사용", m.predict(dict(w, hr_mean=float("nan"), hr_std=float("nan")), baseline=b)["used_hr"] is False)
    check("심박 필드 생략해도 동작", m.predict({k: v for k, v in w.items() if not k.startswith("hr_")}, baseline=b)["used_hr"] is False)
    # 3. 필수 특징 누락 -> 오류
    try:
        m.predict({k: v for k, v in w.items() if k != "acc_std"}, baseline=b)
        check("필수 특징 누락 시 오류", False)
    except ValueError:
        check("필수 특징 누락 시 오류", True)
    # 4. 출력 형식
    out = m.predict(w_no, baseline=b)
    check("출력 필드와 범위", set(out) == {"prob_stress", "alert", "threshold", "used_hr", "baseline_used"}
          and 0.0 <= out["prob_stress"] <= 1.0 and isinstance(out["alert"], bool))
    check("baseline 없으면 default 표시", m.predict(w_no)["baseline_used"] == "default")
    check("baseline 있으면 personal 표시", out["baseline_used"] == "personal")
    # 5. 평소 구간 평균
    bb = make_baseline([{"eda_mean": 1.0, "eda_std": 0.1, "eda_slope": 0.0}, {"eda_mean": 3.0, "eda_std": 0.3, "eda_slope": 0.2}])
    check("평소 구간 평균 계산", math.isclose(bb["eda_mean"], 2.0) and math.isclose(bb["eda_slope"], 0.1))
    # 6. 임계값 바꾸기
    check("임계값 변경 반영", m.predict(w_no, baseline=b, threshold=1.01)["alert"] is False
          and m.predict(w_no, baseline=b, threshold=-0.01)["alert"] is True)

    print()
    if fails:
        print(f"실패 {len(fails)}개: {fails}")
        sys.exit(1)
    print("모두 통과")


if __name__ == "__main__":
    main()