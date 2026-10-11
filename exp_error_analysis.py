"""
오분류 분석 (WBS 4.4): 어디서, 누가, 어떤 윈도우에서 틀리는가


입력 (이전 실험이 만든 파일)
  out_exp_personal/features_with_baseline.csv : ACC·EDA 6피처 + 평상시(라벨1) 윈도우 (exp_personalization.py 출력)
  wesad_features_with_hrv.csv                 : 심박 피처 (BVP 품질 미달 윈도우는 NaN)
  wesad_window_meta.csv                       : 같은 행 순서의 진단 정보 (window_idx, 유효 박동 비율)

비교 구성 (모두 LOSO, 스트레스가 양성)
  A_none   : ACC+EDA, 보정 없음
  B_eda    : ACC+EDA, EDA만 평상시 평균 빼기 (실험 4의 후보)
  C_hr     : A + 정책 C (BVP 품질 통과 윈도우는 ACC+EDA+HR 모델, 미달은 A 모델)
  BC_hr    : B + 정책 C

출력: out_exp_error/ 아래 predictions.csv, subject_table.csv, results.txt
이 분석은 '기술(descriptive)'이다. 윈도우 수가 적은 칸은 우연일 수 있으므로 n을 함께 본다.
"""
import argparse
import io
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

BASE = ["acc_mean", "acc_std", "acc_max", "eda_mean", "eda_std", "eda_slope"]
EDA_COLS = ["eda_mean", "eda_std", "eda_slope"]
HR = ["hr_mean", "hr_std"]
BASE_PURITY = 0.9


class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, s):
        for f in self.files:
            f.write(s)

    def flush(self):
        for f in self.files:
            f.flush()


def make_model(name):
    if name == "LR":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=1, class_weight="balanced", max_iter=1000))
    return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                  random_state=0, n_jobs=-1)


def load(args):
    fb = pd.read_csv(args.base_csv)
    hrv = pd.read_csv(args.hrv_csv)
    meta = pd.read_csv(args.meta_csv)
    assert len(hrv) == len(meta), "hrv CSV와 meta CSV의 행 수가 다름"
    assert (hrv["subject"].values == meta["subject"].values).all(), "행 순서가 다름"
    hrv = pd.concat([hrv[["subject", "hr_mean", "hr_std", "rmssd"]],
                     meta[["window_idx", "ibi_valid_ratio"]]], axis=1)
    task = fb[fb.label.isin([2, 3])].merge(hrv, on=["subject", "window_idx"], how="left")
    return fb, task.reset_index(drop=True)


def eda_baseline_means(fb):
    b = fb[(fb.label == 1) & (fb.purity >= BASE_PURITY)]
    return b.groupby("subject")[EDA_COLS].mean()


def corrected_X(task, bmean):
    X = task[BASE].copy()
    for sid, m in task.groupby("subject").groups.items():
        X.loc[m, EDA_COLS] = X.loc[m, EDA_COLS].values - bmean.loc[sid].values
    return X


def loso_predict(X, hr_ok, hrdf, y, g, model, use_policy):
    prob = np.zeros(len(y))
    for s in np.unique(g):
        te, tr = g == s, g != s
        base = make_model(model).fit(X[tr], y[tr])
        p = base.predict_proba(X[te])[:, 1]
        if use_policy:
            tr_ok = tr & hr_ok
            te_ok = te & hr_ok
            if te_ok.sum() > 0 and len(np.unique(y[tr_ok])) == 2:
                Xh_tr = np.hstack([X[tr_ok], hrdf[tr_ok]])
                hm = make_model(model).fit(Xh_tr, y[tr_ok])
                ph = hm.predict_proba(np.hstack([X[te_ok], hrdf[te_ok]]))[:, 1]
                idx = np.where(te)[0]
                pos = {i: k for k, i in enumerate(idx)}
                for i, v in zip(np.where(te_ok)[0], ph):
                    p[pos[i]] = v
        prob[te] = p
    return prob


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_csv", default="out_exp_personal/features_with_baseline.csv")
    ap.add_argument("--hrv_csv", default="wesad_features_with_hrv.csv")
    ap.add_argument("--meta_csv", default="wesad_window_meta.csv")
    ap.add_argument("--out", default="out_exp_error")
    ap.add_argument("--models", nargs="+", default=["LR", "RF"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    buf = io.StringIO()
    sys.stdout = Tee(sys.__stdout__, buf)

    fb, task = load(args)
    n, ns = len(task), int((task.label == 2).sum())
    print(f"분류 대상 윈도우 {n}개 (스트레스 {ns} / 즐거움 {n - ns})  -> 기존 257개와 "
          + ("일치" if n == 257 else f"불일치({n}개) - 확인 필요"))
    hr_ok = task["hr_mean"].notna().values
    print(f"BVP 품질 통과(심박 사용 가능) {hr_ok.sum()}개: 스트레스 {(hr_ok & (task.label == 2).values).sum()}, "
          f"즐거움 {(hr_ok & (task.label == 3).values).sum()}")

    y = (task.label.values == 2).astype(int)
    g = task.subject.values
    bmean = eda_baseline_means(fb)
    X_none = task[BASE].values
    X_eda = corrected_X(task, bmean).values
    hrdf = task[HR].fillna(0).values   # 정책 C에서 hr_ok 윈도우만 사용하므로 채움값은 쓰이지 않음

    configs = {
        "A_none": (X_none, False),
        "B_eda": (X_eda, False),
        "C_hr": (X_none, True),
        "BC_hr": (X_eda, True),
    }

    acc_std = task["acc_std"].values
    q1, q2 = np.quantile(acc_std, [1 / 3, 2 / 3])
    move = np.where(acc_std <= q1, "움직임 작음", np.where(acc_std <= q2, "움직임 중간", "움직임 큼"))
    task["move"] = move
    task["hr_ok"] = np.where(hr_ok, "품질 통과", "품질 미달")
    task["purity_grp"] = np.where(task.purity >= 0.9, "순도 0.9 이상", "순도 0.9 미만(상태 전환 구간)")
    task["true_class"] = np.where(task.label == 2, "스트레스", "즐거움")

    all_preds = []
    for model in args.models:
        for cname, (X, pol) in configs.items():
            prob = loso_predict(X, hr_ok, hrdf, y, g, model, pol)
            d = task[["subject", "window_idx", "label", "purity", "ibi_valid_ratio", "acc_std",
                      "move", "hr_ok", "purity_grp", "true_class"]].copy()
            d["config"], d["model"], d["prob"] = cname, model, prob
            d["pred"] = (prob >= 0.5).astype(int)
            d["y"] = y
            d["correct"] = (d.pred == d.y).astype(int)
            all_preds.append(d)
            print(f"  완료: {model} {cname}")
    P = pd.concat(all_preds, ignore_index=True)
    P.to_csv(os.path.join(args.out, "predictions.csv"), index=False)

    pd.set_option("display.width", 220)
    for model in args.models:
        print(f"\n{'=' * 70}\n[{model}]\n{'=' * 70}")

        # 1. 혼동행렬 / 미탐·오탐
        print("\n1) 구성별 혼동행렬 (스트레스가 양성): 미탐 = 스트레스를 놓침, 오탐 = 즐거움을 스트레스로 판단")
        rows = []
        for c in configs:
            d = P[(P.model == model) & (P.config == c)]
            tn, fp, fn, tp = confusion_matrix(d.y, d.pred, labels=[0, 1]).ravel()
            rows.append({"구성": c, "BalAcc": balanced_accuracy_score(d.y, d.pred),
                         "미탐(스트레스 놓침)": pct(fn, fn + tp), "오탐(즐거움→스트레스)": pct(fp, fp + tn)})
        print(pd.DataFrame(rows).round(3).to_string(index=False))

        # 2. 참가자별
        print("\n2) 참가자별 BalAcc (구성별) 와 B_eda의 미탐/오탐 개수")
        sub = []
        for s in sorted(task.subject.unique(), key=lambda x: int(x[1:])):
            r = {"subject": s}
            for c in configs:
                d = P[(P.model == model) & (P.config == c) & (P.subject == s)]
                r[c] = balanced_accuracy_score(d.y, d.pred)
            d = P[(P.model == model) & (P.config == "B_eda") & (P.subject == s)]
            r["B_미탐"] = pct(int(((d.y == 1) & (d.pred == 0)).sum()), int((d.y == 1).sum()))
            r["B_오탐"] = pct(int(((d.y == 0) & (d.pred == 1)).sum()), int((d.y == 0).sum()))
            r["BVP통과율"] = f"{(task[task.subject == s].hr_ok == '품질 통과').mean():.0%}"
            sub.append(r)
        sub = pd.DataFrame(sub)
        sub.to_csv(os.path.join(args.out, f"subject_table_{model}.csv"), index=False)
        print(sub.round(2).to_string(index=False))
        hard = sub[sub["B_eda"] < 0.7].subject.tolist()
        print(f"  -> B_eda에서 BalAcc 0.7 미만인 참가자: {hard}")

        # 3. 틀린 윈도우의 특징 (B_eda 기준 + A_none 비교)
        for c in ["A_none", "B_eda", "BC_hr"]:
            d = P[(P.model == model) & (P.config == c)]
            print(f"\n3) [{c}] 윈도우 유형별 오류율 (칸 = 틀린 수/전체 수)")
            for fac in ["move", "hr_ok", "purity_grp"]:
                t = d.groupby(["true_class", fac]).agg(n=("correct", "size"),
                                                       wrong=("correct", lambda s: int((s == 0).sum())))
                t["오류율"] = (t.wrong / t.n).round(2)
                print(f"  - 기준: {fac}")
                print(t.to_string())

        # 4. 보정으로 바뀐 윈도우 (A -> B_eda)
        a = P[(P.model == model) & (P.config == "A_none")].set_index(["subject", "window_idx"])
        b = P[(P.model == model) & (P.config == "B_eda")].set_index(["subject", "window_idx"])
        fixed = ((a.correct == 0) & (b.correct == 1))
        broke = ((a.correct == 1) & (b.correct == 0))
        print(f"\n4) A_none → B_eda: 틀리다 맞게 된 윈도우 {int(fixed.sum())}개, 맞다 틀리게 된 윈도우 {int(broke.sum())}개")
        ch = pd.DataFrame({"fixed": fixed, "broke": broke}).reset_index().groupby("subject")[["fixed", "broke"]].sum()
        ch["순변화"] = ch.fixed - ch.broke
        print(ch.sort_values("순변화").to_string())

    print("\n주의: 칸의 n이 작으면(예: 10 미만) 오류율을 해석하지 않는다. 스트레스(발표·계산)와 즐거움(영상)은 "
          "움직임이 구조적으로 달라 '움직임 기준 오류율'은 클래스와 섞여 있다.")
    sys.stdout = sys.__stdout__
    with open(os.path.join(args.out, "results.txt"), "w", encoding="utf-8") as f:
        f.write(buf.getvalue())
    print(f"\n저장: {args.out}/predictions.csv, subject_table_*.csv, results.txt")


if __name__ == "__main__":
    main()