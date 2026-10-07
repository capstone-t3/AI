"""
실험 3 (WBS 4.2): 윈도우 길이 비교 (ACC+EDA 6피처 기준)

실행 예 (WESAD 폴더 안에서, S2/S2.pkl 구조):
  python exp_window_length.py --data_dir . --lengths 15 30 60 120 --out out_exp_window

- 각 길이마다 손목 ACC·EDA에서 비겹침 윈도우를 새로 추출한다 (BVP는 쓰지 않음).
- 라벨은 test_load.py와 같은 방식(다수결, stress=2 / amusement=3)이라 60초는 기존 257개와 같아야 한다.
  -> 실행 시 60초 윈도우 수가 257인지 확인 메시지를 출력한다.
- LOSO, LR(C=1)/RF(300그루) 하이퍼파라미터 고정, BalAcc·AUC, 참가자 단위 부트스트랩.
- 부트스트랩은 길이 간 '쌍(paired)'이다: 같은 참가자 재추출을 모든 길이에 적용 -> 60초 대비 차이 구간 계산.
"""
import argparse
import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

SUBJECTS = [f"S{i}" for i in [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]]
ACC_FS, EDA_FS, LABEL_FS = 32, 4, 700
TARGET = [2, 3]
FEATS = ["acc_mean", "acc_std", "acc_max", "eda_mean", "eda_std", "eda_slope"]


def window_label(i, win_sec, labels):
    s, e = int(i * win_sec * LABEL_FS), int((i + 1) * win_sec * LABEL_FS)
    w = labels[s:e]
    if len(w) == 0:
        return -1, 0.0
    v, c = np.unique(w, return_counts=True)
    k = np.argmax(c)
    return v[k], c[k] / len(w)


def extract(data_dir, win_sec):
    rows = []
    for sid in SUBJECTS:
        with open(os.path.join(data_dir, sid, f"{sid}.pkl"), "rb") as f:
            d = pickle.load(f, encoding="latin1")
        acc, eda = d["signal"]["wrist"]["ACC"], d["signal"]["wrist"]["EDA"]
        labels = d["label"]
        wa, we = ACC_FS * win_sec, EDA_FS * win_sec
        for i in range(len(acc) // wa):
            lab, pur = window_label(i, win_sec, labels)
            if lab not in TARGET:
                continue
            a = acc[i * wa:(i + 1) * wa]
            e = eda[i * we:(i + 1) * we].flatten()
            if len(e) < we:
                continue
            mag = np.sqrt(np.sum(a ** 2, axis=1))
            rows.append({
                "acc_mean": mag.mean(), "acc_std": mag.std(), "acc_max": mag.max(),
                "eda_mean": e.mean(), "eda_std": e.std(),
                "eda_slope": np.polyfit(np.arange(len(e)), e, 1)[0],
                "subject": sid, "label": int(lab), "purity": pur,
            })
    return pd.DataFrame(rows)


def make_model(name):
    if name == "LR":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=1, class_weight="balanced", max_iter=1000))
    return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                  random_state=0, n_jobs=-1)


def loso(df, name):
    X, y, g = df[FEATS].values, (df["label"].values == 2).astype(int), df["subject"].values
    prob = np.zeros(len(df))
    for s in np.unique(g):
        te = g == s
        m = make_model(name).fit(X[~te], y[~te])
        prob[te] = m.predict_proba(X[te])[:, 1]
    return y, prob, g


def metrics(y, prob):
    bal = balanced_accuracy_score(y, (prob >= 0.5).astype(int))
    auc = roc_auc_score(y, prob) if len(np.unique(y)) == 2 else np.nan
    return bal, auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=".")
    ap.add_argument("--lengths", type=int, nargs="+", default=[15, 30, 60, 120])
    ap.add_argument("--out", default="out_exp_window")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--ref", type=int, default=60, help="차이를 계산할 기준 길이")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    res, preds, summary = {}, {}, []
    for L in args.lengths:
        df = extract(args.data_dir, L)
        df.to_csv(os.path.join(args.out, f"features_{L}s.csv"), index=False)
        n, ns = len(df), int((df["label"] == 2).sum())
        print(f"\n[{L}초] 윈도우 {n}개 (stress {ns} / amusement {n - ns}), "
              f"평균 라벨 순도 {df['purity'].mean():.3f}, 순도<0.9 비율 {(df['purity'] < 0.9).mean():.2f}")
        if L == 60:
            print("  -> 기존 257개와 " + ("일치" if n == 257 else f"불일치({n}개) - 확인 필요"))
        for m in ["LR", "RF"]:
            y, p, g = loso(df, m)
            preds[(L, m)] = (y, p, g)
            bal, auc = metrics(y, p)
            summary.append({"length_s": L, "model": m, "n_windows": n, "BalAcc": bal, "AUC": auc})
            print(f"  {m}: BalAcc {bal:.3f}  AUC {auc:.3f}")

    # 부트스트랩 (참가자 단위, 길이 간 쌍)
    rng = np.random.default_rng(0)
    subj = np.array(SUBJECTS)
    boot = {(L, m): [] for L in args.lengths for m in ["LR", "RF"]}
    idx_cache = {k: {s: np.where(v[2] == s)[0] for s in subj} for k, v in preds.items()}
    for _ in range(args.boot):
        draw = rng.choice(subj, size=len(subj), replace=True)
        for k, (y, p, g) in preds.items():
            ix = np.concatenate([idx_cache[k][s] for s in draw])
            boot[k].append(metrics(y[ix], p[ix]))
    boot = {k: np.array(v) for k, v in boot.items()}

    out = pd.DataFrame(summary)
    lo_hi = []
    for _, r in out.iterrows():
        b = boot[(r.length_s, r.model)]
        lo_hi.append((np.nanpercentile(b[:, 0], 2.5), np.nanpercentile(b[:, 0], 97.5),
                      np.nanpercentile(b[:, 1], 2.5), np.nanpercentile(b[:, 1], 97.5)))
    out[["BalAcc_lo", "BalAcc_hi", "AUC_lo", "AUC_hi"]] = lo_hi

    print("\n=== 결과 (LOSO, 95% 구간은 참가자 단위 부트스트랩) ===")
    print(out.round(3).to_string(index=False))

    if args.ref in args.lengths:
        print(f"\n=== {args.ref}초 대비 BalAcc 차이 (해당 길이 - {args.ref}초, 95% 구간) ===")
        for m in ["LR", "RF"]:
            for L in args.lengths:
                if L == args.ref:
                    continue
                d = boot[(L, m)][:, 0] - boot[(args.ref, m)][:, 0]
                pt = out[(out.length_s == L) & (out.model == m)].BalAcc.iloc[0] - \
                     out[(out.length_s == args.ref) & (out.model == m)].BalAcc.iloc[0]
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                flag = "" if lo <= 0 <= hi else "  <- 구간이 0을 포함하지 않음"
                print(f"  {m} {L:>3}초: {pt:+.3f} ({lo:+.3f}~{hi:+.3f}){flag}")

    out.to_csv(os.path.join(args.out, "window_length_results.csv"), index=False)
    print(f"\n저장: {args.out}/window_length_results.csv, features_*s.csv")
    print("참고: 윈도우 길이 = 최소 판단 지연(데이터가 쌓이는 시간). 길이마다 윈도우 수가 달라 "
          "참가자 단위 구간으로 불확실성을 본다.")


if __name__ == "__main__":
    main()