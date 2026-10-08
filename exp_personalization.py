"""
실험 4 (WBS 4.3): 개인 baseline 보정 비교 (ACC+EDA 6피처, 60초 윈도우)

실행 예 (WESAD 폴더에서, S2/S2.pkl 구조):
  python exp_personalization.py --data_dir . --out out_exp_personal

분류 과제는 기존과 같다: 스트레스(2) vs 즐거움(3).  평상시(라벨 1) 윈도우는 '보정용'으로만 쓰고 분류 대상에는 넣지 않는다.
-> 평가 대상 윈도우는 기존 257개와 같아야 한다 (실행 시 확인 메시지 출력).

비교 조건
  A_none            보정 없음 (기준선)
  B_sub_*           값 - (그 사람 평상시 평균)
  C_z_*             (값 - 평상시 평균) / 평상시 표준편차
  D_z_*_k{3,5,10}   C와 같되, 평상시 윈도우를 '처음 k개'만 사용 (서비스에서 처음 몇 분 측정이 필요한지)
  R_ref_z_all       [참고용] 그 사람의 스트레스+즐거움 윈도우 전체로 z-score. 한 세션 전체 데이터가 필요해
                    서비스에서는 쓸 수 없고, 상한선 참고용이다.
  * 는 all(6피처 전부) / eda(EDA 3개만) / acc(ACC 3개만)

누수 방지: 보정 통계는 각 참가자 '자신의 평상시 윈도우'로만 계산한다. 테스트 참가자의 스트레스/즐거움 라벨은 쓰지 않는다.
평가: LOSO, LR(C=1)/RF(300) 고정, BalAcc·AUC, 참가자 단위 부트스트랩(조건 간 쌍비교, A 대비 차이).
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
ACC_FS, EDA_FS, LABEL_FS, WIN = 32, 4, 700, 60
FEATS = ["acc_mean", "acc_std", "acc_max", "eda_mean", "eda_std", "eda_slope"]
GROUPS = {"all": [0, 1, 2, 3, 4, 5], "acc": [0, 1, 2], "eda": [3, 4, 5]}
EPS = 1e-6


def window_label(i, labels):
    s, e = int(i * WIN * LABEL_FS), int((i + 1) * WIN * LABEL_FS)
    w = labels[s:e]
    if len(w) == 0:
        return -1, 0.0
    v, c = np.unique(w, return_counts=True)
    k = np.argmax(c)
    return int(v[k]), c[k] / len(w)


def extract(data_dir):
    rows = []
    wa, we = ACC_FS * WIN, EDA_FS * WIN
    for sid in SUBJECTS:
        with open(os.path.join(data_dir, sid, f"{sid}.pkl"), "rb") as f:
            d = pickle.load(f, encoding="latin1")
        acc, eda, labels = d["signal"]["wrist"]["ACC"], d["signal"]["wrist"]["EDA"], d["label"]
        for i in range(len(acc) // wa):
            lab, pur = window_label(i, labels)
            if lab not in (1, 2, 3):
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
                "subject": sid, "label": lab, "purity": pur, "window_idx": i,
            })
    return pd.DataFrame(rows)


def make_model(name):
    if name == "LR":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=1, class_weight="balanced", max_iter=1000))
    return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                  random_state=0, n_jobs=-1)


def base_stats(df, base_purity):
    """참가자별 평상시 통계: k = 3/5/10(처음 k개, 시간순) / all(전부)"""
    stats = {}
    for sid in SUBJECTS:
        b = df[(df.subject == sid) & (df.label == 1) & (df.purity >= base_purity)] \
            .sort_values("window_idx")
        X = b[FEATS].values
        for k in ["all", 3, 5, 10]:
            Xk = X if k == "all" else X[:k]
            if len(Xk) < 2:
                stats[(sid, k)] = None
                continue
            stats[(sid, k)] = (Xk.mean(axis=0), Xk.std(axis=0, ddof=1))
        print(f"  {sid}: 평상시 윈도우 {len(X)}개 (순도 {base_purity} 이상)")
    return stats


def normalize(task, stats, mode, group, k):
    """task: 스트레스/즐거움 윈도우 DataFrame. 보정 후 피처 행렬 반환"""
    X = task[FEATS].values.copy()
    cols = GROUPS[group]
    for sid in task.subject.unique():
        m = (task.subject == sid).values
        st = stats[(sid, k)]
        if st is None:
            raise RuntimeError(f"{sid}: 평상시 윈도우가 부족해 보정 불가 (k={k})")
        mu, sd = st
        if mode == "sub":
            X[np.ix_(m, cols)] -= mu[cols]
        else:
            X[np.ix_(m, cols)] = (X[np.ix_(m, cols)] - mu[cols]) / np.maximum(sd[cols], EPS)
    return X


def ref_zscore(task):
    """[참고용] 그 사람의 스트레스+즐거움 윈도우 전체 기준 z-score"""
    X = task[FEATS].values.copy()
    for sid in task.subject.unique():
        m = (task.subject == sid).values
        X[m] = (X[m] - X[m].mean(axis=0)) / np.maximum(X[m].std(axis=0), EPS)
    return X


def loso(X, y, g, name):
    prob = np.zeros(len(y))
    for s in np.unique(g):
        te = g == s
        m = make_model(name).fit(X[~te], y[~te])
        prob[te] = m.predict_proba(X[te])[:, 1]
    return prob


def metrics(y, p):
    return (balanced_accuracy_score(y, (p >= 0.5).astype(int)),
            roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=".")
    ap.add_argument("--out", default="out_exp_personal")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--base_purity", type=float, default=0.9,
                    help="평상시 윈도우 중 라벨 순도가 이 값 이상인 것만 보정에 사용")
    ap.add_argument("--ks", type=int, nargs="+", default=[3, 5, 10])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = extract(args.data_dir)
    df.to_csv(os.path.join(args.out, "features_with_baseline.csv"), index=False)
    task = df[df.label.isin([2, 3])].reset_index(drop=True)
    n, ns = len(task), int((task.label == 2).sum())
    print(f"\n분류 대상 윈도우 {n}개 (스트레스 {ns} / 즐거움 {n - ns})  -> 기존 257개와 "
          + ("일치" if n == 257 else f"불일치({n}개) - 확인 필요"))
    print(f"평상시(라벨 1) 윈도우 총 {(df.label == 1).sum()}개\n참가자별 평상시 윈도우:")
    stats = base_stats(df, args.base_purity)

    y = (task.label.values == 2).astype(int)
    g = task.subject.values

    # 조건 구성
    conds = {"A_none": task[FEATS].values}
    for grp in ["all", "eda", "acc"]:
        conds[f"B_sub_{grp}"] = normalize(task, stats, "sub", grp, "all")
        conds[f"C_z_{grp}"] = normalize(task, stats, "z", grp, "all")
    for grp in ["all", "eda"]:
        for k in args.ks:
            conds[f"D_z_{grp}_k{k}"] = normalize(task, stats, "z", grp, k)
    conds["R_ref_z_all"] = ref_zscore(task)

    # 보정 후 값 범위 점검 (표준화 폭주 확인)
    print("\n[점검] C_z_all 보정값 절대값 최대:", np.abs(conds["C_z_all"]).max(axis=0).round(1))

    preds = {}
    for cname, X in conds.items():
        for m in ["LR", "RF"]:
            preds[(cname, m)] = loso(X, y, g, m)
        print(f"  완료: {cname}")

    # 부트스트랩 (참가자 단위, 조건 간 쌍)
    rng = np.random.default_rng(0)
    subj = np.array(SUBJECTS)
    idx = {s: np.where(g == s)[0] for s in subj}
    boot = {k: [] for k in preds}
    for _ in range(args.boot):
        draw = rng.choice(subj, size=len(subj), replace=True)
        ix = np.concatenate([idx[s] for s in draw])
        for k, p in preds.items():
            boot[k].append(metrics(y[ix], p[ix]))
    boot = {k: np.array(v) for k, v in boot.items()}

    rows = []
    for (cname, m), p in preds.items():
        bal, auc = metrics(y, p)
        b, a0 = boot[(cname, m)], boot[("A_none", m)]
        dbal = b[:, 0] - a0[:, 0]
        dauc = b[:, 1] - a0[:, 1]
        pbal0, pauc0 = metrics(y, preds[("A_none", m)])
        rows.append({
            "condition": cname, "model": m, "BalAcc": bal,
            "BalAcc_lo": np.nanpercentile(b[:, 0], 2.5), "BalAcc_hi": np.nanpercentile(b[:, 0], 97.5),
            "AUC": auc,
            "dBalAcc_vs_A": bal - pbal0,
            "dBalAcc_lo": np.nanpercentile(dbal, 2.5), "dBalAcc_hi": np.nanpercentile(dbal, 97.5),
            "dAUC_vs_A": auc - pauc0,
            "dAUC_lo": np.nanpercentile(dauc, 2.5), "dAUC_hi": np.nanpercentile(dauc, 97.5),
        })
    res = pd.DataFrame(rows)
    res["sig_BalAcc"] = ~((res.dBalAcc_lo <= 0) & (res.dBalAcc_hi >= 0))
    res.loc[res.condition == "A_none", "sig_BalAcc"] = False
    res.to_csv(os.path.join(args.out, "personalization_results.csv"), index=False)

    pd.set_option("display.width", 200)
    for m in ["LR", "RF"]:
        print(f"\n=== {m}: 조건별 결과 (95% 구간은 참가자 단위 부트스트랩) ===")
        t = res[res.model == m].copy()
        t["BalAcc(95%)"] = t.apply(lambda r: f"{r.BalAcc:.3f} ({r.BalAcc_lo:.2f}~{r.BalAcc_hi:.2f})", axis=1)
        t["dBalAcc vs A"] = t.apply(
            lambda r: "-" if r.condition == "A_none" else
            f"{r.dBalAcc_vs_A:+.3f} ({r.dBalAcc_lo:+.3f}~{r.dBalAcc_hi:+.3f})" + (" *" if r.sig_BalAcc else ""), axis=1)
        t["dAUC vs A"] = t.apply(
            lambda r: "-" if r.condition == "A_none" else
            f"{r.dAUC_vs_A:+.3f} ({r.dAUC_lo:+.3f}~{r.dAUC_hi:+.3f})", axis=1)
        print(t[["condition", "BalAcc(95%)", "AUC", "dBalAcc vs A", "dAUC vs A"]]
              .round(3).to_string(index=False))
    print("\n* = 차이의 95% 구간이 0을 포함하지 않음. 나머지는 '차이를 확정하지 못함'.")

    # 참가자별 BalAcc (A vs 일부 조건)
    show = ["A_none", "B_sub_all", "C_z_all", "C_z_eda"]
    per = []
    for m in ["LR", "RF"]:
        for s in SUBJECTS:
            ix = idx[s]
            r = {"model": m, "subject": s}
            for c in conds:
                r[c] = balanced_accuracy_score(y[ix], (preds[(c, m)][ix] >= 0.5).astype(int))
            per.append(r)
    per = pd.DataFrame(per)
    per.to_csv(os.path.join(args.out, "per_subject_balacc.csv"), index=False)
    for m in ["LR", "RF"]:
        print(f"\n=== {m}: 참가자별 BalAcc ===")
        print(per[per.model == m][["subject"] + show].round(2).to_string(index=False))
        d = per[per.model == m]["C_z_all"] - per[per.model == m]["A_none"]
        print(f"  C_z_all - A: 좋아진 참가자 {(d > 0).sum()}명, 같음 {(d == 0).sum()}명, 나빠진 {(d < 0).sum()}명")

    print(f"\n저장: {args.out}/personalization_results.csv, per_subject_balacc.csv, features_with_baseline.csv")


if __name__ == "__main__":
    main()