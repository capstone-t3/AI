"""
개선 실험 (RF 고정): 기준 고정 / H1 심박 품질 기준 / H2 보정 방식 / H3 개인별 판단 기준

exp_error_analysis.py와 같은 폴더에 두고 실행한다. (그 파일의 load / 보정 / 정책 C 로직을 그대로 가져다 씀)

  python exp_improve.py step0      # 기준 고정 (BC_hr, RF, 시드 5개) + 기존 결과 재현 확인
  python exp_improve.py h1         # [민감도 확인용] 심박 품질 기준 (심박 없음 / 0.7 / 0.8, 0.5·0.6은 --alt_hrv 필요)
                                   #   품질 기준 0.7은 팀 합의 값이므로 바꾸지 않음. 결과는 '개선'이 아니라 '민감도 확인'으로만 사용
  python exp_improve.py thr        # 판정 임계값(0.5) 이동 시 미탐·오탐 변화 (기준 품질 0.7 고정, 설명용 곡선)
  python exp_improve.py h2         # 보정 방식 (평균·중앙값 x 평소 구간 전부·앞 5개)
  python exp_improve.py h3         # 개인별 판단 기준 (평소 윈도우 점수만큼 이동)
  python exp_improve.py all

옵션
  --seeds 5        시드 개수 (기본 5)
  --boot 1000      부트스트랩 횟수 (기본 1000)
  --trees 300      RF 나무 수 (기본 300, 기존 실험과 동일)
  --alt_hrv 0.5 hrv파일.csv meta파일.csv   품질 기준 0.5(또는 0.6)로 다시 뽑은 심박 파일 (여러 번 지정 가능)

H1의 0.5/0.6은 심박 특징 추출 단계에서 MIN_VALID_RATIO를 바꿔 다시 뽑은 파일이 있어야 한다.
(지금 파일은 0.7 미만 윈도우가 NaN이라 0.7보다 낮은 기준은 만들 수 없음. 0.8은 지금 파일에서 계산 가능)
"""
import argparse
import os
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

import exp_error_analysis as ea

warnings.filterwarnings("ignore")

TREES = 300
CUR_SEED = 0


def make_rf(seed):
    return RandomForestClassifier(n_estimators=TREES, class_weight="balanced",
                                  random_state=seed, n_jobs=-1)


# ea.loso_predict 안의 make_model을 시드를 바꿀 수 있는 RF로 교체
def _patched_make_model(name):
    return make_rf(CUR_SEED)


ea.make_model = _patched_make_model


# ------------------------------------------------------------------ 데이터
def prepare(args, hrv_csv=None, meta_csv=None):
    a = SimpleNamespace(base_csv=args.base_csv, hrv_csv=hrv_csv or args.hrv_csv,
                        meta_csv=meta_csv or args.meta_csv)
    fb, task = ea.load(a)
    return fb, task


def small_move_mask(task):
    """기존 분석과 같은 정의: 전체 윈도우 acc_std 하위 1/3 + 스트레스 윈도우."""
    q1 = np.quantile(task["acc_std"].values, 1 / 3)
    return ((task.label == 2) & (task.acc_std <= q1)).values


def metrics(task, y, prob):
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sm = small_move_mask(task)
    return dict(BalAcc=balanced_accuracy_score(y, pred), 미탐=fn / (fn + tp), 오탐=fp / (fp + tn),
                움직임작음_미탐=(pred[sm] == 0).mean() if sm.any() else np.nan,
                AUC=roc_auc_score(y, prob))


# ------------------------------------------------------------------ 실행
def run_config(name, task, y, g, X, hr_ok, hrdf, policy, seeds, personal=None):
    """시드별 LOSO -> 지표 평균/표준편차, 시드 평균 확률(부트스트랩용)"""
    global CUR_SEED
    per, probs = [], []
    for sd in seeds:
        CUR_SEED = sd
        if personal is None:
            p = ea.loso_predict(X, hr_ok, hrdf, y, g, "RF", policy)
        else:
            p = loso_predict_personal(X, hr_ok, hrdf, y, g, policy, personal, sd)
        probs.append(p)
        per.append(metrics(task, y, p))
    ms = pd.DataFrame(per)
    row = {"구성": name}
    for c in ms.columns:
        row[c] = ms[c].mean()
    row["BalAcc_sd(시드)"] = ms["BalAcc"].std() if len(seeds) > 1 else np.nan
    return row, np.mean(probs, axis=0)


def boot_delta(g, y, p_ref, p_new, n_boot, rng):
    """참가자 단위 부트스트랩: 같은 참가자를 다시 뽑아 BalAcc 차이(new - ref)의 95% 구간"""
    r, n = (p_ref >= 0.5).astype(int), (p_new >= 0.5).astype(int)
    idx = {s: np.where(g == s)[0] for s in np.unique(g)}
    subs = list(idx)
    d = []
    for _ in range(n_boot):
        pick = rng.choice(subs, size=len(subs), replace=True)
        ii = np.concatenate([idx[s] for s in pick])
        d.append(balanced_accuracy_score(y[ii], n[ii]) - balanced_accuracy_score(y[ii], r[ii]))
    d = np.array(d)
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def show(rows, probs, ref, g, y, n_boot, title, out_csv, out_dir):
    rng = np.random.default_rng(0)
    for row in rows:
        if row["구성"] == ref:
            row["Δ(기준대비)"] = "-"
        else:
            d, lo, hi = boot_delta(g, y, probs[ref], probs[row["구성"]], n_boot, rng)
            row["Δ(기준대비)"] = f"{d:+.3f} ({lo:+.3f}~{hi:+.3f})"
    res = pd.DataFrame(rows)
    pd.options.display.float_format = "{:.3f}".format
    pd.options.display.width = 220
    print(f"\n=== {title} ===")
    print(res.to_string(index=False))
    path = os.path.join(out_dir, out_csv)
    res.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"저장: {path}")
    print("Δ는 시드 평균 확률(임계값 0.5) 기준 참가자 단위 부트스트랩 구간. 구간이 0을 포함하면 차이를 확정하지 못한 것.\n")


# ------------------------------------------------------------------ H3 개인별 판단 기준
def loso_predict_personal(X, hr_ok, hrdf, y, g, policy, pers, seed):
    """ea.loso_predict와 같은 정책 C 로직 + 평가 참가자의 평소 윈도우 점수만큼 확률 이동.
    pers = dict(Xb, hr_ok_b, hrdf_b, gb): 평소(label 1, 순도>=0.9) 윈도우 (보정은 같은 방식으로 이미 적용)"""
    Xb, hr_ok_b, hrdf_b, gb = pers["Xb"], pers["hr_ok_b"], pers["hrdf_b"], pers["gb"]
    prob = np.zeros(len(y))
    for s in np.unique(g):
        te, tr = g == s, g != s
        base = make_rf(seed).fit(X[tr], y[tr])
        hm = None
        tr_ok = tr & hr_ok
        if policy and (te & hr_ok).sum() > 0 and len(np.unique(y[tr_ok])) == 2:
            hm = make_rf(seed).fit(np.hstack([X[tr_ok], hrdf[tr_ok]]), y[tr_ok])

        def score(Xs, ok, hd):
            p = base.predict_proba(Xs)[:, 1]
            if hm is not None and ok.any():
                p[ok] = hm.predict_proba(np.hstack([Xs[ok], hd[ok]]))[:, 1]
            return p

        p = score(X[te], hr_ok[te], hrdf[te])
        mu = {}
        for t in np.unique(gb):
            m = gb == t
            if t == s or (g == t).any():
                mu[t] = score(Xb[m], hr_ok_b[m], hrdf_b[m]).mean()
        if s in mu and len(mu) > 1:
            mu_train = np.mean([v for t, v in mu.items() if t != s])
            p = np.clip(p - (mu[s] - mu_train), 0, 1)
        prob[te] = p
    return prob


def baseline_windows(args, fb, bmean, hrv_csv=None, meta_csv=None):
    """평소(label 1, 순도 >= 0.9) 윈도우의 특징 (EDA는 같은 평소 평균으로 보정) + 심박(있으면)"""
    hrv = pd.read_csv(hrv_csv or args.hrv_csv)
    meta = pd.read_csv(meta_csv or args.meta_csv)
    hrv = pd.concat([hrv[["subject", "hr_mean", "hr_std", "rmssd"]], meta[["window_idx"]]], axis=1)
    b = fb[(fb.label == 1) & (fb.purity >= ea.BASE_PURITY)].merge(hrv, on=["subject", "window_idx"], how="left")
    b = b.reset_index(drop=True)
    Xb = b[ea.BASE].copy()
    for sid, m in b.groupby("subject").groups.items():
        Xb.loc[m, ea.EDA_COLS] = Xb.loc[m, ea.EDA_COLS].values - bmean.loc[sid].values
    hr_ok_b = b["hr_mean"].notna().values
    return dict(Xb=Xb.values, hr_ok_b=hr_ok_b, hrdf_b=b[ea.HR].fillna(0).values, gb=b.subject.values)


# ------------------------------------------------------------------ 실험
def base_inputs(args):
    fb, task = prepare(args)
    y = (task.label.values == 2).astype(int)
    g = task.subject.values
    hr_ok = task["hr_mean"].notna().values
    hrdf = task[ea.HR].fillna(0).values
    return fb, task, y, g, hr_ok, hrdf


def step0(args, seeds):
    fb, task, y, g, hr_ok, hrdf = base_inputs(args)
    n, ns = len(task), int((task.label == 2).sum())
    print(f"분류 대상 윈도우 {n}개 (스트레스 {ns} / 즐거움 {n - ns}) -> " + ("257개와 일치" if n == 257 else "257개와 불일치, 확인 필요"))
    print(f"BVP 품질 통과 {hr_ok.sum()}개 (스트레스 {(hr_ok & (y == 1)).sum()}, 즐거움 {(hr_ok & (y == 0)).sum()})")
    X = ea.corrected_X(task, ea.eda_baseline_means(fb)).values
    row, p = run_config("BC_hr 기준 (시드 반복)", task, y, g, X, hr_ok, hrdf, True, seeds)
    show([row], {row["구성"]: p}, row["구성"], g, y, args.boot, "STEP 0 기준 고정", "out_step0.csv", args.out)
    # 재현 확인: 시드 0 한 번 (기존 보고서와 같은 설정)
    global CUR_SEED
    CUR_SEED = 0
    p0 = ea.loso_predict(X, hr_ok, hrdf, y, g, "RF", True)
    m0 = metrics(task, y, p0)
    print("재현 확인 (시드 0, exp_error_analysis와 동일 설정):")
    print(f"  BalAcc {m0['BalAcc']:.3f}, 미탐 {m0['미탐']:.0%}, 오탐 {m0['오탐']:.0%}   ← 보고서: RF BC_hr 0.857, 미탐 13%, 오탐 15%")
    print("  (RF는 환경에 따라 최대 약 0.05 달라질 수 있음. 이 값이 시드 sd 범위에 들어가는지 함께 볼 것)\n")


def h1(args, seeds):
    fb, task, y, g, hr_ok, hrdf = base_inputs(args)
    X = ea.corrected_X(task, ea.eda_baseline_means(fb)).values
    ratio = task["ibi_valid_ratio"].values
    rows, probs = [], {}

    def add(name, ok, hd, policy=True):
        print(f"  - {name} ...", flush=True)
        row, p = run_config(name, task, y, g, X, ok, hd, policy, seeds)
        rows.append(row)
        probs[name] = p

    add("심박 없음 (B_eda)", hr_ok, hrdf, policy=False)
    for thr, hrv_csv, meta_csv in args.alt_hrv:
        _, t2 = prepare(args, hrv_csv, meta_csv)
        ok = t2["hr_mean"].notna().values
        print(f"품질 {thr}: 통과 스트레스 {(ok & (y == 1)).sum()} / 즐거움 {(ok & (y == 0)).sum()}")
        add(f"품질 {thr}", ok, t2[ea.HR].fillna(0).values)
    print(f"품질 0.7: 통과 스트레스 {(hr_ok & (y == 1)).sum()} / 즐거움 {(hr_ok & (y == 0)).sum()}")
    add("품질 0.7", hr_ok, hrdf)
    ok8 = hr_ok & (ratio >= 0.8)
    print(f"품질 0.8: 통과 스트레스 {(ok8 & (y == 1)).sum()} / 즐거움 {(ok8 & (y == 0)).sum()}")
    add("품질 0.8", ok8, hrdf)
    # 표 정렬
    order = ["심박 없음 (B_eda)"] + [f"품질 {t}" for t, _, _ in args.alt_hrv] + ["품질 0.7", "품질 0.8"]
    rows = sorted(rows, key=lambda r: order.index(r["구성"]))
    if not args.alt_hrv:
        print("\n※ 0.5/0.6은 아직 비교하지 않음: 심박 추출 단계에서 MIN_VALID_RATIO를 바꿔 다시 뽑은 파일이 필요 (--alt_hrv)")
    show(rows, probs, "품질 0.7", g, y, args.boot, "H1 심박 품질 기준 (보정+정책 C)", "out_h1.csv", args.out)


def thr(args, seeds):
    """품질 기준(0.7)·보정은 그대로 두고, 스트레스 판정 임계값만 옮겼을 때의 미탐/오탐 변화.
    같은 15명 데이터에서 가장 좋은 값을 고르면 낙관적이므로 '곡선'으로만 보고, 선택 규칙은 미리 정해 둘 것."""
    fb, task, y, g, hr_ok, hrdf = base_inputs(args)
    X = ea.corrected_X(task, ea.eda_baseline_means(fb)).values
    row, p = run_config("BC_hr 기준", task, y, g, X, hr_ok, hrdf, True, seeds)
    sm = small_move_mask(task)
    rows = []
    for t in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        pred = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append({"임계값": t, "BalAcc": balanced_accuracy_score(y, pred), "미탐": fn / (fn + tp), "오탐": fp / (fp + tn),
                     "움직임작음_미탐": (pred[sm] == 0).mean()})
    res = pd.DataFrame(rows)
    pd.options.display.float_format = "{:.3f}".format
    print("\n=== 판정 임계값 곡선 (시드 평균 확률) ===")
    print(res.to_string(index=False))
    path = os.path.join(args.out, "out_thr.csv")
    res.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"저장: {path}")
    print("임계값을 낮추면 미탐은 줄고 오탐은 늘어남. 서비스에서 어느 오류가 더 해로운지로 먼저 정하고, 같은 데이터에서 최고점을 고르지 말 것.\n")


def h2(args, seeds):
    fb, task, y, g, hr_ok, hrdf = base_inputs(args)
    b = fb[(fb.label == 1) & (fb.purity >= ea.BASE_PURITY)].sort_values(["subject", "window_idx"])

    def bm(stat, k):
        bb = b.groupby("subject").head(k) if k else b
        return getattr(bb.groupby("subject")[ea.EDA_COLS], stat)()

    variants = [("보정 없음 (C_hr)", None),
                ("평균 / 평소 전부 (기준)", ("mean", None)),
                ("평균 / 평소 앞 5개", ("mean", 5)),
                ("중앙값 / 평소 전부", ("median", None)),
                ("중앙값 / 평소 앞 5개", ("median", 5))]
    rows, probs = [], {}
    for name, v in variants:
        print(f"  - {name} ...", flush=True)
        X = task[ea.BASE].values if v is None else ea.corrected_X(task, bm(*v)).values
        row, p = run_config(name, task, y, g, X, hr_ok, hrdf, True, seeds)
        rows.append(row)
        probs[name] = p
    show(rows, probs, "평균 / 평소 전부 (기준)", g, y, args.boot, "H2 보정 방식 (정책 C 포함)", "out_h2.csv", args.out)


def h3(args, seeds):
    fb, task, y, g, hr_ok, hrdf = base_inputs(args)
    bmean = ea.eda_baseline_means(fb)
    X = ea.corrected_X(task, bmean).values
    pers = baseline_windows(args, fb, bmean)
    print(f"평소 윈도우 {len(pers['gb'])}개 (참가자 {len(np.unique(pers['gb']))}명), 심박 사용 가능 {int(pers['hr_ok_b'].sum())}개")
    rows, probs = [], {}
    for name, p_arg in [("개인 이동 없음 (기준)", None), ("개인 점수 이동", pers)]:
        print(f"  - {name} ...", flush=True)
        if p_arg is None:
            row, p = run_config(name, task, y, g, X, hr_ok, hrdf, True, seeds)
        else:
            row, p = run_config(name, task, y, g, X, hr_ok, hrdf, True, seeds, personal=p_arg)
        rows.append(row)
        probs[name] = p
    show(rows, probs, "개인 이동 없음 (기준)", g, y, args.boot, "H3 개인별 판단 기준", "out_h3.csv", args.out)


def main():
    global TREES
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["step0", "h1", "thr", "h2", "h3", "all"])
    ap.add_argument("--base_csv", default="out_exp_personal/features_with_baseline.csv")
    ap.add_argument("--hrv_csv", default="wesad_features_with_hrv.csv")
    ap.add_argument("--meta_csv", default="wesad_window_meta.csv")
    ap.add_argument("--out", default="out_improve")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--alt_hrv", nargs=3, action="append", default=[],
                    metavar=("THR", "HRV_CSV", "META_CSV"))
    args = ap.parse_args()
    args.alt_hrv = [(float(t), h, m) for t, h, m in args.alt_hrv]
    TREES = args.trees
    os.makedirs(args.out, exist_ok=True)
    seeds = list(range(args.seeds))
    steps = {"step0": step0, "h1": h1, "thr": thr, "h2": h2, "h3": h3}
    for s in (steps if args.step == "all" else [args.step]):
        steps[s](args, seeds)


if __name__ == "__main__":
    main()