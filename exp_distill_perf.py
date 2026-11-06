"""
실험 10: 증류로 성능을 높일 수 있는가 (NormWear의 지식을 우리 특징 기반의 가벼운 모델로 전달)

질문
  우리 데이터(257윈도우)만으로 학습한 RF는 NormWear가 대량의 다른 신호로 배운 지식을 모른다.
  그 지식을 가진 교사(NormWear 임베딩 + 개인 보정 + LR)의 확률을, 우리가 뽑은 특징으로 학습하는 학생이 따라 배우면
  같은 학생을 정답 라벨로 직접 학습한 것보다, 그리고 기준(BC_hr RF)보다 좋아지는가?

교사 (매 폴드, 학습 참가자만으로 학습)
  교사0 = 기준 BC_hr (RF 300그루 x2)                                (참고, 이전 실험과 같음)
  교사1 = NormWear 임베딩 + 개인 보정(평소 구간 임베딩 평균 빼기) + LR(C=0.01)    (실험 7의 [후속] 최고 구성과 같은 설정)
  교사2 = 교사0과 교사1의 확률 평균 (앙상블)                           (두 모델이 서로 다른 오류를 내면 평균이 더 나을 수 있음)
학생 (입력: 보정한 ACC+EDA 6개 + 심박 2개(없으면 0) + 심박 사용 가능 여부 = 9개)
  LR / 작은 RF(10그루, 깊이 4) / RF(100그루)
  각 학생을 (직접: 정답 라벨) / (증류: 교사1의 확률) / (증류: 교사2의 확률)로 학습

설계 (결과를 보기 전에 고정)
  - 교사의 학습 윈도우 확률은 학습에 쓴 윈도우를 그대로 예측하지 않고 정직한 확률을 쓴다.
      교사0: RF의 OOB 확률 / 교사1: 학습 참가자끼리의 안쪽 leave-one-subject-out 확률
  - 평가: 참가자 단위 LOSO, 시드 5회(RF 부분), 임계값 0.5, 기준(BC_hr)과 직접 학습 대비 BalAcc 차이의 참가자 단위 부트스트랩 95% 구간
  - 후보 조건: 기준(BC_hr) 대비 구간 하한 > 0 이고, 미탐과 오탐이 기준보다 0.05 넘게 나빠지지 않음
  - 증류가 도움이 됐다고 말하려면: (증류 - 직접) 구간 하한 > 0

필요한 것: exp_improve.py, exp_error_analysis.py, exp_distill.py, exp_normwear.py,
          out_normwear/emb_*.npz, out_normwear/embbase_*.npz (실험 7에서 만든 것)

  python exp_distill_perf.py
  python exp_distill_perf.py --seeds 2 --boot 200 --trees 100     # 빠른 확인
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import exp_distill as ed
import exp_error_analysis as ea
import exp_improve as ei
import exp_normwear as en

T1 = "교사1: NormWear 개인 보정 + LR(C=0.01)"
T2 = "교사2: 앙상블 (BC_hr RF + NormWear)"
STUDENTS = ["LR", "작은 RF(10그루)", "RF(100그루)"]
KINDS = ["직접", "증류(교사1 NormWear)", "증류(교사2 앙상블)"]


def nw_lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))


def nw_features(args, task, g):
    E = en.load_embeddings(argparse.Namespace(out=args.emb_dir), task)
    subs = np.unique(g)
    Bm = {s: np.load(os.path.join(args.emb_dir, f"embbase_{s}.npz"))["emb"].mean(axis=0) for s in subs}
    return (E - np.stack([Bm[s] for s in g]).astype(np.float32)).reshape(len(task), -1)


def nw_teacher_folds(F, y, g, C):
    """폴드별: 검증 참가자에 대한 확률, 그리고 학습 윈도우에 대한 정직한 확률(학습 참가자끼리 안쪽 LOSO)"""
    out = {}
    for s in np.unique(g):
        te, tr = g == s, g != s
        pte = nw_lr(C).fit(F[tr], y[tr]).predict_proba(F[te])[:, 1]
        idx = np.where(tr)[0]
        gi = g[idx]
        soft = np.zeros(len(idx))
        for t in np.unique(gi):
            fit_idx = idx[gi != t]
            m = nw_lr(C).fit(F[fit_idx], y[fit_idx])
            soft[gi == t] = m.predict_proba(F[idx[gi == t]])[:, 1]
        out[s] = (pte, soft)
        print(f"  교사1 폴드 {s} 완료", flush=True)
    return out


def rf100(seed):
    def soft(Z, s, y):
        m = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1).fit(Z, s)
        return m, lambda A: np.clip(m.predict(A), 0.0, 1.0)

    def hard(Z, s, y):
        m = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=seed, n_jobs=-1).fit(Z, y)
        return m, lambda A: m.predict_proba(A)[:, 1]
    return soft, hard


def run(args):
    ei.TREES = args.trees
    seeds = list(range(args.seeds))
    fb, task, y, g, hr_ok, hrdf = ei.base_inputs(args)
    X = ea.corrected_X(task, ea.eda_baseline_means(fb)).values
    Z = np.hstack([X, hrdf, hr_ok[:, None].astype(float)])
    print(f"분류 대상 윈도우 {len(task)}개 (스트레스 {int(y.sum())} / 즐거움 {int((1 - y).sum())})")

    F = nw_features(args, task, g)
    print("교사1(NormWear 개인 보정 + LR) 폴드별 학습:")
    folds = nw_teacher_folds(F, y, g, args.C)
    P_t1 = np.zeros(len(y))
    for s in np.unique(g):
        P_t1[g == s] = folds[s][0]

    names = [ed.TEACHER, T1, T2] + [f"{n} / {k}" for n in STUDENTS for k in KINDS]
    per = {n: [] for n in names}
    probs = {n: [] for n in names}
    for sd in seeds:
        P = {n: np.zeros(len(y)) for n in names}
        specs = ed.student_specs(sd)
        specs = {"LR": specs["LR"], "작은 RF(10그루)": specs["작은 RF(10그루)"], "RF(100그루)": rf100(sd)}
        for s in np.unique(g):
            te, tr = g == s, g != s
            base, hm = ed.fit_teacher(X, hrdf, hr_ok, y, tr, sd, args.trees)
            rf_te = ed.teacher_proba(base, hm, X[te], hrdf[te], hr_ok[te])
            soft_rf = ed.teacher_oob(base, hm, hr_ok, y, tr)
            t1_te, soft1 = folds[s]
            soft2 = (soft_rf + soft1) / 2
            P[ed.TEACHER][te] = rf_te
            P[T1][te] = t1_te
            P[T2][te] = (rf_te + t1_te) / 2
            Ztr, ytr = Z[tr], y[tr]
            for n, (fs, fh) in specs.items():
                P[f"{n} / 직접"][te] = fh(Ztr, None, ytr)[1](Z[te])
                P[f"{n} / 증류(교사1 NormWear)"][te] = fs(Ztr, soft1, ytr)[1](Z[te])
                P[f"{n} / 증류(교사2 앙상블)"][te] = fs(Ztr, soft2, ytr)[1](Z[te])
        for n in names:
            per[n].append(ei.metrics(task, y, P[n]))
            probs[n].append(P[n])
        print(f"  시드 {sd} 완료", flush=True)

    rows, pm = [], {}
    for n in names:
        ms = pd.DataFrame(per[n])
        rows.append({"구성": n, **{c: ms[c].mean() for c in ms.columns},
                     "BalAcc_sd(시드)": ms["BalAcc"].std() if len(seeds) > 1 else np.nan})
        pm[n] = np.mean(probs[n], axis=0)
    ei.show(rows, pm, ed.TEACHER, g, y, args.boot, "증류로 성능 향상: 기준(BC_hr) 대비",
            "out_distill_perf.csv", args.out)

    rng = np.random.default_rng(3)
    print("증류가 도움이 됐는가 (증류 - 직접 학습, 같은 학생)")
    for n in STUDENTS:
        for k in KINDS[1:]:
            d, lo, hi = ei.boot_delta(g, y, pm[f"{n} / 직접"], pm[f"{n} / {k}"], args.boot, rng)
            print(f"  {n} / {k}: {d:+.3f} ({lo:+.3f}~{hi:+.3f}) -> {'도움 확정' if lo > 0 else '확정 못함'}")
    print("\n학생이 자기 교사를 넘는가 (학생 - 교사)")
    for n in STUDENTS:
        for k, t in [(KINDS[1], T1), (KINDS[2], T2)]:
            d, lo, hi = ei.boot_delta(g, y, pm[t], pm[f"{n} / {k}"], args.boot, rng)
            print(f"  {n} / {k} vs {t.split(':')[0]}: {d:+.3f} ({lo:+.3f}~{hi:+.3f})")
    print("\n후보 조건 점검 (기준 BC_hr 대비 구간 하한 > 0, 미탐과 오탐이 기준보다 0.05 넘게 나빠지지 않음)")
    ref = next(r for r in rows if r["구성"] == ed.TEACHER)
    import re
    for r in rows[1:]:
        lo = float(re.search(r"\(([+-]?\d+\.\d+)~", r["Δ(기준대비)"]).group(1))
        ok = lo > 0 and r["미탐"] <= ref["미탐"] + 0.05 and r["오탐"] <= ref["오탐"] + 0.05
        print(f"  {r['구성']}: 구간 하한 {lo:+.3f} -> {'후보 조건 충족' if ok else '충족 못함 (기준 유지)'}")
    print("※ 비교가 많아서 하나만 충족해도 우연일 수 있음. 모든 줄을 같이 보고할 것.")
    print("※ 교사1은 같은 데이터에서 실험 7에서 이미 한 번 평가한 설정이라, 이번 비교는 그 선택을 이어받은 것임.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_csv", default="out_exp_personal/features_with_baseline.csv")
    ap.add_argument("--hrv_csv", default="wesad_features_with_hrv.csv")
    ap.add_argument("--meta_csv", default="wesad_window_meta.csv")
    ap.add_argument("--emb_dir", default="out_normwear")
    ap.add_argument("--out", default="out_improve")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--C", type=float, default=0.01, help="교사1(NormWear LR)의 규제")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()