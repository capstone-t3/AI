"""
실험 8: 지식 증류로 모델 압축 (크기를 줄이면서 성능 유지)

교사 = 기준 구성 BC_hr (EDA 개인 보정 + 정책 C: 기본 RF 300그루 + 심박 RF 300그루)
학생 = 작은 모델 하나 (얕은 트리 / 작은 RF / LR / 작은 신경망). 교사의 확률을 따라 배운다.
통제 = 같은 크기의 모델을 정답 라벨로 직접 학습 (증류가 실제로 도움이 되는지 보려면 필요)

exp_improve.py, exp_error_analysis.py와 같은 폴더에서 실행 (같은 입력 CSV 사용)

  python exp_distill.py            # 성능(LOSO) + 크기/속도 표
  python exp_distill.py --seeds 3 --boot 500 --trees 100    # 빠른 확인

설계 (결과를 보기 전에 고정)
  - 교사의 학습 윈도우 확률은 OOB(각 윈도우를 학습에 쓰지 않은 나무들만의 예측)를 쓴다.
    학습에 쓴 윈도우를 그대로 예측하면 거의 0/1이 되어 '부드러운 라벨'이 되지 못한다.
  - 학생 입력: 보정된 ACC+EDA 6개 + 심박 2개(없으면 0) + 심박 사용 가능 여부(0/1) = 9개
  - 증류 + 확장: 학습 윈도우에 잡음을 섞은 복사본을 만들고 교사가 라벨을 붙여 학생 학습 데이터로 추가
    (평가는 항상 실제 윈도우로만 함)
  - 성능 유지 판정: 교사 대비 BalAcc 차이 95% 구간의 하한이 -0.03보다 큼 (--margin 으로 변경 가능, 실행 전에 정할 것)
  - 크기: 학습한 모델을 joblib으로 저장했을 때의 바이트 수. 속도: 윈도우 1개 예측 시간의 중앙값(파이썬/sklearn 호출 시간 포함)
"""
import argparse
import io
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import exp_error_analysis as ea
import exp_improve as ei

TEACHER = "교사: BC_hr (RF 300그루 x2)"


# ------------------------------------------------------------------ 교사
def fit_teacher(X, hrdf, hr_ok, y, tr, seed, trees):
    def rf():
        return RandomForestClassifier(n_estimators=trees, class_weight="balanced",
                                      random_state=seed, n_jobs=-1, oob_score=True)
    base = rf().fit(X[tr], y[tr])
    tr_ok = tr & hr_ok
    hm = None
    if tr_ok.sum() > 0 and len(np.unique(y[tr_ok])) == 2:
        hm = rf().fit(np.hstack([X[tr_ok], hrdf[tr_ok]]), y[tr_ok])
    return base, hm


def teacher_proba(base, hm, X, hrdf, ok):
    p = base.predict_proba(X)[:, 1]
    if hm is not None and ok.any():
        p[ok] = hm.predict_proba(np.hstack([X[ok], hrdf[ok]]))[:, 1]
    return p


def teacher_oob(base, hm, hr_ok, y, tr):
    """학습 윈도우별 교사 확률(OOB). 심박 사용 가능하면 심박 모델의 OOB, 아니면 기본 모델의 OOB"""
    idx = np.where(tr)[0]
    soft = base.oob_decision_function_[:, 1].copy()
    if hm is not None:
        pos = {i: k for k, i in enumerate(idx)}
        o = hm.oob_decision_function_[:, 1]
        for k, i in enumerate(np.where(tr & hr_ok)[0]):
            soft[pos[i]] = o[k]
    bad = np.isnan(soft)
    soft[bad] = y[idx][bad]          # 한 번도 OOB가 아니었던 윈도우는 정답으로 대체
    return soft


# ------------------------------------------------------------------ 학생 (soft: 교사 확률을 따라 배움 / hard: 정답 라벨로 직접)
def _clip(p):
    return np.clip(p, 0.0, 1.0)


def student_specs(seed):
    def tree(d):
        def soft(Z, s, y):
            m = DecisionTreeRegressor(max_depth=d, random_state=seed).fit(Z, s)
            return m, lambda A: _clip(m.predict(A))

        def hard(Z, s, y):
            m = DecisionTreeClassifier(max_depth=d, class_weight="balanced", random_state=seed).fit(Z, y)
            return m, lambda A: m.predict_proba(A)[:, 1]
        return soft, hard

    def small_rf():
        def soft(Z, s, y):
            m = RandomForestRegressor(n_estimators=10, max_depth=4, random_state=seed).fit(Z, s)
            return m, lambda A: _clip(m.predict(A))

        def hard(Z, s, y):
            m = RandomForestClassifier(n_estimators=10, max_depth=4, class_weight="balanced",
                                       random_state=seed).fit(Z, y)
            return m, lambda A: m.predict_proba(A)[:, 1]
        return soft, hard

    def lr():
        def soft(Z, s, y):      # 부드러운 라벨 = 각 윈도우를 (라벨 1, 가중치 s) + (라벨 0, 가중치 1-s)로 복제
            n = len(Z)
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
            m.fit(np.vstack([Z, Z]), np.r_[np.ones(n), np.zeros(n)],
                  logisticregression__sample_weight=np.r_[s, 1 - s])
            return m, lambda A: m.predict_proba(A)[:, 1]

        def hard(Z, s, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=1000))
            m.fit(Z, y)
            return m, lambda A: m.predict_proba(A)[:, 1]
        return soft, hard

    def mlp():
        def soft(Z, s, y):
            m = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(8,), max_iter=2000, random_state=seed))
            m.fit(Z, s)
            return m, lambda A: _clip(m.predict(A))

        def hard(Z, s, y):
            m = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(8,), max_iter=2000, random_state=seed))
            m.fit(Z, y)
            return m, lambda A: m.predict_proba(A)[:, 1]
        return soft, hard

    return {"트리 깊이3": tree(3), "트리 깊이5": tree(5), "작은 RF(10그루)": small_rf(),
            "LR": lr(), "작은 신경망(8)": mlp()}


AUG_STUDENTS = ["트리 깊이5", "작은 RF(10그루)"]


def make_aug(X, hrdf, ok, base, hm, k, noise, rng):
    sd = X.std(axis=0)
    sdh = hrdf[ok].std(axis=0) if ok.any() else np.zeros(hrdf.shape[1])
    Xs, Hs, Os = [], [], []
    for _ in range(k):
        Xs.append(X + rng.normal(0, noise, X.shape) * sd)
        Hs.append(hrdf + rng.normal(0, noise, hrdf.shape) * sdh * ok[:, None])
        Os.append(ok)
    Xc, Hc, Oc = np.vstack(Xs), np.vstack(Hs), np.concatenate(Os)
    sc = teacher_proba(base, hm, Xc, Hc, Oc)
    return np.hstack([Xc, Hc, Oc[:, None].astype(float)]), sc


# ------------------------------------------------------------------ 평가
def run(args):
    ei.TREES = args.trees
    seeds = list(range(args.seeds))
    fb, task, y, g, hr_ok, hrdf = ei.base_inputs(args)
    X = ea.corrected_X(task, ea.eda_baseline_means(fb)).values
    Z = np.hstack([X, hrdf, hr_ok[:, None].astype(float)])
    print(f"분류 대상 윈도우 {len(task)}개 (스트레스 {int(y.sum())} / 즐거움 {int((1 - y).sum())}), "
          f"심박 사용 가능 {int(hr_ok.sum())}개")

    names = [TEACHER]
    for n in student_specs(0):
        names += [f"학생(증류) {n}", f"통제(직접) {n}"]
    for n in AUG_STUDENTS:
        names.append(f"학생(증류+확장) {n}")
    per = {n: [] for n in names}
    probs = {n: [] for n in names}

    for sd in seeds:
        rng = np.random.default_rng(1000 + sd)
        P = {n: np.zeros(len(y)) for n in names}
        specs = student_specs(sd)
        for s in np.unique(g):
            te, tr = g == s, g != s
            base, hm = fit_teacher(X, hrdf, hr_ok, y, tr, sd, args.trees)
            P[TEACHER][te] = teacher_proba(base, hm, X[te], hrdf[te], hr_ok[te])
            soft = teacher_oob(base, hm, hr_ok, y, tr)
            Ztr, ytr = Z[tr], y[tr]
            Zaug, saug = make_aug(X[tr], hrdf[tr], hr_ok[tr], base, hm, args.aug, args.noise, rng)
            for n, (fs, fh) in specs.items():
                P[f"학생(증류) {n}"][te] = fs(Ztr, soft, ytr)[1](Z[te])
                P[f"통제(직접) {n}"][te] = fh(Ztr, None, ytr)[1](Z[te])
                if n in AUG_STUDENTS:
                    P[f"학생(증류+확장) {n}"][te] = fs(np.vstack([Ztr, Zaug]), np.r_[soft, saug], None)[1](Z[te])
        for n in names:
            per[n].append(ei.metrics(task, y, P[n]))
            probs[n].append(P[n])
        print(f"  시드 {sd} 완료", flush=True)

    rows, pm = [], {}
    for n in names:
        ms = pd.DataFrame(per[n])
        r = {"구성": n, **{c: ms[c].mean() for c in ms.columns},
             "BalAcc_sd(시드)": ms["BalAcc"].std() if len(seeds) > 1 else np.nan}
        rows.append(r)
        pm[n] = np.mean(probs[n], axis=0)
    ei.show(rows, pm, TEACHER, g, y, args.boot, "지식 증류: 교사 대비 학생 성능",
            "out_distill.csv", args.out)

    # 성능 유지 판정과 증류 효과
    rng = np.random.default_rng(2)
    print(f"성능 유지 판정 (교사 대비 BalAcc 차이 구간 하한 > {-args.margin:+.2f})")
    for n in names[1:]:
        if n.startswith("통제"):
            continue
        d, lo, hi = ei.boot_delta(g, y, pm[TEACHER], pm[n], args.boot, rng)
        print(f"  {n}: {d:+.3f} ({lo:+.3f}~{hi:+.3f}) -> {'성능 유지' if lo > -args.margin else '유지 확정 못함'}")
    print("증류 효과 (같은 크기, 증류 - 직접 학습)")
    for n in student_specs(0):
        d, lo, hi = ei.boot_delta(g, y, pm[f"통제(직접) {n}"], pm[f"학생(증류) {n}"], args.boot, rng)
        print(f"  {n}: {d:+.3f} ({lo:+.3f}~{hi:+.3f})")
    for n in AUG_STUDENTS:
        d, lo, hi = ei.boot_delta(g, y, pm[f"학생(증류) {n}"], pm[f"학생(증류+확장) {n}"], args.boot, rng)
        print(f"  확장 효과 {n} (증류+확장 - 증류): {d:+.3f} ({lo:+.3f}~{hi:+.3f})")
    print()
    return task, y, g, hr_ok, hrdf, X, Z


# ------------------------------------------------------------------ 크기와 속도 (전체 데이터로 학습한 모델)
def _bytes(obj):
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    return buf.tell()


def _count(m):
    last = m.steps[-1][1] if hasattr(m, "steps") else m
    if hasattr(last, "estimators_"):
        return sum(e.tree_.node_count for e in last.estimators_), "노드"
    if hasattr(last, "tree_"):
        return last.tree_.node_count, "노드"
    if hasattr(last, "coefs_"):
        return sum(c.size for c in last.coefs_) + sum(b.size for b in last.intercepts_), "파라미터"
    return last.coef_.size + 1, "파라미터"


def _latency(fn, reps=300):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1000)


def size_table(args, y, hr_ok, hrdf, X, Z):
    seed = 0
    tr = np.ones(len(y), dtype=bool)
    base, hm = fit_teacher(X, hrdf, hr_ok, y, tr, seed, args.trees)
    soft = teacher_oob(base, hm, hr_ok, y, tr)
    i = int(np.where(hr_ok)[0][0])      # 심박이 있는 윈도우 하나 (심박 모델까지 쓰는 경우의 시간)
    rows = []
    n_t = sum(e.tree_.node_count for e in base.estimators_) + (
        sum(e.tree_.node_count for e in hm.estimators_) if hm is not None else 0)
    teacher_bytes = _bytes((base, hm))
    rows.append({"구성": TEACHER, "크기(KB)": teacher_bytes / 1024, "규모": f"{n_t} 노드",
                 "추론시간(ms/윈도우)": _latency(lambda: teacher_proba(
                     base, hm, X[i:i + 1], hrdf[i:i + 1], hr_ok[i:i + 1])), "교사 대비 크기": 1.0})
    specs = student_specs(seed)
    for n, (fs, fh) in specs.items():
        for tag, fit in [("학생(증류)", lambda f=fs: f(Z, soft, y)), ("통제(직접)", lambda f=fh: f(Z, None, y))]:
            m, pred = fit()
            c, unit = _count(m)
            b = _bytes(m)
            rows.append({"구성": f"{tag} {n}", "크기(KB)": b / 1024, "규모": f"{c} {unit}",
                         "추론시간(ms/윈도우)": _latency(lambda p=pred: p(Z[i:i + 1])),
                         "교사 대비 크기": b / teacher_bytes})
    df = pd.DataFrame(rows)
    pd.options.display.float_format = "{:.3f}".format
    pd.options.display.width = 200
    print("=== 크기와 속도 (전체 데이터로 학습, 윈도우 1개 예측) ===")
    print(df.to_string(index=False))
    path = os.path.join(args.out, "out_distill_size.csv")
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"저장: {path}")
    print("※ 크기는 joblib 저장 바이트, 속도는 sklearn 호출 시간을 포함한 값. 폰/워치용 변환(ONNX, 코드 생성 등) 후 값은 따로 재야 함.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_csv", default="out_exp_personal/features_with_baseline.csv")
    ap.add_argument("--hrv_csv", default="wesad_features_with_hrv.csv")
    ap.add_argument("--meta_csv", default="wesad_window_meta.csv")
    ap.add_argument("--out", default="out_improve")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--aug", type=int, default=5, help="증류+확장에서 윈도우당 잡음 복사본 수")
    ap.add_argument("--noise", type=float, default=0.3, help="잡음 크기 (특징 표준편차의 배수)")
    ap.add_argument("--margin", type=float, default=0.03, help="성능 유지로 볼 허용 하락폭")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    task, y, g, hr_ok, hrdf, X, Z = run(args)
    size_table(args, y, hr_ok, hrdf, X, Z)


if __name__ == "__main__":
    main()