"""
실험 2 (재설계). 어떤 신호 조합이 가장 좋은가, 비용(센서/연산량) 대비 개선은 얼마인가
- ACC만 / EDA만 / ACC+EDA : 전체 257개 윈도우, 항상 사용 가능
- 심박(HR) 추가는 BVP 품질 통과 윈도우에서만 가능하므로 '품질 정책 C'로 평가
    C(+HR)     : 통과 -> ACC+EDA+HR 모델, 미달 -> ACC+EDA 모델
    C(+HR+HRV) : 통과 -> ACC+EDA+HR+rmssd 모델, 미달 -> ACC+EDA 모델
    C(ACC+HR) / C(EDA+HR) : 통과 -> 해당 조합, 미달 -> ACC+EDA   (심박을 더할 때 어떤 신호와 짝지어야 하나)
- 단계별 차이: ACC -> +EDA -> +HR(정책 C) -> +HRV, 참가자 단위 부트스트랩 95% 구간
입력: wesad_features_with_hrv.csv(NaN 포함), wesad_window_meta.csv. 같은 폴더에서 ▶ 실행 가능.
주의: 하이퍼파라미터 고정(LR C=1, RF 300그루), RF 수치는 환경에 따라 ±0.05 가능.
"""
import os
os.environ["PYTHONWARNINGS"] = "ignore"   # RF 병렬 작업의 긴 경고 메시지 숨김
import argparse, sys, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--feat", default=os.path.join(HERE, "wesad_features_with_hrv.csv"))
ap.add_argument("--meta", default=os.path.join(HERE, "wesad_window_meta.csv"))
ap.add_argument("--out", default=os.path.join(HERE, "out_exp2"))
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

class _Tee:
    def __init__(self, *fs): self.fs = fs
    def write(self, x):
        for f_ in self.fs: f_.write(x)
    def flush(self):
        for f_ in self.fs: f_.flush()
_log = open(os.path.join(a.out, "results.txt"), "w", encoding="utf-8")
sys.stdout = _Tee(sys.__stdout__, _log)
rng = np.random.RandomState(a.seed)

f = pd.read_csv(a.feat); m = pd.read_csv(a.meta)
assert len(f) == len(m) and (f.subject.values == m.subject.values).all()
y = (f.label == 2).astype(int).values; g = f.subject.values; subs = np.unique(g)
ACC = ["acc_mean", "acc_std", "acc_max"]; EDA = ["eda_mean", "eda_std", "eda_slope"]
HR = ["hr_mean", "hr_std"]; HRV = ["rmssd"]
ok = f[["hr_mean", "hr_std", "rmssd"]].notna().all(axis=1).values
allm = np.ones(len(y), dtype=bool)

def mk(n):
    if n == "LR": return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
    return RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=a.seed, n_jobs=-1)

def loso(model, cols, train_mask, eval_mask):
    pred = -np.ones(len(y), dtype=int)
    for s in subs:
        te = (g == s) & eval_mask
        if te.sum() == 0: continue
        tr = (g != s) & train_mask
        if len(np.unique(y[tr])) < 2: continue
        pred[te] = mk(model).fit(f.loc[tr, cols], y[tr]).predict(f.loc[te, cols])
    return pred

def bal(i, p):
    yy = y[i]; return balanced_accuracy_score(yy, p[i]) if len(np.unique(yy)) == 2 else np.nan

def ci(fn):
    v = []
    for _ in range(a.boot):
        idx = np.concatenate([np.where(g == s)[0] for s in rng.choice(subs, len(subs), replace=True)])
        x = fn(idx)
        if not np.isnan(x): v.append(x)
    return np.percentile(v, [2.5, 97.5])

# 비용 지표: 센서, 윈도우(60초)당 처리 샘플 수, 피처 수
COST = {
 "ACC":              dict(sensors="ACC",         samples=32*60*3,                 n_feat=3),
 "EDA":              dict(sensors="EDA",         samples=4*60,                    n_feat=3),
 "ACC+EDA":          dict(sensors="ACC+EDA",     samples=32*60*3 + 4*60,          n_feat=6),
 "C(+HR)":           dict(sensors="ACC+EDA+BVP(통과 시)", samples=32*60*3 + 4*60 + 64*60, n_feat=8),
 "C(+HR+HRV)":       dict(sensors="ACC+EDA+BVP(통과 시)", samples=32*60*3 + 4*60 + 64*60, n_feat=9),
 "C(ACC+HR)":        dict(sensors="ACC+BVP(통과 시)+폴백 ACC+EDA", samples=32*60*3 + 4*60 + 64*60, n_feat=5),
 "C(EDA+HR)":        dict(sensors="EDA+BVP(통과 시)+폴백 ACC+EDA", samples=32*60*3 + 4*60 + 64*60, n_feat=5),
}

rows = []; P = {}
for model in ["LR", "RF"]:
    P[model] = {}
    P[model]["ACC"] = loso(model, ACC, allm, allm)
    P[model]["EDA"] = loso(model, EDA, allm, allm)
    base = loso(model, ACC + EDA, allm, allm); P[model]["ACC+EDA"] = base
    for name, cols in [("C(+HR)", ACC + EDA + HR), ("C(+HR+HRV)", ACC + EDA + HR + HRV), ("C(ACC+HR)", ACC + HR), ("C(EDA+HR)", EDA + HR)]:
        ph = loso(model, cols, ok, ok); P[model][name] = np.where(ok, ph, base)
    print(f"\n===== [{model}] 신호 조합별 BalAcc (전체 {len(y)}개 윈도우, 95% 구간) =====")
    for name, p in P[model].items():
        i_all = np.arange(len(y)); b = bal(i_all, p); lo, hi = ci(lambda i, p=p: bal(i, p))
        c = COST[name]
        print(f"  {name:12s} BalAcc {b:.3f} ({lo:.2f}~{hi:.2f})  피처 {c['n_feat']}개, 윈도우당 처리 샘플 {c['samples']:,}")
        rows.append({"model": model, "combo": name, "BalAcc": b, "ci_lo": lo, "ci_hi": hi, "n_features": c["n_feat"], "samples_per_window": c["samples"], "sensors": c["sensors"]})
    print(f"  --- 단계별 차이 ({model}) ---")
    for a_, b_ in [("ACC", "ACC+EDA"), ("EDA", "ACC+EDA"), ("ACC+EDA", "C(+HR)"), ("C(+HR)", "C(+HR+HRV)"), ("C(ACC+HR)", "C(+HR)"), ("C(EDA+HR)", "C(+HR)")]:
        d = lambda i: bal(i, P[model][b_]) - bal(i, P[model][a_])
        v = d(np.arange(len(y))); lo, hi = ci(d)
        flag = "0 제외" if (lo > 0 or hi < 0) else "0 포함(확정 못함)"
        print(f"  {a_:10s} -> {b_:12s} {v:+.3f} ({lo:+.2f}~{hi:+.2f})  {flag}")
        rows.append({"model": model, "combo": f"diff {a_} -> {b_}", "BalAcc": v, "ci_lo": lo, "ci_hi": hi})

df = pd.DataFrame(rows); df.round(4).to_csv(f"{a.out}/exp2_combos.csv", index=False)

# 그림: 조합별 BalAcc (+구간)
fig, ax = plt.subplots(figsize=(8, 4.2))
names = ["ACC", "EDA", "ACC+EDA", "C(+HR)", "C(+HR+HRV)"]; w = 0.38
for k, model in enumerate(["LR", "RF"]):
    d = df[(df.model == model) & df.combo.isin(names)].set_index("combo").loc[names]
    x = np.arange(len(names)) + (k - 0.5) * w
    ax.bar(x, d.BalAcc, w, yerr=[d.BalAcc - d.ci_lo, d.ci_hi - d.BalAcc], capsize=3, label=model)
ax.axhline(0.5, color="gray", ls="--", lw=1); ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
ax.set_ylabel("Balanced Accuracy"); ax.set_ylim(0.3, 1.0); ax.legend(); ax.set_title("Signal combinations (LOSO, 95% bootstrap CI)")
plt.tight_layout(); plt.savefig(f"{a.out}/combos_bar.png", dpi=150)
print(f"\n저장: {a.out}/")