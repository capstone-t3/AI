"""
③ 깨끗한 윈도우에서 심박이 정말 도움이 되는가  +  ④ 품질 기반 융합 정책 비교
입력: wesad_features_with_hrv.csv (필터 후, HR/HRV 미달=NaN), wesad_window_meta.csv (ibi_valid_ratio)
      두 파일은 행 순서가 같아야 함. 같은 폴더에 두고 ▶ 실행 가능.
평가: LOSO(참가자 1명씩 제외), 참가자를 합친(pooled) BalAcc, 참가자 단위 부트스트랩 95% 구간.
주의: 하이퍼파라미터는 고정(LR C=1, RF 300그루). 튜닝은 하지 않음 -> 절대 수치보다 '정책 간 차이'를 본다.
      품질 기준을 0.7 미만으로 낮추려면 test_load.py를 기준을 바꿔 다시 추출해야 한다(미달 윈도우는 NaN이라서).
"""
import argparse, os, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, recall_score
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--feat", default=os.path.join(HERE, "wesad_features_with_hrv.csv"))
ap.add_argument("--meta", default=os.path.join(HERE, "wesad_window_meta.csv"))
ap.add_argument("--out", default=os.path.join(HERE, "out_exp3"))
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.RandomState(a.seed)

f = pd.read_csv(a.feat); m = pd.read_csv(a.meta)
assert len(f) == len(m) and (f.subject.values == m.subject.values).all() and (f.label.values == m.label.values).all()
y = (f.label == 2).astype(int).values; g = f.subject.values; subs = np.unique(g)
ACC_EDA = ["acc_mean", "acc_std", "acc_max", "eda_mean", "eda_std", "eda_slope"]
HR = ["hr_mean", "hr_std"]; HRV = ["rmssd"]
ok = f[["hr_mean", "hr_std", "rmssd"]].notna().all(axis=1).values   # 품질 통과(심박 사용 가능)
print(f"전체 {len(f)}개, 통과 {ok.sum()}개 (스트레스 {int((y[ok]==1).sum())} / 즐거움 {int((y[ok]==0).sum())})")

def mk(name):
    if name == "LR": return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
    return RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=a.seed, n_jobs=-1)

def loso_pred(model, cols, train_mask, eval_mask):
    """train_mask 윈도우로 학습, eval_mask 윈도우를 예측 (LOSO). 예측 없는 곳은 -1."""
    pred = -np.ones(len(y), dtype=int)
    for s in subs:
        te = (g == s) & eval_mask
        if te.sum() == 0: continue
        tr = (g != s) & train_mask
        if len(np.unique(y[tr])) < 2: continue
        c = mk(model).fit(f.loc[tr, cols], y[tr])
        pred[te] = c.predict(f.loc[te, cols])
    return pred

def bal(yt, p):
    return balanced_accuracy_score(yt, p) if len(np.unique(yt)) == 2 else np.nan

def boot_ci(fn):
    """참가자 단위 부트스트랩. fn(index_array) -> 값."""
    vals = []
    for _ in range(a.boot):
        pick = rng.choice(subs, len(subs), replace=True)
        idx = np.concatenate([np.where(g == s)[0] for s in pick])
        v = fn(idx)
        if not np.isnan(v): vals.append(v)
    return np.percentile(vals, [2.5, 97.5])

allm = np.ones(len(y), dtype=bool)
rows3, rows4 = [], []
for model in ["LR", "RF"]:
    # ---------- ③ 통과 윈도우만 사용 (학습도 통과 윈도우만) ----------
    print(f"\n===== [{model}] ③ 통과 윈도우 {ok.sum()}개에서 입력 비교 =====")
    preds3 = {}
    for name, cols in [("ACC+EDA", ACC_EDA), ("ACC+EDA+HR", ACC_EDA + HR), ("ACC+EDA+HR+HRV", ACC_EDA + HR + HRV), ("HR+HRV만", HR + HRV)]:
        p = loso_pred(model, cols, ok, ok); preds3[name] = p
        b = bal(y[ok], p[ok]); lo, hi = boot_ci(lambda i, p=p: bal(y[i][ok[i]], p[i][ok[i]]))
        print(f"  {name:16s} BalAcc {b:.3f}  (95% 구간 {lo:.2f}~{hi:.2f})")
        rows3.append({"model": model, "input": name, "BalAcc": b, "ci_lo": lo, "ci_hi": hi})
    d = lambda i: bal(y[i][ok[i]], preds3["ACC+EDA+HR"][i][ok[i]]) - bal(y[i][ok[i]], preds3["ACC+EDA"][i][ok[i]])
    dv = d(np.arange(len(y))); lo, hi = boot_ci(d)
    print(f"  차이(+HR − ACC+EDA) {dv:+.3f}  (95% 구간 {lo:+.2f}~{hi:+.2f})  -> 구간이 0을 포함하면 확정 못함")
    rows3.append({"model": model, "input": "diff(+HR - ACC+EDA)", "BalAcc": dv, "ci_lo": lo, "ci_hi": hi})

    # ---------- ④ 정책 비교 (전체 257개 평가) ----------
    pA = loso_pred(model, ACC_EDA, allm, allm)              # 항상 ACC+EDA (전체 윈도우로 학습)
    pH = loso_pred(model, ACC_EDA + HR, ok, ok)             # 통과 윈도우로 학습한 심박 모델
    pC = np.where(ok, pH, pA)                               # 통과 -> 심박 모델, 미달 -> ACC+EDA 모델
    cover = ok                                              # D: 미달이면 판단 보류
    print(f"\n===== [{model}] ④ 정책 비교 =====")
    res = {}
    def line(name, p, mask):
        yy, pp = y[mask], p[mask]
        b = bal(yy, pp); lo, hi = boot_ci(lambda i: bal(y[i][mask[i]], p[i][mask[i]]))
        sens = recall_score(yy, pp, pos_label=1); spec = recall_score(yy, pp, pos_label=0)
        print(f"  {name:34s} 커버리지 {mask.mean():.0%}  BalAcc {b:.3f} ({lo:.2f}~{hi:.2f})  스트레스 재현율 {sens:.2f}  비스트레스 재현율 {spec:.2f}")
        rows4.append({"model": model, "policy": name, "coverage": mask.mean(), "BalAcc": b, "ci_lo": lo, "ci_hi": hi, "recall_stress": sens, "recall_nonstress": spec})
    line("A 항상 ACC+EDA", pA, allm)
    line("C 통과->+HR, 미달->ACC+EDA", pC, allm)
    line("D 통과->+HR, 미달->보류 (통과만)", pH, ok)
    line("A를 D와 같은 윈도우(통과)에서", pA, ok)
    dd = lambda i: bal(y[i], pC[i]) - bal(y[i], pA[i])
    v = dd(np.arange(len(y))); lo, hi = boot_ci(dd)
    print(f"  차이 C − A (전체 윈도우)  {v:+.3f}  (95% 구간 {lo:+.2f}~{hi:+.2f})")
    rows4.append({"model": model, "policy": "diff C-A", "BalAcc": v, "ci_lo": lo, "ci_hi": hi})

pd.DataFrame(rows3).round(4).to_csv(f"{a.out}/exp3_clean_windows.csv", index=False)
pd.DataFrame(rows4).round(4).to_csv(f"{a.out}/exp4_policies.csv", index=False)

# 참가자별 통과 스트레스/즐거움 개수 (표본 점검용)
cnt = pd.DataFrame({"subject": g, "ok": ok, "y": y}).groupby("subject").apply(
    lambda d: pd.Series({"통과_스트레스": int(((d.ok) & (d.y == 1)).sum()), "통과_즐거움": int(((d.ok) & (d.y == 0)).sum()),
                         "전체_스트레스": int((d.y == 1).sum()), "전체_즐거움": int((d.y == 0).sum())}))
cnt.to_csv(f"{a.out}/pass_counts_by_subject.csv"); print("\n참가자별 통과 윈도우 수:\n", cnt.to_string())
print(f"\n저장: {a.out}/")