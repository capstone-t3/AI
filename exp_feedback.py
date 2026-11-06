"""
실험 9: 보호자 피드백으로 아이별 판정 기준(임계값)을 온라인으로 조정하는 시뮬레이션 (강화학습의 가장 단순한 형태: 부분 피드백 밴딧)

배경
  - 실험 5에서 오류가 소수 참가자에게 몰렸다 (S6, S13: 즐거움을 스트레스로 / S2, S14: 스트레스를 놓침).
  - 앱에는 보호자 피드백이 쌓인다: 알림이 왔을 때 '힘들어 보여요 / 아니에요'(오알림).
  - 알림이 안 간 구간(미탐)은 피드백이 오지 않는다 -> 오알림 피드백만 쓰면 기준이 계속 올라가 미탐이 늘 수 있다.
    보호자에게 따로 묻는 것은 알림 피로를 만들기 때문에 하지 않는다. 대신 두 가지 장치를 비교한다.
      (1) 임계값을 올릴 수 있는 폭을 제한 (theta_max)
      (2) 보호자가 '알림은 없었는데 아이가 힘들어 보였다'고 스스로 기록하는 경우(기록 화면의 '놓친 순간 표시')를 반영.
          보호자가 이 기록을 남길 확률 q는 알 수 없으므로 q를 0 / 작게 / 크게 바꿔 가며 민감도를 본다.

시뮬레이션 설정
  - 입력: BC_hr의 LOSO 확률(새로운 사람에게 낸 확률. 시드 평균)과 실제 라벨
  - 참가자마다 윈도우를 복원추출해 길이 T의 사용 기록(스트림)을 만든다 (같은 사람의 윈도우는 서로 바꿔 쓸 수 있다고 가정)
  - 정책
      고정 0.5                  : 지금 방식
      온라인(q)                 : 시작 임계값 0.5. 알림이 갔는데 오알림 피드백이 오면 임계값을 eta만큼 올림.
                                  알림이 없었는데 힘들었던 순간을 보호자가 확률 q로 직접 기록하면 eta만큼 내림 (보호자에게 묻지 않음).
                                  --ipw 를 주면 q를 알고 있다고 가정하고 (eta/q, 최대 cap)만큼 내림 (민감도 확인용)
      상한(사후 최적, 현실에는 없음) : 그 사람의 라벨을 다 보고 고른 고정 임계값 (개인화로 얻을 수 있는 최대치)
  - 평가: 워밍업 이후 구간의 미탐/오탐 -> 참가자별 BalAcc -> 참가자 평균. 고정 0.5 대비 차이는 참가자 단위 부트스트랩 95% 구간
  - 안전장치: 임계값은 [theta_min, theta_max] 안에서만 움직임

한계 (보고서에 그대로 쓸 것)
  - 보호자 피드백은 시뮬레이션이다. 실제 피드백의 오류(잘못된 응답), 응답 피로, 아이 상태의 시간 변화는 반영하지 않았다.
  - 윈도우를 복원추출한 것은 가정이다. 참가자당 윈도우가 6~12개뿐이다.

  python exp_feedback_sim.py                 # 확률을 새로 계산 (시드 3개, 몇 분)
  python exp_feedback_sim.py --reuse         # 저장된 확률 사용
"""
import argparse
import os

import numpy as np
import pandas as pd

import exp_error_analysis as ea
import exp_improve as ei


def simulate_stream(p, y, rng, T, policy, q, eta, cap, t_min, t_max, ipw=False):
    """한 참가자의 한 스트림. 반환: 워밍업 전체의 (알림 여부, 라벨) 기록과 최종 임계값"""
    theta = 0.5
    idx = rng.integers(0, len(p), size=T)
    alerts = np.zeros(T, dtype=bool)
    for t, i in enumerate(idx):
        alert = p[i] >= theta
        alerts[t] = alert
        if policy == "online":
            if alert and y[i] == 0:                       # 오알림 피드백('아니에요')
                theta += eta
            elif (not alert) and y[i] == 1 and q > 0 and rng.random() < q:   # 보호자의 자발적 '놓친 순간' 기록
                theta -= min(eta / q, cap) if ipw else eta
            theta = min(max(theta, t_min), t_max)
    return alerts, y[idx], theta


def subject_rates(alerts, ys, warm):
    a, yy = alerts[:, warm:], ys[:, warm:]
    stress, amus = (yy == 1), (yy == 0)
    miss = ((~a) & stress).sum() / max(stress.sum(), 1)
    fp = (a & amus).sum() / max(amus.sum(), 1)
    return miss, fp


def fixed_rates(p, y, th):
    pred = p >= th
    return ((~pred) & (y == 1)).sum() / max((y == 1).sum(), 1), (pred & (y == 0)).sum() / max((y == 0).sum(), 1)


def boot(vals_ref, vals_new, n_boot, rng):
    n = len(vals_ref)
    d = np.array([np.mean(vals_new[ii] - vals_ref[ii]) for ii in (rng.integers(0, n, n) for _ in range(n_boot))])
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_csv", default="out_exp_personal/features_with_baseline.csv")
    ap.add_argument("--hrv_csv", default="wesad_features_with_hrv.csv")
    ap.add_argument("--meta_csv", default="wesad_window_meta.csv")
    ap.add_argument("--out", default="out_improve")
    ap.add_argument("--seeds", type=int, default=3, help="LOSO 확률을 만들 때 시드 수")
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--reuse", action="store_true", help="저장된 확률(out/bc_hr_proba.csv) 사용")
    ap.add_argument("--T", type=int, default=300, help="스트림 길이(알림 판단 횟수)")
    ap.add_argument("--warm", type=int, default=100, help="워밍업(평가에서 제외)")
    ap.add_argument("--R", type=int, default=100, help="참가자당 스트림 반복 수")
    ap.add_argument("--eta", type=float, default=0.01)
    ap.add_argument("--cap", type=float, default=0.05)
    ap.add_argument("--q", type=float, nargs="+", default=[0.0, 0.05, 0.2],
                    help="놓친 순간을 보호자가 스스로 기록할 확률(미탐 한 번당). 모르는 값이라 여러 개로 민감도 확인")
    ap.add_argument("--ipw", action="store_true", help="q를 안다고 가정하고 eta/q로 가중 (민감도 확인용)")
    ap.add_argument("--theta_min", type=float, default=0.3)
    ap.add_argument("--theta_max", type=float, default=0.7)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--hard", nargs="*", default=["S6", "S13", "S2", "S14"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    path = os.path.join(args.out, "bc_hr_proba.csv")
    if args.reuse and os.path.exists(path):
        df = pd.read_csv(path)
    else:
        ei.TREES = args.trees
        fb, task, y, g, hr_ok, hrdf = ei.base_inputs(args)
        X = ea.corrected_X(task, ea.eda_baseline_means(fb)).values
        _, p = ei.run_config("BC_hr", task, y, g, X, hr_ok, hrdf, True, list(range(args.seeds)))
        df = pd.DataFrame({"subject": g, "window_idx": task.window_idx.values, "y": y, "p": p})
        df.to_csv(path, index=False)
        print(f"BC_hr LOSO 확률 저장: {path}")
    subs = list(pd.unique(df.subject))
    P = {s: df[df.subject == s].p.values for s in subs}
    Y = {s: df[df.subject == s].y.values for s in subs}
    print(f"참가자 {len(subs)}명, 윈도우 {len(df)}개")

    rng = np.random.default_rng(0)
    res = {}      # 정책 -> 참가자별 (미탐, 오탐, 최종 임계값)

    res["고정 0.5 (지금 방식)"] = {s: (*fixed_rates(P[s], Y[s], 0.5), 0.5) for s in subs}

    grid = np.arange(0.3, 0.801, 0.05)
    best = {}
    for s in subs:
        sc = [1 - sum(fixed_rates(P[s], Y[s], th)) / 2 for th in grid]
        best[s] = grid[int(np.argmax(sc))]
    res["상한: 사후 최적 고정(현실에 없음)"] = {s: (*fixed_rates(P[s], Y[s], best[s]), best[s]) for s in subs}

    for q in args.q:
        name = f"온라인 (자발적 기록률 q={q:g})"
        res[name] = {}
        for s in subs:
            ms, fs, ths = [], [], []
            for _ in range(args.R):
                a, yy, th = simulate_stream(P[s], Y[s], rng, args.T, "online", q, args.eta, args.cap,
                                            args.theta_min, args.theta_max, args.ipw)
                m, f = subject_rates(a[None, :], yy[None, :], args.warm)
                ms.append(m); fs.append(f); ths.append(th)
            res[name][s] = (np.mean(ms), np.mean(fs), np.mean(ths))

    ref = "고정 0.5 (지금 방식)"
    bal = {k: np.array([1 - (v[s][0] + v[s][1]) / 2 for s in subs]) for k, v in res.items()}
    brng = np.random.default_rng(1)
    rows = []
    for k, v in res.items():
        miss = np.mean([v[s][0] for s in subs]); fp = np.mean([v[s][1] for s in subs])
        r = {"정책": k, "참가자 평균 BalAcc": bal[k].mean(), "미탐": miss, "오탐": fp,
             "최종 임계값 평균": np.mean([v[s][2] for s in subs])}
        if k == ref:
            r["Δ(고정 0.5 대비)"] = "-"
        else:
            d, lo, hi = boot(bal[ref], bal[k], args.boot, brng)
            r["Δ(고정 0.5 대비)"] = f"{d:+.3f} ({lo:+.3f}~{hi:+.3f})"
        rows.append(r)
    out = pd.DataFrame(rows)
    pd.options.display.float_format = "{:.3f}".format
    pd.options.display.width = 220
    print("\n=== 피드백 기반 온라인 임계값 조정 (시뮬레이션) ===")
    print(out.to_string(index=False))
    out.to_csv(os.path.join(args.out, "out_feedback_sim.csv"), index=False, encoding="utf-8-sig")

    hard = [s for s in args.hard if s in subs]
    if hard:
        print("\n오류가 몰렸던 참가자 (미탐 / 오탐)")
        t = pd.DataFrame({"참가자": hard})
        for k in res:
            t[k] = [f"{res[k][s][0]:.2f} / {res[k][s][1]:.2f}" for s in hard]
        print(t.to_string(index=False))
        t.to_csv(os.path.join(args.out, "out_feedback_sim_hard.csv"), index=False, encoding="utf-8-sig")
    print("\n※ 보호자 피드백과 스트림은 시뮬레이션이며, 참가자당 윈도우 수가 적다. 상한 행은 사후 최적이라 현실에서 얻을 수 없다.")
    print("※ q=0 은 오알림 피드백만 쓰는 경우. 미탐이 늘어나는지, 임계값 상한(theta_max)이 그것을 얼마나 막는지 확인하는 용도.")
    print("※ q는 실제 앱에서 알 수 없는 값이라 결과는 q에 따른 민감도로 읽을 것.")


if __name__ == "__main__":
    main()