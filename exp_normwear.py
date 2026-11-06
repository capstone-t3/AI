"""
실험 7: NormWear 고정 임베딩 + LR 비교 (RF 기준 구성과 같은 조건)

WESAD 폴더(S2/S2.pkl 등이 있는 곳)에 exp_improve.py, exp_error_analysis.py, nw_smoke.py와 같이 두고 실행한다.
NormWear 폴더(저장소)와 가중치(.pth)가 필요하다. 둘 다 git에 올리지 않는다.

  python exp_normwear.py embed --weight normwear_pretrain_ckpt.pth   # 임베딩 추출 (CPU로 1시간 반 정도, 한 번만)
  python exp_normwear.py eval                                         # 저장한 임베딩으로 LOSO 평가와 비교
  python exp_normwear.py all --weight normwear_pretrain_ckpt.pth

[후속 탐색] 개인 보정 (평소 구간 임베딩을 참가자별로 평균내서 빼기)
  python exp_normwear.py embed_base      # 평소 윈도우 임베딩 추출 (CPU로 2~3시간 추정, 중간에 멈춰도 이어서 가능)
  python exp_normwear.py eval            # embbase_*.npz가 있으면 보정 비교가 표에 추가됨

설계 (결과를 보기 전에 고정한 것. 결과를 보고 바꾸지 말 것)
  - 윈도우: wesad_window_meta.csv의 257개와 같은 윈도우 (test_load.py와 같은 구간 자르기)
  - 입력: 손목 ACC 3축, EDA, BVP를 각각 65Hz로 맞춘 5채널. 6초(390샘플) 조각 10개로 나눠 임베딩
  - 임베딩: 패치 평균 -> 조각 평균. 윈도우 하나는 [5채널, 768]
  - 분류: 이어붙인 3840차원 / 채널 평균 768차원, 각각 StandardScaler + LR(class_weight=balanced), C=1 과 C=0.01
  - 평가: 참가자 단위 LOSO. 비교 기준은 기존 BC_hr RF(시드 5회 평균 확률)
  - 후보 조건: BalAcc 차이의 95% 구간 하한이 0 초과, 미탐과 오탐이 기준보다 0.05 넘게 나빠지지 않음
  - 입력 정규화는 하지 않음(원신호 그대로). NormWear README에 정규화 안내가 없어서 확인하지 못한 가정
"""
import argparse
import os
import re
import sys
import time

import numpy as np
import pandas as pd

SEG_LEN = 390      # NormWear 입력 단위 (65Hz에서 6초)
FS_NW = 65
WIN_SEC = 60
N_SEG = WIN_SEC * FS_NW // SEG_LEN   # 10
FS = {"ACC": 32, "EDA": 4, "BVP": 64}          # WESAD 손목(Empatica E4)
WIN = {k: v * WIN_SEC for k, v in FS.items()}  # test_load.py와 같은 윈도우 크기(샘플 수)
CHANNELS = 5       # ACC x,y,z + EDA + BVP
DIM = 768


# ------------------------------------------------------------------ 1단계: 임베딩 추출
def to65(x, fs):
    """[샘플, 채널] -> [채널, 65Hz 샘플]. 양끝 왜곡을 줄이려고 가장자리를 직선으로 이어 붙여 리샘플"""
    from scipy.signal import resample_poly
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return np.stack([resample_poly(x[:, c], FS_NW, fs, padtype="line") for c in range(x.shape[1])])


def embed(args):
    meta = pd.read_csv(args.meta_csv)
    _embed_rows(args, meta[["subject", "window_idx"]], "emb")


def embed_base(args):
    """평소(라벨 1, 순도 0.9 이상) 윈도우 임베딩. 개인 보정용이며 BC_hr의 평소 구간 정의와 같음"""
    import exp_error_analysis as ea
    fb = pd.read_csv(args.base_csv)
    b = fb[(fb.label == 1) & (fb.purity >= ea.BASE_PURITY)]
    print(f"평소 윈도우 {len(b)}개 (참가자 {b.subject.nunique()}명)")
    _embed_rows(args, b[["subject", "window_idx"]], "embbase")


def _embed_rows(args, rows, prefix):
    import pickle
    sys.path.insert(0, args.nw_parent)
    import torch
    from NormWear.main_model import NormWearModel

    meta = rows
    os.makedirs(args.out, exist_ok=True)
    model = NormWearModel(weight_path=args.weight, optimized_cwt=True)
    model.eval()
    dev = torch.device("cpu")
    only = set(args.only) if args.only else None

    for sid, m in meta.groupby("subject", sort=False):
        if only and sid not in only:
            continue
        path = os.path.join(args.out, f"{prefix}_{sid}.npz")
        if os.path.exists(path):
            print(f"{sid}: 이미 있음, 건너뜀")
            continue
        with open(os.path.join(args.wesad_dir, sid, f"{sid}.pkl"), "rb") as f:
            w = pickle.load(f, encoding="latin1")["signal"]["wrist"]
        idxs = m["window_idx"].astype(int).values
        embs, t0 = [], time.time()
        for k, i in enumerate(idxs):
            chans = []
            for key in ["ACC", "EDA", "BVP"]:
                x = to65(w[key][i * WIN[key]:(i + 1) * WIN[key]], FS[key])
                assert x.shape[1] == WIN_SEC * FS_NW, f"{sid} 윈도우 {i} {key} 길이 {x.shape}"
                chans.append(x)
            X = np.concatenate(chans, axis=0)                                  # [5, 3900]
            segs = np.ascontiguousarray(
                X.reshape(CHANNELS, N_SEG, SEG_LEN).transpose(1, 0, 2)).astype(np.float32)  # [10, 5, 390]
            with torch.no_grad():
                out = model.get_embedding(torch.from_numpy(segs), sampling_rate=FS_NW, device=dev)
            assert not torch.isnan(out).any(), f"{sid} 윈도우 {i}에서 NaN"
            embs.append(out.mean(dim=2).mean(dim=0).numpy())                   # 패치 평균 -> 조각 평균 = [5, 768]
            if (k + 1) % 5 == 0 or k + 1 == len(idxs):
                el = time.time() - t0
                print(f"{sid}: {k + 1}/{len(idxs)} 윈도우 ({el / (k + 1):.1f}초/윈도우)", flush=True)
        np.savez(path, emb=np.stack(embs), window_idx=idxs)
        print(f"{sid} 저장: {path}")


# ------------------------------------------------------------------ 2단계: LOSO 평가와 비교
def loso_lr(F, y, g, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.zeros(len(y))
    for s in np.unique(g):
        te = g == s
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
        m.fit(F[~te], y[~te])
        p[te] = m.predict_proba(F[te])[:, 1]
    return p


def load_embeddings(args, task):
    E = np.full((len(task), CHANNELS, DIM), np.nan, dtype=np.float32)
    key = {(s, int(i)): r for r, (s, i) in enumerate(zip(task.subject.values, task.window_idx.values))}
    for sid in np.unique(task.subject.values):
        z = np.load(os.path.join(args.out, f"emb_{sid}.npz"))
        for e, i in zip(z["emb"], z["window_idx"]):
            E[key[(sid, int(i))]] = e
    missing = int(np.isnan(E).any(axis=(1, 2)).sum())
    assert missing == 0, f"임베딩이 없는 윈도우 {missing}개 (embed 단계가 끝까지 안 돌았을 수 있음)"
    return E


def evaluate(args):
    import exp_improve as ei
    import exp_error_analysis as ea

    ei.TREES = args.trees
    seeds = list(range(args.seeds))
    fb, task, y, g, hr_ok, hrdf = ei.base_inputs(args)
    print(f"분류 대상 윈도우 {len(task)}개 (스트레스 {int(y.sum())} / 즐거움 {int((1 - y).sum())})")
    E = load_embeddings(args, task)

    # 기준: 기존 BC_hr (RF), 참고: A 보정 없음 (ACC+EDA, RF) -> NormWear 입력은 개인 보정이 없으므로 같이 본다
    Xbc = ea.corrected_X(task, ea.eda_baseline_means(fb)).values
    row_bc, p_bc = ei.run_config("BC_hr 기준 (RF, 보정+심박)", task, y, g, Xbc, hr_ok, hrdf, True, seeds)
    row_a, p_a = ei.run_config("A 참고 (RF, ACC+EDA, 보정 없음)", task, y, g,
                               task[ea.BASE].values, hr_ok, hrdf, False, seeds)
    rows, probs = [row_bc, row_a], {row_bc["구성"]: p_bc, row_a["구성"]: p_a}

    F_cat, F_mean = E.reshape(len(task), -1), E.mean(axis=1)
    for fname, F in [("채널 이어붙임 3840", F_cat), ("채널 평균 768", F_mean)]:
        for C in [1.0, 0.01]:
            name = f"NormWear {fname} + LR(C={C:g})"
            p = loso_lr(F, y, g, C)
            r = {"구성": name, **ei.metrics(task, y, p), "BalAcc_sd(시드)": np.nan}
            rows.append(r)
            probs[name] = p

    # [후속 탐색] 개인 보정: 각 참가자의 평소 윈도우 임베딩 평균을 빼 준다 (BC_hr의 EDA 보정과 같은 발상)
    # 결과를 본 뒤에 추가한 비교라서 채택 근거로는 쓰지 않고 후속 탐색으로만 보고한다.
    corr_pairs = []
    subs = np.unique(g)
    have_base = all(os.path.exists(os.path.join(args.out, f"embbase_{s}.npz")) for s in subs)
    if have_base:
        Bm = {s: np.load(os.path.join(args.out, f"embbase_{s}.npz"))["emb"].mean(axis=0) for s in subs}
        Fc = (E - np.stack([Bm[s] for s in g]).astype(np.float32)).reshape(len(task), -1)
        for C in [1.0, 0.01]:
            name = f"[후속] NormWear 개인 보정 + 이어붙임 3840 + LR(C={C:g})"
            p = loso_lr(Fc, y, g, C)
            rows.append({"구성": name, **ei.metrics(task, y, p), "BalAcc_sd(시드)": np.nan})
            probs[name] = p
            corr_pairs.append((f"NormWear 채널 이어붙임 3840 + LR(C={C:g})", name, C))
    else:
        print("평소 구간 임베딩(embbase_*.npz)이 없어 개인 보정 비교는 건너뜀 (python exp_normwear.py embed_base 로 만들 수 있음)")

    ei.show(rows, probs, row_bc["구성"], g, y, args.boot,
            "NormWear 임베딩 + LR vs 기준", "out_normwear.csv", args.out)

    if corr_pairs:
        print("개인 보정 효과 (보정 없음 -> 보정, 같은 C끼리, 참가자 단위 부트스트랩)")
        rng = np.random.default_rng(1)
        for a, b, C in corr_pairs:
            d, lo, hi = ei.boot_delta(g, y, probs[a], probs[b], args.boot, rng)
            print(f"  C={C:g}: {d:+.3f} ({lo:+.3f}~{hi:+.3f})")
        print()

    # 사전에 정한 후보 조건 점검
    print("후보 조건 점검 (BalAcc 차이 구간 하한 > 0, 미탐과 오탐이 기준보다 0.05 넘게 나빠지지 않음)")
    for r in rows[2:]:
        lo = float(re.search(r"\(([+-]?\d+\.\d+)~", r["Δ(기준대비)"]).group(1))
        ok = lo > 0 and r["미탐"] <= row_bc["미탐"] + 0.05 and r["오탐"] <= row_bc["오탐"] + 0.05
        print(f"  {r['구성']}: 구간 하한 {lo:+.3f} -> {'후보 조건 충족' if ok else '충족 못함 (기준 유지)'}")
    print("※ 같은 데이터에서 여러 개를 본 비교라, 하나만 충족해도 우연일 수 있음. 기준(RF)과 비교한 결과를 모두 보고할 것.")
    print("※ [후속] 항목은 결과를 본 뒤에 추가한 탐색이라 채택 근거로 쓰지 않음.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["embed", "embed_base", "eval", "all"])
    ap.add_argument("--wesad_dir", default=".")
    ap.add_argument("--weight", default="normwear_pretrain_ckpt.pth")
    ap.add_argument("--nw_parent", default=os.path.dirname(os.path.abspath(__file__)),
                    help="NormWear 폴더가 들어 있는 폴더")
    ap.add_argument("--out", default="out_normwear")
    ap.add_argument("--only", nargs="*", default=None, help="embed를 일부 참가자만 (테스트용, 예: --only S2)")
    ap.add_argument("--base_csv", default="out_exp_personal/features_with_baseline.csv")
    ap.add_argument("--hrv_csv", default="wesad_features_with_hrv.csv")
    ap.add_argument("--meta_csv", default="wesad_window_meta.csv")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--trees", type=int, default=300)
    args = ap.parse_args()
    if args.step in ("embed", "all"):
        embed(args)
    if args.step == "embed_base":
        embed_base(args)
    if args.step in ("eval", "all"):
        evaluate(args)


if __name__ == "__main__":
    main()