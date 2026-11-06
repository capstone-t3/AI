"""
NormWear 동작 확인용 (WESAD 한 명, 스트레스 구간 60초 한 윈도우)

하는 일
  1) S{N}.pkl에서 라벨 2(스트레스)가 60초 이상 이어지는 첫 구간을 찾는다
  2) 손목 ACC(3축), EDA, BVP를 각각 65Hz로 맞춘다 (NormWear 기준 샘플링)
  3) 6초(390샘플) 조각 10개로 나눠 get_embedding에 넣는다
  4) 출력 모양과 걸린 시간을 보여 준다

준비
  - NormWear 저장소를 clone: git clone https://github.com/Mobile-Sensing-and-UbiComp-Laboratory/NormWear
    (이 파일 옆 폴더에 두고, 폴더 이름은 NormWear 그대로 둔다)
  - 가중치(.pth)를 GitHub Release v1.0.0-alpha 또는 Hugging Face에서 받는다
  - pip install torch torchaudio timm transformers scipy numpy

실행 (WESAD 폴더 안에서)
  python nw_smoke.py --wesad_dir . --subject S2 --weight 가중치경로.pth
  가중치 없이 모양만 보려면 --weight 를 빼면 된다 (임베딩 값은 의미 없음)
"""
import argparse, os, pickle, time, sys
import numpy as np
from scipy.signal import resample

SEG_SEC = 6          # NormWear 입력 단위: 390샘플 @65Hz = 6초
FS_NW = 65
SEG_LEN = 390
WIN_SEC = 60
FS = {"ACC": 32, "EDA": 4, "BVP": 64}   # WESAD 손목(Empatica E4)
FS_LABEL = 700


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def first_run(label, value, min_sec):
    """라벨이 value로 min_sec초 이상 이어지는 첫 구간의 시작 초"""
    m = (label == value).astype(int)
    d = np.diff(np.r_[0, m, 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    for s, e in zip(starts, ends):
        if (e - s) / FS_LABEL >= min_sec:
            return s / FS_LABEL
    return None


def cut_to_65(sig, fs, t0, dur):
    """신호를 [t0, t0+dur)초만 잘라 65Hz로 리샘플. 반환 [dur*65] (채널별 1D)"""
    a, b = int(t0 * fs), int((t0 + dur) * fs)
    x = np.asarray(sig[a:b], dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    out = [resample(x[:, c], int(dur * FS_NW)) for c in range(x.shape[1])]
    return np.stack(out)  # [채널, dur*65]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wesad_dir", default=".")
    ap.add_argument("--subject", default="S2")
    ap.add_argument("--weight", default="")
    ap.add_argument("--nw_parent", default=os.path.dirname(os.path.abspath(__file__)),
                    help="NormWear 폴더가 들어 있는 폴더")
    ap.add_argument("--label", type=int, default=2, help="2=스트레스, 3=즐거움")
    args = ap.parse_args()

    sys.path.insert(0, args.nw_parent)
    import torch
    from NormWear.main_model import NormWearModel

    d = load(os.path.join(args.wesad_dir, args.subject, f"{args.subject}.pkl"))
    w = d["signal"]["wrist"]
    label = np.asarray(d["label"]).ravel()
    t0 = first_run(label, args.label, WIN_SEC)
    if t0 is None:
        print("해당 라벨이 60초 이상 이어지는 구간이 없음"); return
    print(f"{args.subject}: 라벨 {args.label} 구간 시작 {t0:.1f}초부터 60초 사용")

    chans = []
    names = []
    for key in ["ACC", "EDA", "BVP"]:
        x = cut_to_65(w[key], FS[key], t0, WIN_SEC)
        for c in range(x.shape[0]):
            chans.append(x[c]); names.append(f"{key}{c}")
    X = np.stack(chans)                       # [5, 3900]
    n_seg = WIN_SEC // SEG_SEC
    segs = np.ascontiguousarray(
        X.reshape(X.shape[0], n_seg, SEG_LEN).transpose(1, 0, 2))     # [10, 5, 390]
    print("채널:", names, "| 조각 입력 모양:", segs.shape)

    model = NormWearModel(weight_path=args.weight, optimized_cwt=True)
    model.eval()
    t = time.time()
    with torch.no_grad():
        out = model.get_embedding(torch.from_numpy(segs.astype(np.float32)),
                                  sampling_rate=FS_NW, device=torch.device("cpu"))
    print(f"임베딩 출력 모양 [조각, 채널, 패치, 768]: {tuple(out.shape)}  ({time.time()-t:.1f}초, CPU)")
    emb = out.mean(dim=2)                     # 패치 평균 -> [10, 5, 768]
    win_emb = emb.mean(dim=0)                 # 조각 평균 -> [5, 768]
    print("윈도우 하나의 채널별 임베딩:", tuple(win_emb.shape),
          "| 이어붙이면", win_emb.numel(), "차원, 채널 평균이면 768차원")
    print("NaN 여부:", bool(torch.isnan(out).any()))


if __name__ == "__main__":
    main()