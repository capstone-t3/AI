"""
기준(임계값)별로 미탐/오탐이 어떻게 달라지는지 표로 본다. (참고용 기술 통계. 같은 15명에서 최고점을 고르는 용도가 아님)

입력: WESAD 폴더의 out_improve/bc_hr_proba.csv  (열: subject, window_idx, y, p / 새로운 사람에게 낸 LOSO 확률)
  python thresholds_table.py
  python thresholds_table.py out_improve/bc_hr_proba.csv
"""
import sys

import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "out_improve/bc_hr_proba.csv"
df = pd.read_csv(path)
y, p = df["y"].values, df["p"].values
n1, n0 = int((y == 1).sum()), int((y == 0).sum())
print(f"윈도우 {len(df)}개 (스트레스 {n1} / 즐거움 {n0}), 참가자 {df['subject'].nunique()}명")
print(f"{'기준':>5} {'스트레스 중 기준 이상(=잡은 비율)':>30} {'즐거움 중 기준 이상(=잘못 울린 비율)':>34}")
for th in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    hit = ((p >= th) & (y == 1)).sum() / n1
    fp = ((p >= th) & (y == 0)).sum() / n0
    print(f"{th:>5.1f} {hit:>30.1%} {fp:>34.1%}")
print("\n읽는 법: 기준을 올릴수록 잘못 울리는 비율은 줄지만 스트레스를 놓치는 비율이 늘어난다.")
print("record 기준(낮게)은 '녹음을 켜는 기준', alert 기준(높게)은 '보호자에게 알리는 기준'이다.")
print("※ 이 확률은 60초 윈도우 단위라서, 실제 서비스에서 연속으로 판정할 때의 지연과 오녹음 횟수는 따로 측정해야 한다.")
