import pandas as pd
m = pd.read_csv("wesad_window_meta.csv")
m["bad"] = m["ibi_valid_ratio"] < 0.7
print("라벨별 품질 미달 비율:\n", m.groupby("label")["bad"].mean().round(2))
print("\n유효 박동 비율 분포:\n", m["ibi_valid_ratio"].describe().round(2))
print("\n기준을 0.5로 낮추면 통과 비율:", (m["ibi_valid_ratio"] >= 0.5).mean().round(2))