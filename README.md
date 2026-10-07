# 상태 분류 연구 (WESAD, 소재희)

WESAD 손목 센서(ACC·EDA·BVP)로 스트레스 vs 즐거움을 구분하는 실험.
평가: LOSO(참가자 단위 교차검증), BalAcc·AUC, 참가자 단위 부트스트랩 95% 구간.

## 주의
- so 브랜치에 올린 이전 결과는 BVP 품질 문제(스트레스 윈도우 71%가 박동 검출 불량)를
  확인하기 전에 만든 것이라 폐기하고, 필터 적용 후 결과로 교체했다.
- 필터 적용 전 심박 피처(hr_mean, hr_std, rmssd)는 사용하지 않는다.
- 원본 WESAD 데이터는 올리지 않는다. 공식 사이트에서 받아 이 폴더에
  S2/S2.pkl 형태로 두면 된다.

## 실행 순서
1. `test_load.py` : 피처 추출 (60초 윈도우)
2. 실험 스크립트 실행 (아래 표)

## 파일 설명
| 파일 | 내용 | 결과 폴더 |
|---|---|---|
| test_load.py | ACC·EDA·BVP → 윈도우 피처. BVP는 박동 간격(IBI) 필터 후 HR/HRV 계산, 유효 박동 70% 미만이면 NaN | - |
| wesad_features_with_hrv.csv | test_load.py 출력. 9피처 + subject + label (BVP 품질 미달 윈도우는 NaN) | - |
| wesad_window_meta.csv | 같은 행 순서의 진단 정보(라벨 순도, 유효 박동 비율) | - |
| wesad_stress_amusement_features.csv | ACC+EDA 6피처 (257윈도우) | - |
| exp1_model_comparison.py | 실험 1: 모델 비교 (LR/SVM/RF/부스팅) | out_exp1, out_exp1_acceda |
| exp2_signal_combination_v2.py | 실험 2: 신호 조합 (ACC/EDA/HR/HRV), 품질 정책 포함 | out_exp2 |
| exp3_quality_fusion.py | 깨끗한 윈도우 비교 및 품질 기반 융합 정책 | out_exp3 |
| exp_window_length.py | 윈도우 길이 비교 (15/30/60/120초) | out_exp_window |
| check_bvp.py, check_meta.py | BVP 품질, 메타 점검용 | - |


