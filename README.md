# 상태 분류 (WESAD, 소재희)

WESAD 손목 센서(ACC·EDA·BVP)로 스트레스 vs 즐거움을 구분하는 실험.
평가: LOSO(참가자 단위 교차검증), BalAcc·AUC, 참가자 단위 부트스트랩 95% 구간.

## 최종 모델 (통합용)
- 구성: ACC+EDA RF를 모든 윈도우에 쓰고, 심박 품질(0.7 이상)을 통과한 윈도우는 심박 RF를 추가. EDA는 아이의 평소 구간 평균으로 보정. RF 300그루, 임계값 0.5.
- 성능(LOSO, 시드 5회 평균): BalAcc 0.861, 미탐 약 13%, 오탐 약 15%. 전체 데이터로 학습한 모델의 점수가 아니라 LOSO 결과임.
- 학습/저장: `python train_final.py` → `model/final_model.joblib`
- 사용: `predict.py`의 `StressModel.predict(window, baseline)` → `prob_stress`, `alert`
  (입력: acc_mean, acc_std, acc_max, eda_mean, eda_std, eda_slope, 심박 hr_mean, hr_std. 심박 품질 미달이면 None)
- 미확정: 갤럭시 워치 데이터로 같은 특징을 뽑는 방법, 평소 구간 정의(아직 합의 전)

## 주의
- so 브랜치에 올린 이전 결과는 BVP 품질 문제(스트레스 윈도우 71%가 박동 검출 불량)를
  확인하기 전에 만든 것이라 폐기하고, 필터 적용 후 결과로 교체했다.
- 필터 적용 전 심박 피처(hr_mean, hr_std, rmssd)는 사용하지 않는다.
- 원본 WESAD 데이터는 올리지 않는다. 공식 사이트에서 받아 이 폴더에
  S2/S2.pkl 형태로 두면 된다.

## 실행 순서
1. test_load.py : 피처 추출 (60초 윈도우)
2. exp1, exp2, exp3_quality_fusion, exp_window_length, exp_personalization 실행
3. exp_error_analysis.py : 위 실험이 만든 CSV를 입력으로 사용 (exp_personalization 이후에 실행)
4. exp_improve.py : exp_error_analysis.py를 import해서 사용하므로 같은 폴더에 두고 실행
   (python exp_improve.py all, 또는 step0 / h2 / h3 / thr / h1을 따로 실행)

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
| exp_personalization.py | 개인 baseline 보정 비교. 평상시(라벨 1) 윈도우의 평균(또는 z-score)으로 각 참가자 값을 보정한 뒤 스트레스 vs 즐거움 분류 성능 비교. 보정은 EDA만 / ACC만 / 전부, 평상시 전체 vs 처음 k개(3, 5, 10)로 비교 | out_exp_personal |
| exp_error_analysis.py | 오분류 분석. 보정 없음 / EDA 평상시 평균 보정 / BVP 품질 정책 / 둘 다 결합한 4개 구성에서 미탐·오탐, 참가자별 오류, 윈도우 유형별(움직임, 품질, 라벨 순도) 오류율을 비교. 이전 실험의 출력 CSV를 입력으로 사용 | out_exp_error |
| exp_improve.py | 개선 실험. RF 고정, 시드 5회 반복, 기준(EDA 평균 보정 + BVP 품질 정책) 대비 BalAcc 차이를 참가자 단위 부트스트랩으로 비교. step0=기준 재현 확인, h2=보정 방식(평균/중앙값, 평소 전부/앞 5개), h3=개인 점수 이동, thr=판정 임계값 곡선, h1=심박 품질 민감도 확인(0.7은 팀 합의 값이라 고정, 참고용) | out_improve |
| exp_normwear.py, nw_smoke.py | 실험 7: NormWear 임베딩(고정) + LR. 가중치와 저장소는 올리지 않음 (공식 릴리스에서 받아 같은 폴더에 둠) | out_normwear |
| exp_distill.py | 실험 8: 경량화 증류 (교사 BC_hr → 작은 학생). 크기·속도 비교 | out_improve |
| exp_feedback.py | 실험 9: 보호자 피드백으로 임계값을 조정하는 시뮬레이션 | out_improve |
| exp_distill_perf.py | 실험 10: 성능 향상 목적의 증류 (NormWear·앙상블 교사) | out_improve |
| train_final.py, predict.py | 최종 모델 학습·저장, 윈도우 1개 추론 | model |

## 결과 요약
정리 문서 : https://app.notion.com/p/3d5c999edbf580f48709cfdb8a92e015?t=3d90c0007e4f80f1ae5d00a930317588
* 실험 1 (모델 비교, ACC+EDA): RF·SVM·LR 사이의 성능 차이는 확정하지 못함. 부스팅 계열은 유의하게 낮음.
* 실험 2 (신호 조합): ACC가 가장 효율적인 단일 신호. 심박(HR)은 BVP 품질이 좋은 구간에서만 더하는 정책으로 개선되는 방향(RF는 유의, LR은 확정 못함). HRV(rmssd)는 효과 없음.
* 실험 3 (윈도우 길이): 15~60초 사이 성능 차이는 확정하지 못함. 120초는 RF에서만 유의하게 낮음.
* 실험 4 (개인 보정): EDA를 평상시 평균으로 빼는 보정이 개선되는 방향(LR에서 유의, RF는 확정 못함). ACC 보정은 두 모델에서 성능이 떨어짐.
* 실험 5 (오분류 분석): 오류는 움직임이 작은 스트레스를 놓치는 경우와 소수 참가자(S6, S13 등)에 몰린 오판으로 모임. EDA 평균 보정과 BVP 품질 정책을 함께 쓴 구성의 오류가 가장 적었음(탐색 분석이며 구간 미계산).
* 실험 6 (개선 실험): 보정 방식, 개인 점수 이동 모두 기준(BalAcc 0.861)과의 차이를 확정하지 못해(95% 구간이 0 포함) 기준 구성을 유지함. 중앙값 보정은 미탐이 줄고 오탐이 늘어 오류 균형만 바뀜. 심박을 쓰지 않으면 성능이 유의하게 낮아짐(−0.052). 판정 임계값을 낮추면 미탐은 줄고 오탐은 늘며, 값은 서비스에서 어느 오류가 더 해로운지로 정해야 함(같은 15명에서 최고점을 고르지 않음).
* 실험 7 (NormWear): 고정 임베딩 + LR은 기준 RF(0.861)보다 낮은 경향(0.745~0.842, 확정은 채널 평균 C=1만). 평소 구간 임베딩을 빼는 개인 보정을 더하면 0.875까지 올랐으나 기준과의 차이는 확정하지 못함. RF 유지.
* 실험 8 (경량화 증류): 학생 모델 크기가 약 2MB에서 1.5~25KB로 줄었지만, 성능이 기준과 같다고는 확정하지 못함. LR 학생이 가장 근접.
* 실험 9 (피드백 시뮬레이션): 개인별 임계값을 쓰면 이론상 상한g이 +0.071. 오알림 피드백만 쓰면 개선이 없고, 보호자가 놓친 순간을 기록하는 경우(q=0.2)에만 +0.032로 확정. 보호자 응답은 시뮬레이션 가정임.
* 실험 10 (성능 증류): 증류한 학생 6개 모두 직접 학습한 같은 학생보다 점수가 낮았고(−0.014 ~ −0.059), 도움이 된다고 확정한 것은 없음. 앙상블 교사(RF+NormWear)가 BalAcc 0.895로 가장 높았으나 기준(0.861)과의 차이는 확정하지 못함(−0.015 ~ +0.089).
* 결론: 기준 구성(BC_hr RF)을 최종 모델로 확정.
