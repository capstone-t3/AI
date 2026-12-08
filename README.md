# 개인화 생체신호 기반 실시간 스트레스 탐지 AI

## 1. 프로젝트 개요

자폐 스펙트럼 장애 아동의 생체신호를 기반으로 스트레스 상태를 실시간으로 탐지하고 보호자에게 알림을 제공하기 위한 개인화 AI 모델을 개발한다.

개인별 생체신호 특성 차이를 고려하여 이상탐지 기반 스트레스 모델을 구축하고, 정상 상태 데이터의 자동 수집을 통해 점진적으로 개인화하는 방식을 적용하였다.

## 2. 사용 데이터셋

| 데이터셋 | 활용 목적 |
|---|---|
| WESAD | 스트레스 탐지 모델 개발 및 성능 평가 |
| PhysioNet | 운동 상태 분류 모델 학습 및 평가 |
| AKTIVES | 아동 생체신호 데이터 적용 가능성 검토 |
| Galaxy Watch 실측 데이터 | 실제 웨어러블 환경에서의 외부 평가 |

## 3. 생체신호 전처리 및 특징 추출

스트레스 탐지는 60초 단위, 운동 상태 분류는 10초 단위의 윈도우를 사용한다.

| 생체신호 | 주요 특징 |
|---|---|
| EDA | Mean, Standard Deviation, Slope |
| ACC | Mean, Standard Deviation, Max 등 |
| HR | 심박수 및 신호 품질 정보 |

심박 신호의 품질에 따라 HR 특징의 사용 여부를 결정하는 QualitySwitch 방식을 적용하였다.

## 4. 단계별 개인화 스트레스 탐지 모델

Local Outlier Factor(LOF) 기반의 이상탐지 모델을 사용하며, 자동 수집된 정상 데이터의 누적량에 따라 모델을 전환한다.

| 정상 데이터 누적량 | 적용 모델 |
|---|---|
| 0~4개 윈도우 | Population LOF |
| 5~14개 윈도우 | Combined LOF |
| 15개 윈도우 이상 | Personal LOF |

- **Population LOF:** 기존 참가자들의 정상 데이터를 기반으로 초기 스트레스 상태를 탐지한다.
- **Combined LOF:** Population 모델과 사용자 개인 모델을 결합하여 초기 개인화 성능을 개선한다.
- **Personal LOF:** 사용자의 정상 생체신호를 기반으로 개인화된 이상탐지를 수행한다.
- **QualitySwitch:** 심박 신호 품질에 따라 EDA+ACC 또는 HR+EDA+ACC 특징을 선택적으로 사용한다.

## 5. 운동 상태 분류 모델

신체 활동으로 인한 생체신호 변화와 스트레스 반응을 구분하기 위해 XGBoost 기반 운동 상태 분류 모델을 개발하였다.

10초 단위 운동 상태 분류 결과를 60초 단위로 집계하며, 최종 모델은 6/6 투표 기준을 적용한다.

### PhysioNet LOSO 평가 결과

| 평가 지표 | 결과 |
|---|---:|
| Accuracy | 78.87% |
| Balanced Accuracy | 87.68% |
| Precision | 100.00% |
| Recall | 75.36% |
| F1-score | 85.95% |

평가 윈도우: 1,798개

## 6. 스트레스 탐지 성능 평가

### 6.1 단계별 모델 성능 비교

WESAD 데이터셋을 기반으로 정답 정상 데이터를 사용한 Oracle 개인화 실험을 수행하였다.

| 모델 | Accuracy | Recall | F1-score | FPR |
|---|---:|---:|---:|---:|
| Population | 71.74% | 67.88% | 77.51% | 18.46% |
| Combined (5분) | 83.48% | 84.24% | 87.97% | 18.46% |
| Combined (10분) | 88.26% | 90.30% | 91.69% | 16.92% |
| Combined (14분) | 89.57% | 89.09% | 92.45% | 9.23% |
| Personal | 92.61% | 92.73% | 94.74% | 7.69% |

정상 학습 데이터의 누적량이 증가함에 따라 개인화 모델의 전반적인 탐지 성능이 개선되는 것을 확인하였다.

### 6.2 최종 통합 모델 성능

WESAD 참가자 15명을 대상으로 Nested LOSO 평가를 수행하였다.

| 평가 지표 | 운동 판별 적용 전 | 운동 판별 적용 후 |
|---|---:|---:|
| Accuracy | 82.42% | 80.66% |
| Precision | 68.89% | 67.74% |
| Recall | 93.94% | 89.09% |
| F1-score | 79.49% | 76.96% |
| Balanced Accuracy | 84.90% | 82.48% |
| FPR | 24.14% | 24.14% |

### 6.3 정상 데이터 자동 수집 및 개인화 전환

| 평가 항목 | 결과 |
|---|---:|
| 정상 후보 수집량 | 208개 |
| 실제 정상 데이터 | 201개 |
| 정상 후보 순도 | 96.63% |
| 개인화 전환 성공 | 10/15명 |
| 개인화 전환 성공률 | 66.67% |
| 전환 소요 시간 중앙값 | 16.5분 |

## 7. Galaxy Watch 실측 데이터 평가

실제 웨어러블 환경에서의 모델 적용 가능성을 확인하기 위해 성인 팀원 1명을 대상으로 Galaxy Watch를 활용하여 정상 상태의 생체신호를 수집하고 평가하였다.

### 정상 상태 탐지 성능

| 적용 모델 | 평가 시간 | 오탐 수 | 오탐률 |
|---|---:|---:|---:|
| Population | 6분 | 1/6 | 16.67% |
| Combined | 11분 | 1/11 | 9.09% |
| Personal QualitySwitch | 10분 | 1/10 | 10.00% |
| **전체** | **27분** | **3/27** | **11.11%** |

착용 후 17분 만에 정상 데이터 15개를 확보하여 Personal QualitySwitch 모델로 전환하였다.

실제 웨어러블 환경에서 정상 데이터 자동 수집, 단계별 모델 전환 및 개인화 스트레스 탐지 기능의 적용 가능성을 확인하였다.

단, 성인 1명의 정상 상태 데이터를 대상으로 한 평가이므로 실제 스트레스 탐지 성능 및 대상 아동에 대한 일반화 성능은 추가 검증이 필요하다.

## 8. 주요 소스 코드

| 파일명 | 주요 내용 |
|---|---|
| [s2_preprocessing.ipynb](s2_preprocessing.ipynb) | 생체신호 전처리, 특징 추출 및 이상탐지 모델 비교 |
| [week11_baseline_auto_selection.ipynb](week11_baseline_auto_selection.ipynb) | 정상 데이터 자동 선별 및 개인화 전환 |
| [population_qualityswitch.ipynb](population_qualityswitch.ipynb) | Population 모델 개발 |
| [combined_qualityswitch.ipynb](combined_qualityswitch.ipynb) | Combined 모델 개발 |
| [personal_qualityswitch.ipynb](personal_qualityswitch.ipynb) | Personal 모델 개발 |
| [exercise_analysis.ipynb](exercise_analysis.ipynb) | 초기 운동 상태 분류 모델 개발 |
| [exercise_retraining.ipynb](exercise_retraining.ipynb) | 운동 상태 분류 모델 개선 및 재학습 |
| [integrated_model.ipynb](integrated_model.ipynb) | 스트레스 탐지 및 운동 분류 모델 통합 |
| [wesad_final_parameter_selection.ipynb](wesad_final_parameter_selection.ipynb) | 최종 모델 파라미터 선정 |
| [wesad_final_loso_evaluation.ipynb](wesad_final_loso_evaluation.ipynb) | WESAD 최종 모델 성능 평가 |
| [wesad_nested_loso.py](wesad_nested_loso.py) | Nested LOSO 평가 코드 |
| [wesad_standalone_model_comparison.ipynb](wesad_standalone_model_comparison.ipynb) | 단계별 모델 성능 비교 |
| [aktives_final_population_test.ipynb](aktives_final_population_test.ipynb) | 아동 데이터셋 적용 가능성 검토 |

주요 실험 결과 및 시각화 자료는 각 Jupyter Notebook의 실행 출력에 포함되어 있다.

Galaxy Watch 실측 데이터 평가 결과는 [results/galaxy_final_evaluation/](results/galaxy_final_evaluation/)에 별도로 정리하였다.

## 9. 개발 환경

- Python
- Jupyter Notebook
- NumPy
- Pandas
- Scikit-learn
- XGBoost
- NeuroKit2
- Matplotlib

## 10. 연구 한계 및 향후 개선 방향

- 자폐 스펙트럼 장애 아동의 직접적인 생체신호 데이터 확보에 한계가 있어 성인 공개 데이터셋을 중심으로 모델을 개발하였다.
- 공개 데이터셋과 실제 웨어러블 기기 간의 생체신호 특성 차이에 대한 추가 검증이 필요하다.
- 정상 데이터 자동 선별 과정에서 발생하는 오탐 및 개인화 전환 실패를 개선할 필요가 있다.
- 실제 대상 아동을 대상으로 한 장기적인 성능 검증이 필요하다.

