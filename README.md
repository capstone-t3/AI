# 토닥 — AI (생체신호 분석 및 통합 추론 서버)

갤럭시 워치에서 수집한 아동의 생체신호를 기반으로 이상 상태를 탐지하고, 스트레스 여부를 판단하는 AI 시스템입니다.

개인화 이상탐지 모델과 상태 분류 모델을 하나의 추론 파이프라인으로 통합하였으며, FastAPI를 통해 Backend 서버와 연동할 수 있도록 구성하였습니다.

## AI 처리 흐름

```text
Galaxy Watch (생체신호 수집)
              │
              ▼
       Backend (데이터 처리)
              │
              ▼
         AI 추론 서버
              │
       개인화 이상탐지
              │
       운동 상태 고려
              │
       스트레스·즐거움 분류
              │
              ▼
       최종 분석 결과 반환
              │
              ▼
       Backend → 보호자 앱
```

## 모델 구성 및 담당

| 구분 | 담당 | 주요 역할 |
|---|---|---|
| 이상탐지 모델 | 박현지 | 개인화 스트레스 이상탐지, 정상 데이터 자동 수집, 운동 상태 분류 |
| 상태 분류 모델 | 소재희 | 이상 상태에 대한 스트레스·즐거움 분류 |
| 통합 AI Server | 공동 | 모델 통합, 추론 파이프라인 구성 및 API 연동 |

개별 모델의 개발 과정, 사용 데이터셋, 실험 결과 및 학습 코드는 각 담당자의 브랜치에서 확인할 수 있습니다.

- [이상탐지 모델 — 박현지](https://github.com/capstone-t3/AI/tree/hyunji)
- [상태 분류 모델 — 소재희](https://github.com/capstone-t3/AI/tree/so-exp)

## 통합 AI Server

`ai_service_final/`은 이상탐지 모델과 상태 분류 모델을 통합한 최종 실행용 서버입니다.

- 두 AI 모델을 연결한 통합 추론 파이프라인
- 사용자별 개인화 모델 및 학습 상태 관리
- 생체신호 특징 누락 및 신호 품질에 따른 입력 처리
- 운동 상태를 고려한 최종 상태 판단
- 분석 결과 및 스트레스 확률 반환
- 사용자별 상태 저장, 초기화 및 복원
- Backend 연동을 위한 REST API 제공

학습된 모델 파일을 포함하고 있어 별도의 모델 재학습 없이 서버를 실행할 수 있습니다.

## API

| Method | Endpoint | 설명 |
|---|---|---|
| GET | `/health` | AI 서버 상태 확인 |
| POST | `/predict` | 통합 AI 모델 추론 |
| POST | `/classify` | 상태 분류 모델 추론 |

세부 요청 형식 및 응답 구조는 `ai_service_final/README.md`와 `server.py`를 참고합니다.

## 기술 스택

- Python
- NumPy, Pandas, Scikit-learn, XGBoost
- FastAPI, Uvicorn
- Joblib
- Jupyter Notebook

## 실행 방법

Windows PowerShell 기준입니다.

### 1. 실행 환경 설정

```powershell
cd ai_service_final

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

### 2. AI 서버 실행

```powershell
uvicorn server:app --host 127.0.0.1 --port 8000 --workers 1
```

- 서버 주소: http://127.0.0.1:8000
- API 문서: http://127.0.0.1:8000/docs

### 3. 통합 기능 테스트

```powershell
python tests/test_final.py
```

API 요청 처리, 데이터 재생, 상태 초기화, 입력 특징 누락 처리, 단계별 모델 전환 및 사용자 상태 복원 기능에 대한 로컬 테스트를 완료하였습니다.

```text
PASS: API, replay, reset, B/C, missing features, stage boundaries, state restore
```

## 폴더 구조

```text
ai_service_final/
├── server.py
├── pipeline.py
├── thresholds_table.py
├── requirements.txt
├── README.md
│
├── deployment_final/
│   ├── integrated_model.py
│   ├── exercise_features.py
│   └── models/
│       ├── population_qualityswitch.joblib
│       ├── exercise_qualityswitch.joblib
│       └── final_model_config.json
│
├── models/
│   └── final_model.joblib
│
├── stages/
│   ├── detector_store.py
│   ├── integrated_model_updated.py
│   └── stress.py
│
└── tests/
    └── test_final.py
```

| 파일 및 폴더 | 설명 |
|---|---|
| `server.py` | FastAPI 서버 및 API 요청 처리 |
| `pipeline.py` | AI 모델 통합 추론 파이프라인 |
| `thresholds_table.py` | 판정 임계값 설정 |
| `deployment_final/` | 개인화 이상탐지 및 운동 분류 모델 |
| `models/` | 학습된 상태 분류 모델 |
| `stages/` | 단계별 추론 처리 및 사용자 상태 관리 |
| `tests/` | 통합 AI Server 기능 검증 |

## 참고 사항

- 원본 학습 데이터셋과 개인 생체신호 데이터는 저장소에 포함하지 않습니다.
- 사용자별 개인화 상태 및 실행 중 생성되는 데이터는 Git 관리 대상에서 제외합니다.
