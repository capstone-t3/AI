# Capstone AI Service — final integration candidate

60초 생체신호 특징 기반 LOF 이상 탐지, 정상 후보 자동 수집 및 개인화, Personal 단계의 운동 QualitySwitch, 기존 RF 스트레스 분류를 연결한다. 연구용이며 임상 검증된 진단 도구가 아니다.

## 실행
Python 3.12 환경 권장 (기존 서버 기준). 모델 파일은 신뢰할 수 있는 배포본만 사용한다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python tests/test_final.py
uvicorn server:app --host 127.0.0.1 --port 8000 --workers 1
```

Swagger: http://127.0.0.1:8000/docs

## 모델
- `deployment_final/`: 제공된 최종 추론 코드 및 설정 (Combined 50:50, 정상 후보 0–4 Population, 5–14 Combined, 15 Personal).
- `deployment_final/models/`: Population QualitySwitch 및 운동 QualitySwitch (0.7, 6/6).
- `models/final_model.joblib`: 기존 팀원 RF, 변경하지 않음.
- `stages/integrated_model_updated.py`: 호환 import.

## API
기존 GET /health, POST /predict, POST /classify, GET/DELETE /children/{child_id} 유지. /predict는 child_id, window, 선택 baseline 및 request_id를 받는다. window의 필수 특징은 eda_mean/std/slope, acc_mean/std/max. 기존 hr_mean, hr_std, bvp_hr, bvp_pass_70_min10 유지.

운동 판별은 Personal 이상 구간에서만 수행한다. 기존 acc_raw (1920x3, 32 Hz, E4 1/64g 단위)를 제공하면 확장 특징을 계산한다. 선택 hr_raw는 같은 60초에 정렬된 1 Hz HR 60개 (결측 null). HR 품질 미달이면 ACC 모델 B 사용. acc_10s_windows를 직접 제공할 경우 6개 행에 acc_mean, acc_std, acc_max, acc_dynamic_rms, acc_dominant_freq, acc_spectral_entropy, acc_peak_power_ratio, acc_autocorr_peak 필요. HR 분기 C는 hr_mean, hr_std, hr_slope, hr_quality 추가. 원시 ACC와 특징을 모두 제공하면 원시 ACC 우선. 기존 3특징만으로는 운동 판별 불가; 최신 모델 정책대로 RF로 진행하며 stages.exercise.valid=false 및 투표 null을 반환한다. 초기 단계에도 운동 필드는 null이다. 클라이언트의 null 처리 확인 필요. ACC 단위 변환 및 시간 정렬은 송신 측 책임.

record/alert 기준은 기존 0.4/0.8 유지 (임시 기준, 임상 검증 없음). /classify는 기존 RF 단독 호출이다.

상태는 state/v2/에 새로 저장 (기존 개인화 상태 및 캐시 자동 이관 안 함). 단일 worker 사용. 실제 아동 데이터 저장 및 공개 서비스 전 인증, 접근 제어, 보존 정책 필요. state/는 커밋 금지.

## 검증 및 제한
`python tests/test_final.py`로 API, 재요청, 초기화, B/C 분기, 단계 경계, 상태 복원 확인. 합성 입력을 이용한 연결 테스트이며 실제 탐지 성능 평가는 아니다. 검증 환경 sklearn 1.8.0 / XGBoost 3.1.3에서 통과했으나 모델 저장 sklearn 1.9.1 및 XGBoost 직렬화 버전 경고가 발생했다. 원래 학습 환경에서 재검증 필수. 기존 requirements의 sklearn 1.9.1은 유지했다. 실제 백엔드/Android 연동은 미검증. 기존 테스트는 legacy_tests에 보관했으며 최신 정책과 기대값이 다르다. 모델 재학습은 하지 않았다.
