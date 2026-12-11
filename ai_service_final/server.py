"""
AI 서버. 실행:  uvicorn server:app --host 0.0.0.0 --port 8000      (worker는 1개로. 아이별 상태가 메모리에 있음)
브라우저에서 http://127.0.0.1:8000/docs 를 열면 직접 호출해 볼 수 있다.
"""
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import pipeline

app = FastAPI(title="ASD 스트레스 감지 AI 서버 (테스트용)")
CHILD_ID = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$", description="영문, 숫자, _, - 만 (64자까지)")


class Acc10s(BaseModel):
    acc_mean: float
    acc_std: float
    acc_max: float


    acc_dynamic_rms: Optional[float] = None
    acc_dominant_freq: Optional[float] = None
    acc_spectral_entropy: Optional[float] = None
    acc_peak_power_ratio: Optional[float] = None
    acc_autocorr_peak: Optional[float] = None
    hr_mean: Optional[float] = None
    hr_std: Optional[float] = None
    hr_slope: Optional[float] = None
    hr_quality: Optional[float] = None


class Window(BaseModel):
    acc_mean: float
    acc_std: float
    acc_max: float
    eda_mean: float
    eda_std: float
    eda_slope: float
    hr_mean: Optional[float] = None               # 심박 품질 미달이면 null (분류기용)
    hr_std: Optional[float] = None
    bvp_hr: Optional[float] = None                # 이상 탐지(친구)용 심박. 없으면 hr_mean을 같은 값으로 본다
    bvp_pass_70_min10: Optional[bool] = None      # BVP 품질 통과 여부. 없으면 False로 본다
    acc_raw: Optional[List[List[float]]] = None   # 60초 원시 3축 ACC (1920 x 3, 32Hz, E4 원본 단위 1/64g). 이상으로 판단될 때 운동 판별에 필요
    hr_raw: Optional[List[Optional[float]]] = None  # aligned 60 samples at 1 Hz
    acc_fs: Optional[int] = None                  # acc_raw 샘플링 속도 (없으면 32)
    acc_10s_windows: Optional[List[Acc10s]] = None  # (선택) acc_raw 대신 10초 특징 6개를 직접 줄 때


class Baseline(BaseModel):
    eda_mean: float
    eda_std: float
    eda_slope: float


class PredictRequest(BaseModel):
    child_id: str = CHILD_ID
    window: Window
    request_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,128}$")
    baseline: Optional[Baseline] = None  # 없으면 이 아이의 '평소 윈도우'로 자동 계산 (5개 미만이면 학습 평균 대체)


class ClassifyRequest(BaseModel):
    window: Window
    baseline: Optional[Baseline] = None


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/predict")
def predict(req: PredictRequest):
    window = req.window.model_dump()
    baseline = req.baseline.model_dump() if req.baseline else None
    try:
        return pipeline.process(req.child_id, window, baseline, request_id=req.request_id)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/classify")
def classify(req: ClassifyRequest):
    """3단계(스트레스 분류)만 실행. 안드로이드 연결 확인용. 이상 탐지/운동 판별을 건너뛰고 상태도 저장하지 않는다."""
    return pipeline.classify_only(req.window.model_dump(), req.baseline.model_dump() if req.baseline else None)


@app.get("/children/{child_id}")
def child_info(child_id: str):
    try:
        return pipeline.store.info(child_id)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.delete("/children/{child_id}")
def child_reset(child_id: str):
    """이 아이가 모은 평소 윈도우를 지운다 (데모를 처음부터 다시 할 때)."""
    try:
        pipeline.store.reset(child_id)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"reset": child_id}
