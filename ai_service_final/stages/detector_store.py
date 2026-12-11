"""
친구의 통합 모델(stages/integrated_model_updated.py)을 아이마다 하나씩 들고 있는 저장소.

왜 필요한가
  친구 코드의 IntegratedStressDetector는 '상태'를 가진다. 아이가 평소 상태인 윈도우를 최대 15개까지 모아서
  (normal_candidates) 개인 이상 탐지 모델을 점점 바꿔 간다. 그래서 아이마다 따로 하나씩 있어야 하고,
  서버를 껐다 켜도 이어가려면 모아둔 윈도우를 파일로 저장해야 한다.

저장하는 것: 아이별 '평소로 판단된 윈도우'의 특징값(생체신호 요약값). 원본 신호나 녹음은 저장하지 않는다.
  -> 그래도 아이의 생체 정보이므로 테스트용 데이터만 넣을 것. state/ 폴더는 git에 올리지 않는다.
복원 방법: 저장된 윈도우를 normal_candidates에 넣고 update_model()을 한 번 부르면 같은 상태가 된다(학습이 결정적이라서).
※ 서버를 worker 1개로 실행할 것 (상태가 프로세스 메모리에 있음).
"""
import hashlib
import json
import math
import os
import re
import threading

import joblib

from stages import integrated_model_updated as im

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.environ.get("DETECTOR_MODEL_DIR", os.path.join(HERE, "deployment_final", "models"))
STATE_DIR = os.environ.get("DETECTOR_STATE_DIR", os.path.join(HERE, "state", "v2"))
KEEP = im.BASE_FEATURES + ["bvp_hr", im.QUALITY_COL]       # 저장하는 키 (이것만 있으면 상태를 복원할 수 있음)
_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _nan_to_none(v):
    return None if isinstance(v, float) and math.isnan(v) else v


class DetectorStore:
    def __init__(self, model_dir=MODEL_DIR, state_dir=STATE_DIR):
        self.state_dir = state_dir
        os.makedirs(state_dir, exist_ok=True)
        self.lock = threading.RLock()
        self._det = {}
        self._results = {}
        for name in ["population_qualityswitch.joblib", "exercise_qualityswitch.joblib"]:
            if not os.path.exists(os.path.join(model_dir, name)):
                raise FileNotFoundError(f"{os.path.join(model_dir, name)} 가 없습니다. 친구가 준 모델 파일을 models/ 에 넣어주세요.")
        self._population = joblib.load(os.path.join(model_dir, "population_qualityswitch.joblib"))
        self._exercise = joblib.load(os.path.join(model_dir, "exercise_qualityswitch.joblib"))

    def _path(self, child_id):
        if not _ID.match(child_id):
            raise ValueError("child_id는 영문, 숫자, _, - 만 64자까지 쓸 수 있습니다")
        return os.path.join(self.state_dir, f"{child_id}.json")

    def get(self, child_id):
        with self.lock:
            if child_id in self._det:
                return self._det[child_id]
            det = im.IntegratedStressDetector(self._population, self._exercise)
            path = self._path(child_id)
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    saved = json.load(f)
                rows = saved if isinstance(saved, list) else saved["normal_candidates"]
                self._results[child_id] = {} if isinstance(saved, list) else saved["results"]
                for r in rows:
                    r["bvp_hr"] = float("nan") if r.get("bvp_hr") is None else r["bvp_hr"]
                det.normal_candidates = rows
                det.update_model()
            self._results.setdefault(child_id, {})
            self._det[child_id] = det
            return det

    @staticmethod
    def fingerprint(window, baseline):
        payload = json.dumps([window, baseline], sort_keys=True, allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def result(self, child_id, request_id, fingerprint):
        previous = self._results[child_id].get(request_id)
        if previous is None:
            return None
        if previous["fingerprint"] != fingerprint:
            raise ValueError("request_id already used with a different input")
        return previous["response"]

    def evict(self, child_id):
        self._det.pop(child_id, None)
        self._results.pop(child_id, None)

    def save(self, child_id, request_id=None, fingerprint=None, response=None):
        with self.lock:
            rows = [{k: _nan_to_none(c.get(k)) for k in KEEP} for c in self._det[child_id].normal_candidates]
            path = self._path(child_id)
            tmp = path + ".tmp"
            results = self._results[child_id]
            if request_id:
                results[request_id] = {"fingerprint": fingerprint, "response": response}
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"normal_candidates": rows, "results": results} if results else rows,
                          f, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)

    def reset(self, child_id):
        with self.lock:
            self.evict(child_id)
            path = self._path(child_id)
            if os.path.exists(path):
                os.remove(path)

    def info(self, child_id):
        det = self.get(child_id)
        n = len(det.normal_candidates)
        stage = "Population" if n < 5 else ("Combined" if n < 15 else "Personal QualitySwitch")
        return {"child_id": child_id, "normal_count": n, "active_model": stage}
