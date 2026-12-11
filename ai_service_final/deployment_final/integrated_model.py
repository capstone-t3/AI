
try:
    from .exercise_features import extract_exercise_windows
except ImportError:
    from exercise_features import extract_exercise_windows


import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor

BASE_FEATURES = [
    "eda_mean", "eda_std", "eda_slope",
    "acc_mean", "acc_std", "acc_max"
]
HR_FEATURES = BASE_FEATURES + ["bvp_hr"]
ACC_FEATURES = ["acc_mean", "acc_std", "acc_max"]
QUALITY_COL = "bvp_pass_70_min10"


POPULATION_MODEL_FILE = "population_qualityswitch.joblib"
POPULATION_EDA_WEIGHT = 1.0
COMBINED_PERSONAL_EDA_WEIGHT = 0.75
PERSONAL_EDA_WEIGHT = 1.0
PERSONAL_HR_WEIGHT = 1.0
POPULATION_THRESHOLDS = {"BASE": 0.0, "HR": 0.30}
COMBINED_POPULATION_WEIGHT = 0.50
COMBINED_PERSONAL_WEIGHT = 0.50
MIN_HR_TRAIN = 5
LOO_QUANTILE = 0.95


def finite_features(data, features):
    values = data.reindex(columns=features).to_numpy(dtype=float)
    return np.isfinite(values).all(axis=1)


def hr_usable(data):
    quality = data.get(QUALITY_COL, pd.Series(False, index=data.index))
    quality_pass = quality.astype(str).str.strip().str.lower().eq("true")
    hr = pd.to_numeric(data.reindex(columns=["bvp_hr"])["bvp_hr"], errors="coerce")
    hr = hr.to_numpy(dtype=float, na_value=np.nan)
    return quality_pass & np.isfinite(hr) & (hr > 0) & finite_features(data, BASE_FEATURES)


def fit_lof(train, features, min_samples=3, mean_weight=1.0, *, hr_weight=1.0):
    train = train.loc[finite_features(train, features)]

    if len(train) < min_samples:
        return None

    scaler = StandardScaler()
    X = scaler.fit_transform(train[features])
    weights = np.ones(len(features))
    if "eda_mean" in features:
        weights[features.index("eda_mean")] = mean_weight
    if "bvp_hr" in features:
        weights[features.index("bvp_hr")] = hr_weight

    model = LocalOutlierFactor(
        n_neighbors=min(5, len(train) - 1),
        novelty=True
    )
    model.fit(X * weights)

    return {
        "scaler": scaler,
        "model": model,
        "features": features,
        "weights": weights
    }


def lof_score(bundle, data):
    X = bundle["scaler"].transform(data[bundle["features"]])
    return -bundle["model"].decision_function(X * bundle.get("weights", 1.0))


def calculate_loo(train, features, min_train=3, quality_only=False,
                  mean_weight=1.0, *, hr_weight=1.0):
    valid = hr_usable(train) if quality_only else finite_features(train, features)
    train = train.loc[valid].reset_index(drop=True)
    scores = []

    for i in range(len(train)):
        heldout = train.iloc[[i]]
        detector = fit_lof(
            train.drop(index=i), features, min_train, mean_weight, hr_weight=hr_weight
        )
        if detector is not None:
            scores.append(float(lof_score(detector, heldout)[0]))

    return np.asarray(scores)


def zscore(values, reference):
    center = np.median(reference)
    scale = np.std(reference)
    if not np.isfinite(scale) or scale < 1e-8:
        scale = 1.0
    return (np.asarray(values) - center) / scale


def fit_population(data, held_out_subject=None):
    train = data.loc[data["state"].str.strip().str.lower().eq("baseline")]
    if held_out_subject is not None:
        if not data["subject"].eq(held_out_subject).any():
            raise ValueError(f"Unknown held-out subject: {held_out_subject}")
        train = train.loc[train["subject"].ne(held_out_subject)]

    base = fit_lof(train, BASE_FEATURES, mean_weight=POPULATION_EDA_WEIGHT)
    hr = fit_lof(
        train.loc[hr_usable(train)], HR_FEATURES, MIN_HR_TRAIN,
        mean_weight=POPULATION_EDA_WEIGHT
    )
    if base is None or hr is None:
        raise ValueError("Insufficient WESAD baseline data for Population BASE/HR")
    return {
        "BASE": base,
        "HR": hr,
        "BASE_threshold": POPULATION_THRESHOLDS["BASE"],
        "HR_threshold": POPULATION_THRESHOLDS["HR"]
    }


def calibrate_branch(train, features, min_samples, population=None, *,
                     mean_weight=COMBINED_PERSONAL_EDA_WEIGHT, hr_weight=1.0):
    personal = fit_lof(
        train, features, min_samples, mean_weight, hr_weight=hr_weight
    )
    if personal is None:
        return None

    personal_loo = calculate_loo(
        train, features, min_train=max(3, min_samples - 1),
        mean_weight=mean_weight, hr_weight=hr_weight
    )
    if not len(personal_loo):
        return None

    branch = {"personal": personal}
    calibration = personal_loo
    if population is not None:
        pop_cal = lof_score(population, train)
        calibration = (
            COMBINED_POPULATION_WEIGHT * zscore(pop_cal, pop_cal)
            + COMBINED_PERSONAL_WEIGHT * zscore(personal_loo, personal_loo)
        )
        branch.update(population=population, pop_cal=pop_cal, personal_loo=personal_loo)

    branch["threshold"] = float(np.quantile(calibration, LOO_QUANTILE))
    return branch


def fit_calibrated_branches(train, population=None, *,
                            mean_weight=COMBINED_PERSONAL_EDA_WEIGHT, hr_weight=1.0):
    base_train = train.loc[finite_features(train, BASE_FEATURES)]
    base_population = population["BASE"] if population is not None else None
    base = calibrate_branch(
        base_train, BASE_FEATURES, 3, base_population, mean_weight=mean_weight
    )

    hr = None
    if population is None or population["HR"] is not None:
        hr_population = population["HR"] if population is not None else None
        hr = calibrate_branch(
            base_train.loc[hr_usable(base_train)], HR_FEATURES,
            MIN_HR_TRAIN, hr_population, mean_weight=mean_weight, hr_weight=hr_weight
        )
    return {"BASE": base, "HR": hr}


def fit_qualityswitch(train):
    branches = fit_calibrated_branches(
        train, mean_weight=PERSONAL_EDA_WEIGHT, hr_weight=PERSONAL_HR_WEIGHT
    )
    result = {}
    for key, branch in branches.items():
        result[key] = branch["personal"] if branch is not None else None
        result[f"{key}_threshold"] = branch["threshold"] if branch is not None else None
    return result


def combined_score(branch, data):
    return (
        COMBINED_POPULATION_WEIGHT
        * zscore(lof_score(branch["population"], data), branch["pop_cal"])
        + COMBINED_PERSONAL_WEIGHT
        * zscore(lof_score(branch["personal"], data), branch["personal_loo"])
    )


class IntegratedStressDetector:

    def __init__(self, population_bundle, exercise_model):
        if "scaler" in population_bundle:
            population_bundle = {
                "BASE": population_bundle,
                "HR": None,
                "BASE_threshold": POPULATION_THRESHOLDS["BASE"],
                "HR_threshold": None
            }
        self.population_bundle = population_bundle
        self.exercise_model = exercise_model
        self.normal_candidates = []
        self.combined_bundle = None
        self.qualityswitch_bundle = None

    def update_model(self):
        count = len(self.normal_candidates)
        if count < 5:
            return

        train = pd.DataFrame(self.normal_candidates)
        if count < 15:
            self.combined_bundle = fit_calibrated_branches(train, self.population_bundle)
        elif count == 15:
            self.qualityswitch_bundle = fit_qualityswitch(train)

    def predict_exercise(self, acc_windows):
        config = self.exercise_model

        if acc_windows is None or len(acc_windows) != 6:
            return None

        X = pd.DataFrame(acc_windows)

        probabilities = []
        used_models = []

        for i in range(len(X)):
            row = X.iloc[[i]]

            quality = pd.to_numeric(
                row.get(
                    "hr_quality",
                    pd.Series([0.0], index=row.index)
                ),
                errors="coerce"
            ).iloc[0]

            c_features = config["C"]["features"]

            use_hr = (
                pd.notna(quality)
                and quality >= config["hr_quality_threshold"]
                and all(f in row.columns for f in c_features)
                and np.isfinite(
                    row.reindex(columns=c_features)
                    .to_numpy(dtype=float)
                ).all()
            )

            key = "C" if use_hr else "B"
            bundle = config[key]
            features = bundle["features"]

            if not all(f in row.columns for f in features):
                return None

            if not np.isfinite(
                row[features].to_numpy(dtype=float)
            ).all():
                return None

            probability = float(
                bundle["model"].predict_proba(
                    row[features]
                )[0, 1]
            )

            probabilities.append(probability)
            used_models.append(key)

        votes = int(np.sum(
            np.asarray(probabilities)
            >= config["exercise_probability_threshold"]
        ))

        return {
            "is_exercise": votes >= config["required_votes"],
            "votes": votes,
            "probabilities": probabilities,
            "used_exercise_models": used_models
        }

    def predict(self, window, baseline=None):
        # baseline 인자는 향후 초기 정상 데이터 연동용
        # 현재는 자동 수집 방식 사용

        count = len(self.normal_candidates)
        data = pd.DataFrame([window])
        good_hr = bool(hr_usable(data).iloc[0])

        if count < 5:
            active_model = "Population"
            bundle = self.population_bundle
            key = "HR" if good_hr and bundle["HR"] is not None else "BASE"
            score = float(lof_score(bundle[key], data)[0])
            threshold = bundle[f"{key}_threshold"]

        elif count < 15:
            active_model = "Combined"
            bundle = self.combined_bundle
            key = "HR" if good_hr and bundle["HR"] is not None else "BASE"
            branch = bundle[key]
            score = float(combined_score(branch, data)[0])
            threshold = branch["threshold"]

        else:
            active_model = "Personal QualitySwitch"
            bundle = self.qualityswitch_bundle
            key = "HR" if good_hr and bundle["HR"] is not None else "BASE"
            score = float(lof_score(bundle[key], data)[0])
            threshold = bundle[f"{key}_threshold"]

        anomaly = bool(score > threshold)

        result = {
            "active_model": active_model,
            "anomaly": anomaly,
            "anomaly_score": score,
            "threshold": float(threshold),
            "normal_count_before": count
        }

        if not anomaly:
            if count < 15:
                self.normal_candidates.append(dict(window))
                self.update_model()

            result["next_step"] = "normal"


        else:
            # Population / Combined 단계
            if count < 15:
                result["next_step"] = "stress_amusement"

            # Personal 단계
            else:
                acc_windows = window.get("acc_10s_windows")

                if acc_windows is None:
                    acc = window.get("acc_data")
                    hr = window.get("hr_data")
                    start_sec = window.get("start_sec")

                    if acc is not None and start_sec is not None:

                        if hr is None:
                            hr = pd.DataFrame(
                                columns=["timestamp", "hr"]
                            )

                        acc_windows = extract_exercise_windows(
                            pd.DataFrame(acc),
                            pd.DataFrame(hr),
                            start_sec=start_sec
                        )

                exercise = self.predict_exercise(acc_windows)

                if exercise is None:
                    # 운동 판별 불가능 시 이상 탐지를 차단하지 않음
                    result["exercise_valid"] = False
                    result["next_step"] = "stress_amusement"

                else:
                    result.update(exercise)
                    result["exercise_valid"] = True

                    result["next_step"] = (
                        "exercise"
                        if exercise["is_exercise"]
                        else "stress_amusement"
                    )

        result["normal_count_after"] = len(
            self.normal_candidates
        )

        return result


def initialize(model_dir=None):
    if model_dir is None:
        model_dir = Path(__file__).resolve().parent / "models"
    model_dir = Path(model_dir)

    population_path = model_dir / POPULATION_MODEL_FILE
    if not population_path.exists():
        population_path = model_dir / "population_lof.joblib"
    population = joblib.load(population_path)

    exercise = joblib.load(
        model_dir / "exercise_qualityswitch.joblib"
    )

    return IntegratedStressDetector(population, exercise)


def extract_acc_10s_windows(acc_raw, fs=32):
    """
    60초 3축 ACC -> 10초 특징 6개

    acc_raw: shape (1920, 3), fs=32Hz
    """
    acc_raw = np.asarray(acc_raw, dtype=float)

    window_size = int(10 * fs)
    expected_samples = window_size * 6

    if acc_raw.shape != (expected_samples, 3):
        raise ValueError(
            f"ACC shape은 ({expected_samples}, 3)이어야 합니다. "
            f"현재: {acc_raw.shape}"
        )

    if not np.isfinite(acc_raw).all():
        raise ValueError("ACC에 NaN 또는 무한대가 있습니다.")

    magnitude = np.linalg.norm(acc_raw, axis=1)

    results = []

    for i in range(6):
        segment = magnitude[
            i * window_size:(i + 1) * window_size
        ]

        results.append({
            "acc_mean": float(np.mean(segment)),
            "acc_std": float(np.std(segment, ddof=1)),
            "acc_max": float(np.max(segment))
        })

    return results
