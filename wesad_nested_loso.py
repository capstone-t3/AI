"""Nested WESAD evaluation helpers. No deployment settings are changed here."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.neighbors import LocalOutlierFactor

from deployment import integrated_model as model


QUALITY_COLUMNS = ("bvp_pass_70_min10", "bvp_pass_70", "bvp_pass_combined")
BASE_THRESHOLDS = (-.10, -.05, 0, .025, .05, .075, .10)
HR_THRESHOLDS = (0, .10, .15, .20, .25, .30, .35, .40, .45, .50, .60, .70, .80, 1.)
POPULATION_WEIGHTS = (.75, 1.)
LOO_QUANTILES = (.90, .95, .975)
POPULATION_MIXES = (.25, .50, .75)


def nearest(distances, k):
    order = np.argsort(distances, axis=1)
    selected = order[:, :k]
    radii = np.take_along_axis(distances, order[:, k - 1:k + 1], axis=1)
    # Fall back to sklearn when tied boundary neighbors can change the LOF.
    tied = radii.shape[1] == 2 and (radii[:, 0] == radii[:, 1]).any()
    return selected, tied


class SmallLOF:
    """The sklearn novelty LOF calculation for small candidate sets."""

    def __init__(self, rows, eda_weight, hr_weight):
        self.mean = rows.mean(axis=0)
        self.scale = rows.std(axis=0)
        self.scale[self.scale == 0] = 1.
        self.weights = np.ones(rows.shape[1])
        self.weights[0] = eda_weight
        if rows.shape[1] == len(model.HR_FEATURES):
            self.weights[-1] = hr_weight
        self.rows = self.transform(rows)
        self.k = min(5, len(rows) - 1)
        distances = cdist(self.rows, self.rows)
        np.fill_diagonal(distances, np.inf)
        indices, self.tied = nearest(distances, self.k)
        dist = np.take_along_axis(distances, indices, axis=1)
        self.radius = dist[:, -1]
        self.density = self.local_density(indices, dist)
        self.fallback = None

    def transform(self, rows):
        return (rows - self.mean) / self.scale * self.weights

    def local_density(self, indices, distances):
        reachable = np.maximum(distances, self.radius[indices])
        return 1 / (reachable.mean(axis=1) + 1e-10)

    def score(self, rows):
        values = self.transform(rows)
        distances = cdist(values, self.rows)
        indices, tied = nearest(distances, self.k)
        if self.tied or tied:
            if self.fallback is None:
                self.fallback = LocalOutlierFactor(n_neighbors=self.k, novelty=True).fit(self.rows)
            return -self.fallback.decision_function(values)
        dist = np.take_along_axis(distances, indices, axis=1)
        density = self.local_density(indices, dist)
        return (self.density[indices] / density[:, None]).mean(axis=1) - 1.5


def centered(scores, reference):
    scale = reference.std()
    return (scores - np.median(reference)) / (scale if scale >= 1e-8 else 1.)


@dataclass(frozen=True)
class PopulationSetting:
    quality: str
    weight: float
    base_threshold: float
    hr_threshold: float


class PopulationBank:
    def __init__(self, data, subjects):
        self.data = data
        self.subjects = set(subjects)
        self.baseline = data.loc[data["state"].eq("baseline")]
        self.by_subject = {s: data.loc[data["subject"].eq(s)] for s in subjects}
        self.models = {}
        self.scores = {}

    def usable(self, data, quality):
        return model.hr_usable(data.assign(**{model.QUALITY_COL: data[quality]}))

    def score(self, subject, excluded, quality, weight):
        excluded = tuple(sorted(excluded))
        assert subject in excluded
        score_key = (subject, excluded, quality, weight)
        if score_key in self.scores:
            return self.scores[score_key]
        models_key = (excluded, quality, weight)
        if models_key not in self.models:
            train = self.baseline.loc[~self.baseline["subject"].isin(excluded)]
            assert set(train["subject"]) == self.subjects.difference(excluded)
            hr_train = train.loc[self.usable(train, quality)]
            base_key = (excluded, "base_only", weight)
            if base_key not in self.models:
                base = model.fit_lof(train, model.BASE_FEATURES, mean_weight=weight)
                np.testing.assert_allclose(base["scaler"].mean_, train[model.BASE_FEATURES].mean())
                self.models[base_key] = base
            base = self.models[base_key]
            hr = model.fit_lof(hr_train, model.HR_FEATURES, model.MIN_HR_TRAIN, mean_weight=weight)
            np.testing.assert_allclose(hr["scaler"].mean_, hr_train[model.HR_FEATURES].mean())
            assert base["model"].n_samples_fit_ == len(train) and hr["model"].n_samples_fit_ == len(hr_train)
            self.models[models_key] = base, hr
        base, hr = self.models[models_key]
        test = self.by_subject[subject]
        mask = self.usable(test, quality).to_numpy()
        scores = np.full((len(test), 2), np.nan)
        scores[:, 0] = model.lof_score(base, test)
        if mask.any():
            scores[mask, 1] = model.lof_score(hr, test.loc[mask])
        self.scores[score_key] = scores, mask
        return self.scores[score_key]

    def select(self, outer, inner):
        rows = []
        for quality, weight in product(QUALITY_COLUMNS, POPULATION_WEIGHTS):
            results = [self.score(s, (outer, s), quality, weight) for s in inner]
            scores = np.concatenate([np.where(mask, score[:, 1], score[:, 0]) for score, mask in results])
            mask = np.concatenate([mask for _, mask in results])
            states = np.concatenate([self.by_subject[s]["state"].to_numpy() for s in inner])
            normal, stress = states == "baseline", states == "stress"
            thresholds = np.array(list(product(BASE_THRESHOLDS, HR_THRESHOLDS)))
            detection = scores[:, None] > np.where(mask[:, None], thresholds[:, 1], thresholds[:, 0])
            fp = detection[normal].sum(axis=0)
            tp = detection[stress].sum(axis=0)
            for i, (base, hr) in enumerate(thresholds):
                rows.append({
                    "outer": outer, "quality": quality, "weight": weight,
                    "base_threshold": base, "hr_threshold": hr,
                    "balanced_accuracy_pct": 50 * (1 - fp[i] / normal.sum() + tp[i] / stress.sum()),
                    "f1_pct": 100 * 2 * tp[i] / (tp[i] + fp[i] + stress.sum()),
                    "normal_fpr_pct": 100 * fp[i] / normal.sum(),
                    "stress_tpr_pct": 100 * tp[i] / stress.sum(),
                })
        ranking = pd.DataFrame(rows).sort_values(
            ["balanced_accuracy_pct", "f1_pct", "normal_fpr_pct", "quality", "weight", "base_threshold", "hr_threshold"],
            ascending=[False, False, True, True, False, True, True]
        ).reset_index(drop=True)
        best = ranking.iloc[0]
        return PopulationSetting(best.quality, best.weight, best.base_threshold, best.hr_threshold), ranking


class FastSubject:
    def __init__(self, stream, population_scores, hr_usable, setting):
        payload, self.signal_ok, exercise, self.audit = stream
        self.values = payload[model.HR_FEATURES].to_numpy()
        self.exercise = np.asarray(exercise)
        self.scores = population_scores
        self.hr_usable = hr_usable
        self.setting = setting
        self.models = {}
        self.collection_cache = {}
        self.suffixes = {}

    def fit(self, ids, branch, eda_weight, hr_weight):
        if branch == 1:
            ids = tuple(i for i in ids if self.hr_usable[i])
        key = (ids, branch, eda_weight, hr_weight)
        if key not in self.models:
            values = self.values[list(ids), :6 + branch]
            minimum = model.MIN_HR_TRAIN if branch else 4
            if len(values) < minimum:
                self.models[key] = None
            else:
                full = SmallLOF(values, eda_weight, hr_weight)
                loo = np.array([
                    SmallLOF(np.delete(values, i, axis=0), eda_weight, hr_weight).score(values[i:i + 1])[0]
                    for i in range(len(values))
                ])
                self.models[key] = full, loo, ids
        return self.models[key]

    def collection(self, eda_weight, margin, quantile, mix):
        key = (eda_weight, margin, quantile, mix)
        if key in self.collection_cache:
            return self.collection_cache[key]
        ids, records = [], []
        for i, exercise in enumerate(self.exercise):
            count = len(ids)
            if count == 15:
                break
            branch = int(self.hr_usable[i])
            if count < 5:
                stage = "Population"
                score = self.scores[i, branch]
                threshold = (self.setting.base_threshold, self.setting.hr_threshold)[branch]
            else:
                stage = "Combined"
                fitted = self.fit(tuple(ids), branch, eda_weight, 1.)
                if fitted is None and branch == 1:
                    branch = 0
                    fitted = self.fit(tuple(ids), branch, eda_weight, 1.)
                estimator, loo, training_ids = fitted
                pop_reference = self.scores[list(training_ids), branch]
                weight = 1 - mix
                calibration = mix * centered(pop_reference, pop_reference) + weight * centered(loo, loo)
                threshold = np.quantile(calibration, quantile)
                personal = estimator.score(self.values[i:i + 1, :6 + branch])[0]
                score = mix * centered(self.scores[i, branch], pop_reference) + weight * centered(personal, loo)
            anomaly = score > threshold
            can_collect = (score <= threshold + margin and self.signal_ok[i]
                           and exercise != "exercise" and (not anomaly or exercise != "unknown"))
            if can_collect:
                ids.append(i)
            records.append((stage, "HR" if branch else "BASE", float(score), float(threshold), bool(anomaly),
                            bool(anomaly), "stress_amusement" if anomaly else "normal", exercise, count,
                            len(ids), bool(can_collect)))
        self.collection_cache[key] = records, tuple(ids)
        return records, tuple(ids)

    def predict(self, params, quantile, mix):
        prefix, ids = self.collection(params.combined_eda, params.margin, quantile, mix)
        start = len(prefix)
        key = (ids, start, params.personal_eda, params.personal_hr, quantile)
        if key not in self.suffixes:
            suffix = []
            if start < len(self.values):
                assert len(ids) == 15 and max(ids) < start
                base = self.fit(ids, 0, params.personal_eda, 1.)
                hr = self.fit(ids, 1, params.personal_eda, params.personal_hr) if params.personal_hr else None
                routes = self.hr_usable[start:] & (hr is not None)
                n = len(routes)
                scores, thresholds = np.empty(n), np.empty(n)
                for branch, fitted, mask in [(0, base, ~routes), (1, hr, routes)]:
                    if mask.any():
                        estimator, loo, _ = fitted
                        scores[mask] = estimator.score(self.values[start:, :6 + branch][mask])
                        thresholds[mask] = np.quantile(loo, quantile)
                for route, score, threshold, exercise in zip(routes, scores, thresholds, self.exercise[start:]):
                    anomaly = bool(score > threshold)
                    forwarded = anomaly and exercise != "exercise"
                    outcome = "stress_amusement" if forwarded else "exercise" if anomaly else "normal"
                    suffix.append(("Personal QualitySwitch", "HR" if route else "BASE",
                                   score, threshold, anomaly, forwarded, outcome, exercise, 15, 15, False))
            self.suffixes[key] = suffix
        records = prefix + self.suffixes[key]
        columns = ["active_model", "branch", "anomaly_score", "threshold", "anomaly", "stress_amusement",
                   "next_step", "exercise_state", "normal_count_before", "normal_count_after", "collected"]
        return pd.concat([self.audit, pd.DataFrame(records, columns=columns)], axis=1)


class FastEvaluator:
    def __init__(self, subjects, outer, streams, bank, setting, quantile=.95, mix=.5):
        self.subjects = subjects
        self.quantile = quantile
        self.mix = mix
        self.cases = {}
        for s in subjects:
            excluded = (s,) if outer is None or s == outer else (s, outer)
            scores, mask = bank.score(s, excluded, setting.quality, setting.weight)
            self.cases[s] = FastSubject(streams[s], scores, mask, setting)

    def evaluate(self, params):
        frames = [self.cases[s].predict(params, self.quantile, self.mix) for s in self.subjects]
        return pd.concat(frames, ignore_index=True), "nested_fresh_replay"
