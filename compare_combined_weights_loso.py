"""WESAD 15명 LOSO: Combined Population/Personal 가중치 비교.
원본 integrated_model.py는 수정하지 않습니다.
"""
from pathlib import Path
import re
import sys
import types
import numpy as np
import pandas as pd

ROOT = Path.cwd()
MODEL_PATH = ROOT / 'deployment' / 'integrated_model.py'
DATA_PATH = ROOT / 'results' / 'common' / 'wesad_common_all_quality_547.csv'
OUT_DIR = ROOT / 'results' / 'combined_weight_loso'
OUT_DIR.mkdir(parents=True, exist_ok=True)

WEIGHTS = {
    'Pop90_Per10': (0.90, 0.10),
    'Pop75_Per25': (0.75, 0.25),
    'Pop50_Per50': (0.50, 0.50),
    'Pop25_Per75': (0.25, 0.75),
}

for p in [MODEL_PATH, DATA_PATH]:
    if not p.is_file():
        raise FileNotFoundError(f'파일을 찾을 수 없습니다: {p}')

source = MODEL_PATH.read_text(encoding='utf-8')
# 원본 소스의 calibration/추론 가중치를 각각 변경. 일치 개수 검사.
PATTERNS = [
    (r'0\.75(?=\s*\*\s*zscore\(\s*self\.pop_cal\s*,\s*self\.pop_cal\s*\))', 0),
    (r'0\.25(?=\s*\*\s*zscore\(\s*self\.personal_loo\s*,\s*self\.personal_loo\s*\))', 1),
    (r'0\.75(?=\s*\*\s*zscore\(\s*\[pop_score\]\s*,\s*self\.pop_cal\s*\))', 0),
    (r'0\.25(?=\s*\*\s*zscore\(\s*\[per_score\]\s*,\s*self\.personal_loo\s*\))', 1),
]

def make_module(name, pop_weight, personal_weight):
    modified = source
    for pattern, which in PATTERNS:
        weight = (pop_weight, personal_weight)[which]
        modified, n = re.subn(pattern, f'{weight:.2f}', modified)
        if n != 1:
            raise RuntimeError(f'{name}: 가중치 치환 실패 ({n}개 일치): {pattern}')
    module_name = f'_weight_experiment_{name}'
    module = types.ModuleType(module_name)
    module.__file__ = str(MODEL_PATH.resolve())
    sys.modules[module_name] = module
    exec(compile(modified, str(MODEL_PATH), 'exec'), module.__dict__)
    return module

modules = {name: make_module(name, *weights) for name, weights in WEIGHTS.items()}
df = pd.read_csv(DATA_PATH)
required = {'subject', 'state', 'start_sec', 'end_sec', *modules['Pop75_Per25'].BASE_FEATURES,
            modules['Pop75_Per25'].QUALITY_COL}
missing = required - set(df.columns)
if missing:
    raise ValueError(f'데이터 CSV 필수 컬럼 누락: {sorted(missing)}')

df['state'] = df['state'].astype(str).str.strip().str.lower()
df['subject'] = df['subject'].astype(str).str.strip()
df = df.sort_values(['subject', 'start_sec']).reset_index(drop=True)
subjects = sorted(df['subject'].unique())

all_logs = []
all_subjects = []
all_candidates = []

for weight_name, (pop_weight, personal_weight) in WEIGHTS.items():
    mod = modules[weight_name]
    print(f'\n=== {weight_name} ({pop_weight:.0%}:{personal_weight:.0%}) ===')
    for subject in subjects:
        # LOSO: 평가 참가자의 데이터를 Population 학습에서 전부 제외
        train = df.loc[(df['subject'] != subject) & (df['state'] == 'baseline')].copy()
        train = train.dropna(subset=mod.BASE_FEATURES)
        population = mod.fit_lof(train, mod.BASE_FEATURES)
        if population is None:
            raise RuntimeError(f'{subject}: Population 학습 데이터 부족')

        # 운동 분류 입력이 없는 경우 기존 predict는 'need_acc_10s'로 진행.
        # 이 실험은 운동 분류가 아닌 anomaly 판정만 평가함.
        detector = mod.IntegratedStressDetector(population, exercise_model=None)
        test = df.loc[df['subject'] == subject].sort_values('start_sec')
        subject_logs = []
        for _, row in test.iterrows():
            window = row.to_dict()
            # 실험 데이터에 운동 원시신호가 있어도 이번에는 운동 분류 실행 안 함
            window.pop('acc_10s_windows', None)
            window.pop('acc_raw', None)
            prediction = detector.predict(window)
            record = {
                'weight': weight_name,
                'subject': subject,
                'start_sec': row['start_sec'],
                'end_sec': row['end_sec'],
                'state': row['state'],
                'selected': prediction['normal_count_after'] > prediction['normal_count_before'],
                **prediction,
            }
            subject_logs.append(record)
            all_logs.append(record)
            if record['selected']:
                all_candidates.append({
                    'weight': weight_name,
                    'subject': subject,
                    'start_sec': row['start_sec'],
                    'end_sec': row['end_sec'],
                    'state': row['state'],
                })

        sl = pd.DataFrame(subject_logs)
        base = sl[sl['state'] == 'baseline']
        stress = sl[sl['state'] == 'stress']
        selected = sl[sl['selected']]
        n = len(selected)
        first_personal = sl.loc[sl['active_model'] == 'Personal QualitySwitch', 'start_sec']
        all_subjects.append({
            'weight': weight_name,
            'subject': subject,
            'n_baseline': len(base),
            'n_stress': len(stress),
            'baseline_fpr_pct': 100 * base['anomaly'].mean() if len(base) else np.nan,
            'stress_tpr_pct': 100 * stress['anomaly'].mean() if len(stress) else np.nan,
            'n_selected': n,
            'selected_baseline': int((selected['state'] == 'baseline').sum()),
            'selected_stress': int((selected['state'] == 'stress').sum()),
            'selected_amusement': int((selected['state'] == 'amusement').sum()),
            'purity_pct': 100 * (selected['state'] == 'baseline').mean() if n else np.nan,
            'converted': n >= 15,
            'first_personal_sec': first_personal.iloc[0] if len(first_personal) else np.nan,
            'last_selected_sec': selected['start_sec'].max() if n else np.nan,
        })
        print(f'  {subject}: {n:2d}/15, 순도 {100*(selected["state"] == "baseline").mean() if n else np.nan:.1f}%')

logs = pd.DataFrame(all_logs)
subject_results = pd.DataFrame(all_subjects)
candidates = pd.DataFrame(all_candidates)
summary = []
for name, group in logs.groupby('weight', sort=False):
    subj = subject_results[subject_results['weight'] == name]
    baseline = group[group['state'] == 'baseline']
    stress = group[group['state'] == 'stress']
    chosen = group[group['selected']]
    summary.append({
        'weight': name,
        'baseline_fpr_pct': 100 * baseline['anomaly'].mean() if len(baseline) else np.nan,
        'stress_tpr_pct': 100 * stress['anomaly'].mean() if len(stress) else np.nan,
        'candidate_purity_pct': 100 * (chosen['state'] == 'baseline').mean() if len(chosen) else np.nan,
        'selected_total': len(chosen),
        'selected_stress': int((chosen['state'] == 'stress').sum()),
        'selected_amusement': int((chosen['state'] == 'amusement').sum()),
        'converted_subjects': int(subj['converted'].sum()),
        'conversion_pct': 100 * subj['converted'].mean(),
        'mean_first_personal_sec': subj['first_personal_sec'].mean(),
    })
summary_df = pd.DataFrame(summary).set_index('weight').reindex(WEIGHTS).reset_index()

logs.to_csv(OUT_DIR / 'window_log_by_weight.csv', index=False, encoding='utf-8-sig')
subject_results.to_csv(OUT_DIR / 'subject_results_by_weight.csv', index=False, encoding='utf-8-sig')
candidates.to_csv(OUT_DIR / 'selected_candidates_by_weight.csv', index=False, encoding='utf-8-sig')
summary_df.to_csv(OUT_DIR / 'summary_by_weight.csv', index=False, encoding='utf-8-sig')

print('\n=== 가중치별 전체 성능 (모든 단계 포함, 윈도우 기준) ===')
print(summary_df.round(2).to_string(index=False))
print('\n=== 미전환 참가자 ===')
for name in WEIGHTS:
    s = subject_results[(subject_results['weight'] == name) & (~subject_results['converted'])]
    print(name, ', '.join(f'{r.subject}({r.n_selected})' for r in s.itertuples()) or '없음')
print(f'\nCSV 저장 완료: {OUT_DIR.resolve()}')
print('주의: 동일 참가자 내 시간순 재학습 성능으로, 독립된 미래 테스트 성능은 아닙니다.')
