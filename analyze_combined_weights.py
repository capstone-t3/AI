"""Combined 50:50 vs 25:75: 미탐, 오염, 단계별 성능 진단."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.cwd()
OUT_DIR = ROOT / 'results' / 'combined_weight_loso'
LOG_PATH = OUT_DIR / 'window_log_by_weight.csv'
if not LOG_PATH.exists():
    raise FileNotFoundError(f'먼저 가중치 비교 실험을 실행하세요: {LOG_PATH}')

weights = ['Pop50_Per50', 'Pop25_Per75']
df = pd.read_csv(LOG_PATH)
df = df[df['weight'].isin(weights)].copy()
required = ['weight','subject','start_sec','end_sec','state','active_model','anomaly','selected','normal_count_before','normal_count_after']
missing = set(required) - set(df.columns)
if missing:
    raise ValueError(f'로그 컬럼 누락: {sorted(missing)}')
for col in ['anomaly','selected']:
    df[col] = df[col].astype(str).str.strip().str.lower().map({'true':True,'false':False,'1':True,'0':False})
    if df[col].isna().any():
        raise ValueError(f'{col} 컬럼의 참/거짓 값을 확인하세요')
df['state'] = df['state'].astype(str).str.strip().str.lower()
df['subject'] = df['subject'].astype(str)
df = df.sort_values(['weight','subject','start_sec']).reset_index(drop=True)

# ① 참가자별 Stress 미탐: 두 가중치가 같은 윈도우를 평가하므로 직접 비교 가능
stress = df[df['state'] == 'stress'].copy()
stress['missed'] = ~stress['anomaly']
by_subject = stress.groupby(['weight','subject']).agg(stress_total=('missed','size'), missed=('missed','sum')).reset_index()
by_subject['miss_rate_pct'] = (100 * by_subject['missed'] / by_subject['stress_total']).round(2)
miss_wide = by_subject.pivot(index='subject',columns='weight',values='missed').fillna(0).astype(int)
miss_wide = miss_wide.reindex(columns=weights)
miss_wide['miss_change_25_minus_50'] = miss_wide[weights[1]] - miss_wide[weights[0]]
miss_wide = miss_wide.sort_values('miss_change_25_minus_50',ascending=False)

# 각 가중치에서 모델 단계별 오류 (단계별 분모는 가중치에 따라 달라질 수 있음)
stage_rows = []
for (w,stage),g in df.groupby(['weight','active_model'],sort=False):
    b = g[g['state']=='baseline']
    s = g[g['state']=='stress']
    stage_rows.append({'weight':w,'stage':stage,'baseline_total':len(b),
        'baseline_false_alarms':int(b['anomaly'].sum()),
        'baseline_fpr_pct':round(100*b['anomaly'].mean(),2) if len(b) else np.nan,
        'stress_total':len(s),'stress_missed':int((~s['anomaly']).sum()),
        'stress_tpr_pct':round(100*s['anomaly'].mean(),2) if len(s) else np.nan})
stage_df = pd.DataFrame(stage_rows).sort_values(['weight','stage'])

# 동일한 Stress 윈도우의 판정 변화: 50:50 탐지 -> 25:75 미탐 등
paired = stress.pivot_table(index=['subject','start_sec','end_sec'],columns='weight',values='anomaly',aggfunc='first')
paired = paired.dropna(subset=weights).reset_index()
paired['change'] = np.select([
    paired[weights[0]] & ~paired[weights[1]],
    ~paired[weights[0]] & paired[weights[1]],
    paired[weights[0]] & paired[weights[1]]
], ['50만 탐지 (25에서 미탐)','25만 탐지 (50에서 미탐)','둘 다 탐지'],default='둘 다 미탐')
paired_changes = paired.groupby('change').size().rename('windows').reset_index()

# ② 수집된 정상 후보 중 실제로 정상 아닌 것
selected = df[df['selected']].copy()
selected['contaminated'] = selected['state'] != 'baseline'
contam = selected[selected['contaminated']].copy()
contam = contam[['weight','subject','start_sec','end_sec','state','active_model','normal_count_before','normal_count_after']]
candidate_summary = selected.groupby(['weight','subject']).agg(
    selected_total=('selected','size'),baseline_selected=('contaminated',lambda x: int((~x).sum())),
    contaminated=('contaminated','sum')).reset_index()
candidate_summary['purity_pct'] = (100*candidate_summary['baseline_selected']/candidate_summary['selected_total']).round(2)
candidate_summary['converted'] = candidate_summary['selected_total'] >= 15

# ③ 50:50과 25:75에서 실제 단계가 달라진 윈도우
phase = df.pivot_table(index=['subject','start_sec','end_sec','state'],columns='weight',values='active_model',aggfunc='first')
phase = phase.dropna(subset=weights).reset_index()
phase['same_stage'] = phase[weights[0]] == phase[weights[1]]
phase_diff = phase[~phase['same_stage']].copy()

# ④ S17: 시간순 전체 로그, 오염 및 전환 위치 추적
s17 = df[df['subject']=='S17'].copy()
s17 = s17[['weight','subject','start_sec','end_sec','state','active_model','anomaly','selected','normal_count_before','normal_count_after']]
s17['contaminated_candidate'] = s17['selected'] & s17['state'].ne('baseline')

files = {
    'stress_miss_by_subject.csv':by_subject,
    'stress_miss_comparison.csv':miss_wide.reset_index(),
    'stage_performance.csv':stage_df,
    'paired_stress_decisions.csv':paired,
    'paired_stress_changes_summary.csv':paired_changes,
    'candidate_contamination.csv':contam,
    'candidate_purity_by_subject.csv':candidate_summary,
    'stage_changed_windows.csv':phase_diff,
    'S17_timeline.csv':s17,
}
for name,table in files.items():
    table.to_csv(OUT_DIR/name,index=False,encoding='utf-8-sig')

print('\n=== ① Stress 미탐 증가 참가자 (25:75 - 50:50) ===')
print(miss_wide.to_string())
print('\n=== 같은 Stress 윈도우 판정 변화 ===')
print(paired_changes.to_string(index=False))
print('\n=== ② 단계별 오탐/미탐 (각 단계 평가 개수 주의) ===')
print(stage_df.to_string(index=False))
print('\n=== 오염 후보 요약 ===')
print(contam.groupby(['weight','subject','state']).size().rename('count').to_string() if len(contam) else '오염 후보 없음')
print('\n=== ③ 가중치별 모델 단계가 달라진 윈도우 수 ===')
print(phase_diff.groupby(['subject','state']).size().rename('count').to_string() if len(phase_diff) else '없음')
print('\n=== ④ S17에서 수집된 비정상 후보 ===')
print(s17[s17['contaminated_candidate']].to_string(index=False))
print(f'\n분석 CSV {len(files)}개 저장 완료: {OUT_DIR.resolve()}')
print('주의: 전환 전후 성능은 데이터 구성/시점이 다르므로 인과적 개선 효과를 의미하지 않습니다.')
