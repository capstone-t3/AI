import os, sys, tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ['DETECTOR_STATE_DIR']=tempfile.mkdtemp()
import numpy as np
import pipeline
from stages.detector_store import DetectorStore
from fastapi.testclient import TestClient
from server import app
w=dict(eda_mean=12.,eda_std=.8,eda_slope=0.,acc_mean=63.4,acc_std=.3,acc_max=66.,bvp_pass_70_min10=False)
c=TestClient(app)
assert c.get('/health').status_code==200
assert c.post('/classify',json={'window':w}).status_code==200
r=c.post('/predict',json={'child_id':'test','window':w,'request_id':'one'})
assert r.status_code==200 and r.json()['status']=='classified'
assert c.post('/predict',json={'child_id':'test','window':w,'request_id':'one'}).json()==r.json()
assert c.get('/children/test').status_code==200
assert c.delete('/children/test').status_code==200
raw=np.column_stack([np.zeros(1920),np.zeros(1920),64+np.sin(np.arange(1920)/3)]).tolist()
b=pipeline._to_b_window(dict(w,acc_raw=raw,hr_raw=[80.]*60))
d=pipeline.store.get('test')
e=d.predict_exercise(b['acc_10s_windows']); assert e['used_exercise_models']==['C']*6
b=pipeline._to_b_window(dict(w,acc_raw=raw)); assert d.predict_exercise(b['acc_10s_windows'])['used_exercise_models']==['B']*6
assert d.predict_exercise([{'acc_mean':64}]*6) is None
for n in (4,5,14,15):
 d.normal_candidates=[pipeline._to_b_window(dict(w,eda_mean=1+i*.03,eda_std=.03+i*.001,acc_std=1+i*.01)) for i in range(n)]
 d.update_model()
 r=d.predict(dict(b,eda_mean=100.))
 assert r['active_model']==('Population' if n<5 else 'Combined' if n<15 else 'Personal QualitySwitch')
 if n<15: assert 'exercise_valid' not in r
 else: assert r['exercise_valid']
pipeline.store.save('test'); d2=DetectorStore().get('test'); assert len(d2.normal_candidates)==15
assert d2.predict(dict(b,eda_mean=100.))['anomaly_score']==d.predict(dict(b,eda_mean=100.))['anomaly_score']
print('PASS: API, replay, reset, B/C, missing features, stage boundaries, state restore')
