"""Offline verification. Run with Python 3.10+.

For each version: check the dataset hash, run the mock tests, then rescore the
raw answers in results/answers with that version's own runner and compare the
outcome with the published report. No API key or network is needed.
"""
import hashlib,json,math,re,shutil,subprocess,sys,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent

def same(a,b):
 # Counts and text must match exactly. Means can differ in the last digits
 # between Python versions, so floats get a tiny tolerance.
 if type(a) is not type(b):return False
 if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
 if isinstance(a,list):return len(a)==len(b) and all(map(same,a,b))
 if isinstance(a,float):return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-12)
 return a==b

def rescore(d,r,answers):
 # run.json is rebuilt from the report. The runner refuses it unless it still
 # hashes to the original run ID.
 runner=next(d.glob('run_*.py'))
 run={k:r[k] for k in ('run_id','source','dataset','model','settings','limitations')}
 run['protocol']=re.search(r'^PROTOCOL *= *"(.+)"',runner.read_text('utf-8'),re.M)[1]
 with tempfile.TemporaryDirectory() as t:
  t=Path(t)
  (t/'run.json').write_text(json.dumps(run),'utf-8')
  shutil.copy(answers,t/'answers.jsonl')
  subprocess.run([sys.executable,runner.name,'--report-only','--out',str(t)],cwd=d,check=True,stdout=subprocess.DEVNULL)
  return json.loads((t/'report.json').read_bytes())

for d in sorted((root/'experiments').glob('v0.*')):
 r=json.loads((root/'results'/(d.name+'.json')).read_bytes())
 f=next(d.glob('*.jsonl'))
 if hashlib.sha256(f.read_bytes()).hexdigest()!=r['dataset']['sha256']:raise ValueError(d)
 if r['completed']!=r['scheduled']:raise ValueError(d)
 print(d.name,r['attempt_statuses'],flush=True)
 subprocess.run([sys.executable,'-m','unittest','discover'],cwd=d,check=True)
 if not same(rescore(d,r,root/'results'/'answers'/(d.name+'.jsonl')),r):raise ValueError(f'{d.name}: rescored answers do not match the report')
 print(d.name,'rescored',r['completed'],'raw answers: report reproduced',flush=True)

# Local Ollama runs of v0.6. A condition may have been skipped.
d=root/'experiments'/'v0.6'
for f in sorted((root/'results'/'local').glob('v0.6-*.json')):
 r=json.loads(f.read_bytes())
 if r['remaining']:raise ValueError(f)
 if not same(rescore(d,r,root/'results'/'answers'/'local'/(f.stem+'.jsonl')),r):raise ValueError(f'{f.stem}: rescored answers do not match the report')
 print('local',f.stem,'rescored',r['completed'],'raw answers: report reproduced',flush=True)

# The RSSI sequence audit has one report and one answer log per model.
d=root/'experiments'/'rssi-v0.1'
subprocess.run([sys.executable,'-m','unittest','discover'],cwd=d,check=True)
for f in sorted((root/'results'/'rssi-v0.1').glob('*.json')):
 r=json.loads(f.read_bytes())
 if r['completed_calls']!=r['scheduled_calls']:raise ValueError(f)
 run={k:r[k] for k in ('run_id','protocol','dataset','model','settings','limitations')}
 with tempfile.TemporaryDirectory() as t:
  t=Path(t)
  (t/'run.json').write_text(json.dumps(run),'utf-8')
  shutil.copy(root/'results'/'answers'/'rssi-v0.1'/(f.stem+'.jsonl'),t/'answers.jsonl')
  subprocess.run([sys.executable,'run_rssi.py','--report-only','--out',str(t)],cwd=d,check=True,stdout=subprocess.DEVNULL)
  if not same(json.loads((t/'report.json').read_bytes()),r):raise ValueError(f'{f.stem}: rescored answers do not match the report')
 print('rssi-v0.1',f.stem,'rescored',r['completed_calls'],'raw answers: report reproduced',flush=True)
print('All six suites, dataset hashes and rescored reports verified, the local v0.6 runs, and the RSSI sequence audit.')
