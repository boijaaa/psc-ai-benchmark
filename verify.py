"""Offline verification. Run with Python 3.10+."""
import hashlib,json,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
for d in sorted((root/'experiments').glob('v0.*')):
 r=json.loads((root/'results'/(d.name+'.json')).read_bytes())
 f=next(d.glob('*.jsonl'))
 if hashlib.sha256(f.read_bytes()).hexdigest()!=r['dataset']['sha256']:raise ValueError(d)
 if r['completed']!=r['scheduled']:raise ValueError(d)
 print(d.name,r['attempt_statuses'],flush=True)
 subprocess.run([sys.executable,'-m','unittest','discover'],cwd=d,check=True)
print('All six suites and dataset hashes verified.')
