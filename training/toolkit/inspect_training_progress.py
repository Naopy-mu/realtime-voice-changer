"""Bounded view of this task's own files and aggregate GPU utilization."""
import json
from pathlib import Path
import subprocess

work = Path.home() / 'notebook/koeswitch-kokage-20261118'
report = {'jobs': []}
for state_path in sorted((work / 'jobs').glob('*.json')):
    state = json.loads(state_path.read_text())
    log_path = state_path.with_suffix('.log')
    if log_path.exists():
        with log_path.open('rb') as stream:
            stream.seek(max(0, log_path.stat().st_size - 9000))
            state['log_tail'] = stream.read().decode('utf-8', errors='replace')
    report['jobs'].append(state)
kit = work / 'KokageMonoTraining'
if (work / 'extraction-report.json').exists():
    report['extraction'] = json.loads((work / 'extraction-report.json').read_text())
for path in sorted((kit / 'output').glob('*/runner_metadata.json')):
    state = json.loads(path.read_text())
    state.pop('training_hyperparameters', None)
    state.pop('identity', None)
    report.setdefault('training_runs', []).append(state)
result = subprocess.run([
    'nvidia-smi', '--query-gpu=index,name,memory.used,memory.free,utilization.gpu',
    '--format=csv,noheader'], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    text=True, timeout=10)
report['gpu_utilization'] = result.stdout.strip()
report['disk_free_bytes'] = __import__('shutil').disk_usage(work).free
print(json.dumps(report, indent=2))
