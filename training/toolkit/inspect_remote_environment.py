"""Read-only facts for choosing a university training workspace and launcher."""
import json
import os
from pathlib import Path
import shutil
import subprocess


def run(args):
    try:
        p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=15)
        return dict(exit_code=p.returncode, stdout=p.stdout[:12000], stderr=p.stderr[:2000])
    except Exception as error:
        return dict(error=str(error))


home = Path.home()
commands = ['quota', 'docker', 'podman', 'conda', 'pueue', 'ts', 'qstat', 'nvidia-smi', 'tmux', 'nohup']
report = dict(home=str(home), cwd=os.getcwd(), commands={c:shutil.which(c) for c in commands})
report['quota'] = run(['quota', '-s'])
report['gpu_status'] = run(['nvidia-smi', '--query-gpu=index,name,memory.free,memory.used,utilization.gpu,compute_mode', '--format=csv,noheader'])
report['python_venv'] = run(['python3', '-m', 'venv', '--help'])
report['allocation_markers'] = {k:os.environ[k] for k in
    ('CUDA_VISIBLE_DEVICES', 'SLURM_JOB_ID', 'PBS_JOBID', 'JUPYTERHUB_USER') if k in os.environ}
report['system_messages'] = {}
for name in ('/etc/motd', '/etc/issue'):
    path = Path(name)
    if path.is_file():
        report['system_messages'][name] = path.read_text(errors='replace')[:12000]
report['system_training_locations'] = {}
for directory in ('/opt', '/usr/local/bin', '/usr/local/share/doc'):
    path = Path(directory)
    if path.is_dir():
        report['system_training_locations'][directory] = [p.name for p in path.iterdir()
            if any(k in p.name.lower() for k in ('gpu', 'cuda', 'conda', 'jupyter', 'queue', 'ced'))][:50]
print(json.dumps(report, ensure_ascii=False, indent=2))
