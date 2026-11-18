"""Detached, logged task runner for this user's private university workspace.

No credentials, system changes, scheduler submission, or other-user operations.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

WORK = Path(__file__).resolve().parent
KIT = WORK / 'KokageMonoTraining'
JOBS = WORK / 'jobs'


def write_json(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start', 'worker', 'status'])
    parser.add_argument('id')
    parser.add_argument('--kind', choices=['bootstrap', 'smoke', 'main'])
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    if not re.fullmatch('[a-z][a-z0-9-]{0,47}', args.id):
        parser.error('Invalid job ID')
    if not WORK.is_relative_to(Path.home().resolve() / 'notebook'):
        raise ValueError('Runner must reside in this private notebook workspace')
    JOBS.mkdir(exist_ok=True, mode=0o700)
    state_path = JOBS / (args.id + '.json')
    log_path = JOBS / (args.id + '.log')
    if args.action == 'status':
        state = json.loads(state_path.read_text())
        try:
            os.kill(state['pid'], 0)
            state['pid_exists'] = True
        except ProcessLookupError:
            state['pid_exists'] = False
        if log_path.exists():
            with log_path.open('rb') as stream:
                stream.seek(max(0, log_path.stat().st_size - 12000))
                state['log_tail'] = stream.read().decode('utf-8', errors='replace')
        print(json.dumps(state, indent=2))
        return
    if not args.kind:
        parser.error('--kind is required')
    if args.action == 'start':
        # Serialize launch until the worker has published its state. Unknown
        # exit states require inspection, even if the supervisor PID vanished.
        launch_lock = (JOBS / '.launch.lock').open('a')
        fcntl.flock(launch_lock, fcntl.LOCK_EX)
        if state_path.exists() or log_path.exists():
            raise FileExistsError('Refusing to overwrite a previous task')
        for previous in JOBS.glob('*.json'):
            state = json.loads(previous.read_text())
            if state.get('exit_code') is None:
                raise RuntimeError('Previous task is active or unreconciled: ' + previous.stem)
        with log_path.open('xb') as log:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), 'worker', args.id,
                 '--kind', args.kind, '--gpu', str(args.gpu)],
                cwd=WORK, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
        deadline = time.monotonic() + 5
        while not state_path.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        if not state_path.exists():
            raise RuntimeError('Worker did not publish state; inspect its log before retrying')
        launch_lock.close()
        print(json.dumps(dict(id=args.id, pid=process.pid, log=str(log_path))))
        return
    state = dict(id=args.id, kind=args.kind, pid=os.getpid(),
                 started_utc=datetime.now(timezone.utc).isoformat(), exit_code=None)
    write_json(state_path, state)
    started = time.monotonic()
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1',
               CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4',
               TORCH_HOME=str(WORK / 'torch-cache'))
    if args.kind == 'bootstrap':
        if (WORK / 'python-headers/usr/include/python3.10/Python.h').is_file():
            env['PYTHON_BUILD_HEADERS'] = str(WORK / 'python-headers/usr/include')
        command = ['bash', 'toolkit/setup_server.sh', '/usr/bin/python3.10']
    else:
        command = [str(KIT / '.venv-training/bin/python'), '-I',
                   'toolkit/run_training.py', '--allocation-confirmed',
                   '--output-name', args.id]
        if args.kind == 'smoke':
            command.append('--smoke')
    state['command'] = command
    state['environment'] = {key: env[key] for key in (
        'CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
        'MKL_NUM_THREADS', 'TORCH_HOME')}
    write_json(state_path, state)
    try:
        os.nice(10)
        state['exit_code'] = subprocess.call(command, cwd=KIT, env=env)
    except Exception as exc:
        state['exit_code'] = -1
        state['error'] = type(exc).__name__ + ': ' + str(exc)
        print(state['error'], flush=True)
    state['elapsed_seconds'] = time.monotonic() - started
    state['finished_utc'] = datetime.now(timezone.utc).isoformat()
    write_json(state_path, state)


if __name__ == '__main__':
    main()
