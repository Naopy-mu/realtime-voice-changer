#!/usr/bin/env python3
"""Print minimal server facts without installing packages or running GPU compute."""
import argparse
try:
    from importlib import metadata
except ImportError:
    metadata = None
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def command_result(arguments):
    try:
        result = subprocess.run(arguments, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                universal_newlines=True, timeout=15, check=False)
        return dict(exit_code=result.returncode, stdout=result.stdout[:12000], stderr=result.stderr[:2000])
    except (OSError, subprocess.TimeoutExpired) as error:
        return dict(error=str(error))


def collect():
    versions = {}
    for package in ('torch', 'torchaudio', 'numpy', 'pyworld', 'soundfile'):
        if metadata is None:
            versions[package] = None
            continue
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    available = {name: shutil.which(name) for name in (
        'python3.12', 'python3.11', 'python3.10', 'python3',
        'sbatch', 'srun', 'qsub', 'bsub', 'nvidia-smi', 'gcc')}
    gpu = command_result([
        available['nvidia-smi'], '--query-gpu=name,memory.total,driver_version',
        '--format=csv,noheader']) if available['nvidia-smi'] else dict(error='nvidia-smi not found')
    return dict(
        os=platform.system(), release=platform.release(), architecture=platform.machine(),
        python_version=platform.python_version(), python_executable=sys.executable,
        packages_in_this_environment=versions, available_commands=available,
        free_bytes_in_current_directory=shutil.disk_usage(Path.cwd()).free,
        gpu_inventory=gpu, gpu_compute_started=False,
        note='No credentials, environment variables, hostnames, or other users\' GPU process list collected. No network connection or training started.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    rendered = json.dumps(collect(), ensure_ascii=False, indent=2)
    if args.output:
        if args.output.is_symlink():
            raise ValueError('Refusing symlink output')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered+'\n', encoding='utf-8')
    print(rendered)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
