"""Read installed build capabilities and official apt package metadata."""
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sysconfig

report = dict(commands={name: shutil.which(name) for name in ('apt-cache', 'apt-get', 'dpkg-deb', 'g++')},
              expected_python_include=sysconfig.get_path('include'),
              expected_config_header=sysconfig.get_config_h_filename())
for name in ('libpython3.10-dev', 'python3.10-dev'):
    result = subprocess.run(['apt-cache', 'show', name], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
    report[name] = '\n'.join(line for line in result.stdout.splitlines()
        if line.startswith(('Package:', 'Version:', 'Filename:', 'Size:', 'SHA256:', 'Depends:')))
print(json.dumps(report, indent=2))
