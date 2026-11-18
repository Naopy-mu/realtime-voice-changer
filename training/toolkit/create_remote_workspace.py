"""Create only a new, owner-private task workspace; no GPU computation."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

home = Path.home().resolve()
work = home/'notebook'/'koeswitch-kokage-20261118'
if not work.resolve().is_relative_to(home):
    raise ValueError('Workspace would leave the home directory')
if work.exists():
    raise ValueError('Task workspace already exists; review it before reuse')
if shutil.disk_usage(home).free < 10*1024**3:
    raise ValueError('Less than 10GiB free on the workspace filesystem')
work.mkdir(parents=True, mode=0o700)
work.chmod(0o700)
kit = work/'KokageMonoTraining'
(kit/'toolkit').mkdir(parents=True)
(kit/'reports').mkdir()
marker = dict(task='private-kokage-beatrice-training',
              archive_sha256='14b891ea9a91a84a8b3aa2fbe60d2509d870d9b7415065ae9595b597f7c18491',
              gpu_training_started=False)
(work/'workspace.json').write_text(json.dumps(marker, indent=2))
try:
    usage = subprocess.run(['du','-sk',str(home)], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=15).stdout
except Exception:
    usage = 'unavailable'
print(json.dumps(dict(workspace=str(work), kit=str(kit),
                     ensurepip_available=importlib.util.find_spec('ensurepip') is not None,
                     current_home_usage_kib=usage.strip(),
                     filesystem_free_bytes=shutil.disk_usage(home).free), indent=2))
