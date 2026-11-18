"""Archive only our short-test inference bundle for Windows format validation."""
import hashlib
import json
from pathlib import Path
import zipfile

work = Path.home() / 'notebook/koeswitch-kokage-20261118'
source = work / 'KokageMonoTraining/output/smoke-01/paraphernalia_train_00000020'
destination = work / 'smoke-01-export.zip'
if destination.exists():
    raise FileExistsError(destination)
files = list(source.iterdir())
if len([path for path in files if path.suffix == '.bin']) != 5:
    raise ValueError('Expected five inference binaries')
if len([path for path in files if path.suffix == '.toml']) != 1:
    raise ValueError('Expected one model TOML')
manifest = []
with zipfile.ZipFile(destination, 'x', zipfile.ZIP_DEFLATED) as archive:
    for path in files:
        if path.is_symlink() or not path.is_file() or path.suffix not in ('.bin', '.toml', '.png'):
            raise ValueError('Unexpected export file')
        data = path.read_bytes()
        manifest.append(dict(name=path.name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        archive.writestr(source.name + '/' + path.name, data)
report = dict(path=str(destination), bytes=destination.stat().st_size,
              sha256=hashlib.sha256(destination.read_bytes()).hexdigest(), files=manifest,
              purpose='format and native CPU inference validation; not a finished voice')
(work / 'smoke-01-export-manifest.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
