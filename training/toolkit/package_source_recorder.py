"""Package recorder binaries and notices; never include private recordings."""
from importlib import metadata
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

training = Path(__file__).resolve().parents[1]
release = training / 'recorder/dist/0.1.6/KoeSwitch-SourceRecorder'
if not (release / 'KoeSwitch-SourceRecorder.exe').is_file():
    raise FileNotFoundError('Build the 0.1.6 recorder before packaging')
notices = release / 'licenses'
notices.mkdir(exist_ok=True)
packages = ('numpy', 'scipy', 'sounddevice', 'cffi', 'pycparser', 'pyreadline3')
manifest = []
for name in packages:
    distribution = metadata.distribution(name)
    copied = []
    for item in distribution.files or []:
        filename = Path(str(item)).name.lower()
        if not filename.startswith(('license', 'copying', 'notice')):
            continue
        source = Path(distribution.locate_file(item))
        if source.is_file():
            target = notices / (name + '-' + str(item).replace('/', '_').replace('\\', '_'))
            shutil.copy2(source, target)
            copied.append(target.name)
    manifest.append(dict(name=name, version=distribution.version, notices=copied))
runtime = Path(sys.base_prefix)
for source in [runtime / 'LICENSE.txt', *(runtime / 'tcl').glob('*/license*')]:
    if source.is_file():
        shutil.copy2(source, notices / (source.parent.name + '-' + source.name))
shutil.copy2(training.parent / 'LICENSE', notices / 'KoeSwitch-LICENSE.txt')
(notices / 'DEPENDENCIES.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
archive_path = training / 'KoeSwitch-SourceRecorder-win-x64.zip'
files = [path for path in release.rglob('*') if path.is_file()]
for path in files:
    if path.suffix.lower() == '.wav' or 'recordings' in path.relative_to(release).parts:
        raise ValueError('Private audio must not enter recorder distribution')
    if path.is_symlink():
        raise ValueError('Symlink refused')
with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
    for path in files:
        archive.write(path, 'KoeSwitch-SourceRecorder/' + path.relative_to(release).as_posix())
with zipfile.ZipFile(archive_path) as archive:
    if archive.testzip() is not None:
        raise ValueError('ZIP CRC failed')
report = dict(path=str(archive_path), bytes=archive_path.stat().st_size,
              files=len(files), sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),
              crc_ok=True, contains_recordings=False)
(training / 'reports/recorder-package.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
