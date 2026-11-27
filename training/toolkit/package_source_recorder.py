"""Package recorder binaries and notices; never include private recordings."""
from importlib import metadata
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

training = Path(__file__).resolve().parents[1]
version = '0.1.8'
release = training / 'recorder' / 'dist' / version / 'KoeSwitch-SourceRecorder'
if not (release / 'KoeSwitch-SourceRecorder.exe').is_file():
    raise FileNotFoundError(f'Build the {version} recorder before packaging')
notices = release / 'licenses'
notices.mkdir(exist_ok=True)
packages = ('numpy', 'scipy', 'sounddevice', 'cffi', 'pycparser', 'pyreadline3',
            'onnxruntime', 'coloredlogs', 'flatbuffers', 'packaging', 'protobuf',
            'sympy', 'mpmath', 'humanfriendly')
manifest = []
for name in packages:
    distribution = metadata.distribution(name)
    copied = []
    for item in distribution.files or []:
        filename = Path(str(item)).name.lower()
        if not filename.startswith(('license', 'copying', 'notice', 'thirdpartynotices')):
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
archive_path = training / f'KoeSwitch-SourceRecorder-{version}-win-x64.zip'
packaged_entries = {'KoeSwitch-SourceRecorder.exe', 'README.md', 'ita-text-source.json', '_internal', 'licenses'}
files = sorted(path for path in release.rglob('*')
               if path.relative_to(release).parts[0] in packaged_entries and path.is_file())
for path in files:
    if (path.suffix.lower() in ('.wav', '.pth', '.onnx', '.toml', '.vst3')
            or path.name.lower() == 'settings.json' or 'recordings' in path.relative_to(release).parts):
        raise ValueError('Private recordings and model assets must not enter recorder distribution')
    if path.is_symlink():
        raise ValueError('Symlink refused')
with tempfile.TemporaryDirectory(dir=training, prefix='recorder-package-') as temporary:
    staged = Path(temporary) / archive_path.name
    with zipfile.ZipFile(staged, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, 'KoeSwitch-SourceRecorder/' + path.relative_to(release).as_posix())
    with zipfile.ZipFile(staged) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP CRC failed')
    with staged.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    staged.replace(archive_path)
report = dict(path=str(archive_path), bytes=archive_path.stat().st_size,
              files=len(files), sha256=digest,
              crc_ok=True, contains_recordings=False)
report_path = training / 'reports' / f'recorder-package-{version}.json'
report_path.parent.mkdir(exist_ok=True)
report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps(report, indent=2))
