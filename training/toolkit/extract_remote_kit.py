"""Verify and safely merge the private kit into our fresh task directory."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile

WORK = Path.home() / 'notebook/koeswitch-kokage-20261118'
ARCHIVE = WORK / 'KokageMono-private-training-kit.zip'
EXPECTED = '14b891ea9a91a84a8b3aa2fbe60d2509d870d9b7415065ae9595b597f7c18491'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


if WORK.is_symlink() or ARCHIVE.is_symlink() or digest(ARCHIVE) != EXPECTED:
    raise ValueError('Archive path or SHA256 mismatch')
root = WORK.resolve()
overlays = []
count = 0
with zipfile.ZipFile(ARCHIVE) as archive:
    entries = archive.infolist()
    names = set()
    for entry in entries:
        path = PurePosixPath(entry.filename)
        if (not path.parts or path.parts[0] != 'KokageMonoTraining'
                or path.is_absolute() or '..' in path.parts
                or '\\' in entry.filename or entry.filename in names
                or stat.S_ISLNK(entry.external_attr >> 16)):
            raise ValueError('Unsafe/duplicate archive path')
        names.add(entry.filename)
        destination = root.joinpath(*path.parts)
        if not destination.resolve().is_relative_to(root):
            raise ValueError('Path escapes task directory')
        for parent in (destination, *destination.parents):
            if parent.is_symlink():
                raise ValueError('Symlink refused')
            if parent == root:
                break
    for entry in entries:
        destination = root.joinpath(*PurePosixPath(entry.filename).parts)
        if entry.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            continue
        if destination.exists():
            original = hashlib.sha256(archive.read(entry)).hexdigest()
            deployed = digest(destination)
            if original != deployed:
                if entry.filename != 'KokageMonoTraining/toolkit/setup_server.sh':
                    raise ValueError('Refusing to replace different existing file: ' + entry.filename)
                overlays.append(dict(path=entry.filename, archive_sha256=original,
                                     deployed_sha256=deployed,
                                     reason='private venv bootstrap without system ensurepip'))
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, destination.open('xb') as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
        count += 1
report = dict(archive_sha256=EXPECTED, extracted_files=count, overlays=overlays,
              audio_redistribution='private user training workspace only')
(WORK / 'extraction-report.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
