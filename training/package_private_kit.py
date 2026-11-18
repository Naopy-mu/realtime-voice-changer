"""Assemble and verify the private training transfer ZIP (never the public app ZIP)."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import stat
import subprocess
import sys
import uuid
import zipfile

BASE = Path(__file__).resolve().parent
KIT = BASE/'private-kit/KokageMonoTraining'
ARCHIVE = BASE/'KokageMono-private-training-kit.zip'


def sha_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    if not KIT.resolve().is_relative_to((BASE/'private-kit').resolve()):
        raise ValueError('Unexpected kit path')
    files = [KIT/name for name in ('README.md', 'selection.json', 'upstream_manifest.json',
                                   'upstream_source_report.json')]
    for directory in ('data', 'upstream', 'toolkit'):
        files.extend(p for p in (KIT/directory).rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts and p.suffix != '.pyc')
    entries = []
    for path in sorted(files):
        for ancestor in (path, *path.parents):
            if ancestor.is_symlink() or getattr(ancestor.lstat(), 'st_file_attributes', 0) & 0x400:
                raise ValueError('Symlink/reparse entry refused: '+str(ancestor))
            if ancestor == KIT:
                break
        relative = path.relative_to(KIT).as_posix()
        entries.append(dict(path=relative, size=path.stat().st_size, sha256=sha_file(path)))
    manifest_path = KIT/'package-manifest.json'
    manifest_path.write_text(json.dumps(dict(private_training_material=True,
        no_user_microphone_recordings=True, files=entries), ensure_ascii=False, indent=2), encoding='utf-8')
    temporary = ARCHIVE.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for entry in entries+[dict(path='package-manifest.json')]:
            path = KIT/entry['path']
            info = zipfile.ZipInfo('KokageMonoTraining/'+entry['path'], date_time=(2026, 11, 18, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | (0o700 if path.suffix == '.sh' else 0o600)) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes(), compresslevel=6)
    unpack = BASE/('package-check-'+uuid.uuid4().hex[:8])
    unpack.mkdir()
    with zipfile.ZipFile(temporary) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or archive.testzip() is not None:
            raise ValueError('Duplicate ZIP entries or invalid CRC')
        if any(not n.startswith('KokageMonoTraining/') or '..' in n.split('/') for n in names):
            raise ValueError('Unexpected ZIP path')
        archive.extractall(unpack)
    extracted = unpack/'KokageMonoTraining'
    for entry in entries:
        if sha_file(extracted/entry['path']) != entry['sha256']:
            raise ValueError('Extracted content hash mismatch: '+entry['path'])
    checks = {}
    for mode, args in (('smoke', ['--smoke']), ('main', ['--output-name', 'main'])):
        result = subprocess.run([sys.executable, '-I', str(extracted/'toolkit/run_training.py'),
                                 *args, '--check-only'], cwd=extracted,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, encoding='utf-8', timeout=90)
        if result.returncode != 0:
            raise ValueError('Extracted kit check failed: '+result.stderr[-4000:])
        checks[mode] = json.loads(result.stdout)
    if (extracted/'output').exists():
        raise ValueError('Check-only unexpectedly created training output')
    temporary.replace(ARCHIVE)
    report = dict(ok=True, archive=str(ARCHIVE), sha256=sha_file(ARCHIVE),
        bytes=ARCHIVE.stat().st_size, files=len(entries)+1,
        crc_ok=True, all_extracted_sha256_verified=True,
        extracted_check_only=checks, actual_gpu_training_started=False,
        extraction_directory=str(extracted))
    (BASE/'reports').mkdir(exist_ok=True)
    (BASE/'reports/training-kit-validation.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (BASE/'SHA256SUMS.txt').write_text(report['sha256']+'  '+ARCHIVE.name+'\n', encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('ok', 'bytes', 'files', 'sha256',
                          'crc_ok', 'all_extracted_sha256_verified', 'actual_gpu_training_started')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
