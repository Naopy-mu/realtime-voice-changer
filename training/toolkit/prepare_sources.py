"""Fetch the pinned, public Beatrice trainer and verify every source/asset.

No model is executed and no private corpus is uploaded by this command.
The .git directory is only a locator for upstream's repo_root() function.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import urlopen

REPOSITORY = 'fierce-cats/beatrice-trainer'
REVISION = 'f34836de014b86956096878aecb8d3b17feaaa0b'
SOURCE_SHA256 = 'c191a4fabdb63730b749fc2fbbe27384223fc27862a06a0d9db713bdee688e83'


def safe_path(folder, name):
    parts = name.split('/')
    if (name.startswith('/') or '\\' in name
            or any(not p or p in ('.', '..') or ':' in p or p.rstrip(' .') != p for p in parts)):
        raise ValueError(f'Unsafe upstream path: {name}')
    destination = folder.joinpath(*parts)
    for parent in (destination, *destination.parents):
        attributes = getattr(parent.lstat(), 'st_file_attributes', 0) if parent.exists() else 0
        if parent.is_symlink() or attributes & 0x400:
            raise ValueError(f'Symlink/reparse path refused: {parent}')
        if parent == folder:
            break
    if not destination.resolve().is_relative_to(folder.resolve()):
        raise ValueError(f'Path escaped source folder: {name}')
    return destination


def verify(blob, entry):
    if len(blob) != entry['size']:
        raise ValueError('Unexpected byte count: '+entry['path'])
    digest = hashlib.sha256(blob).hexdigest()
    if entry.get('sha256'):
        if digest != entry['sha256']:
            raise ValueError('SHA256 mismatch: '+entry['path'])
    else:
        git_hash = hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()
        if git_hash != entry['git_blob_id']:
            raise ValueError('Git blob hash mismatch: '+entry['path'])
    return digest


def fetch_one(folder, entry):
    destination = safe_path(folder, entry['path'])
    if destination.is_file():
        blob = destination.read_bytes()
    else:
        url = f'https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{quote(entry["path"])}'
        for attempt in range(3):
            try:
                with urlopen(url, timeout=45) as response:
                    blob = response.read(entry['size']+1)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(attempt+1)
        verify(blob, entry)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name+'.part')
        if temporary.is_symlink():
            raise ValueError('Symlink temporary path refused')
        temporary.write_bytes(blob)
        temporary.replace(destination)
    digest = verify(blob, entry)
    return dict(path='upstream/'+entry['path'], sha256=digest, size=len(blob))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    kit = Path(__file__).resolve().parent.parent
    parser.add_argument('--manifest', type=Path, default=kit/'upstream_manifest.json')
    parser.add_argument('--destination', type=Path, default=kit/'upstream')
    parser.add_argument('--report', type=Path, default=kit/'upstream_source_report.json')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    if manifest['repository'] != REPOSITORY or manifest['revision'] != REVISION:
        raise ValueError('The reviewed upstream revision does not match.')
    entries = [e for e in manifest['repository_files'] if
               e['path'].startswith(('assets/', 'beatrice_trainer/'))
               or e['path'] in ('README.md', 'LICENSE', 'pyproject.toml')]
    if len({e['path'] for e in entries}) != len(entries):
        raise ValueError('Duplicate upstream paths')
    if any(not isinstance(e['size'], int) or not 0 <= e['size'] <= 400_000_000 for e in entries):
        raise ValueError('Invalid upstream size')
    if sum(e['size'] for e in entries) > 600_000_000:
        raise ValueError('Unexpected upstream size total')
    args.destination.mkdir(parents=True, exist_ok=True)
    files, failures = [], []
    with ThreadPoolExecutor(max_workers=max(1, min(8, args.workers))) as executor:
        futures = {executor.submit(fetch_one, args.destination, entry): entry for entry in entries}
        for future in as_completed(futures):
            try:
                files.append(future.result())
            except Exception as error:
                failures.append(dict(path=futures[future]['path'], error=str(error)))
            count = len(files)+len(failures)
            if count % 100 == 0:
                print(f'Checked {count}/{len(entries)} files; failures {len(failures)}', flush=True)
    files.sort(key=lambda item: item['path'])
    source = next((e for e in files if e['path'] == 'upstream/beatrice_trainer/__main__.py'), None)
    if source is None or source['sha256'] != SOURCE_SHA256:
        failures.append(dict(path='trainer', error='Reviewed trainer SHA256 does not match'))
    if not failures:
        locator = safe_path(args.destination, '.git/SNAPSHOT_LOCATOR')
        locator.parent.mkdir(exist_ok=True)
        locator.write_text(
            'Locator for the official trainer repo_root(); snapshot '+REVISION+'\n', encoding='utf-8')
    report = dict(ok=not failures, repository=REPOSITORY, revision=REVISION,
                  source_sha256=SOURCE_SHA256, files=files,
                  total_bytes=sum(e['size'] for e in files), failures=failures,
                  upstream_modified=False, git_directory='Locator marker only, not version history')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('ok', 'revision', 'total_bytes', 'failures')}, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
