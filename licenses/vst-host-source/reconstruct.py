"""Reconstruct unchanged Pedalboard and all five git submodules; Python 3.11.14+."""
from pathlib import Path
import hashlib
import json
import sys
import tarfile

base = Path(__file__).resolve().parent
destination = Path(sys.argv[1] if len(sys.argv) > 1 else base / 'reconstructed').resolve()
if destination.exists():
    raise SystemExit(f'Destination already exists: {destination}')
entries = json.loads((base / 'SOURCES.json').read_text(encoding='utf-8'))['archives']
for item in entries:
    archive = base / item['file']
    if hashlib.sha256(archive.read_bytes()).hexdigest() != item['sha256']:
        raise SystemExit(f'SHA256 mismatch: {archive.name}')
destination.mkdir(parents=True)
for item in entries:
    output = destination / item['destination']
    output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(base / item['file']) as archive:
        members = []
        for member in archive.getmembers():
            parts = member.name.split('/', 1)
            if len(parts) < 2 or not parts[1]:
                continue
            member.name = parts[1]
            members.append(member)
        archive.extractall(output, members=members, filter='data')
print(destination / 'pedalboard-0.9.26')
