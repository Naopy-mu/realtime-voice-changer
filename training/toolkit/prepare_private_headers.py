"""Download and unpack only official Ubuntu CPython headers in our workspace.

No package installation, maintainer scripts, sudo, or system-directory writes.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.error
import urllib.request

work = Path.home() / 'notebook/koeswitch-kokage-20261118'
downloads = work / 'header-downloads'
headers = work / 'python-headers'
downloads.mkdir(exist_ok=True)
metadata = subprocess.check_output(['apt-cache', 'show', 'libpython3.10-dev'], text=True)
candidates = []
for stanza in metadata.split('\n\n'):
    fields = dict(line.split(': ', 1) for line in stanza.splitlines() if ': ' in line and not line.startswith(' '))
    if fields.get('Version', '').startswith(('3.10.12-', '3.10.4-')):
        candidates.append(fields)
chosen = None
for fields in candidates:
    url = 'https://archive.ubuntu.com/ubuntu/' + fields['Filename']
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            payload = response.read(8 * 1024 * 1024 + 1)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            continue
        raise
    if len(payload) != int(fields['Size']) or hashlib.sha256(payload).hexdigest() != fields['SHA256']:
        raise ValueError('Official apt metadata and package do not match')
    package = downloads / Path(fields['Filename']).name
    if package.exists() and package.read_bytes() != payload:
        raise ValueError('Different package already exists')
    package.write_bytes(payload)
    # dpkg-deb extracts files only; it never installs this package or runs scripts.
    subprocess.run(['dpkg-deb', '-x', str(package), str(headers)], check=True)
    chosen = dict(url=url, version=fields['Version'], sha256=fields['SHA256'],
                  bytes=len(payload), scope=str(headers), package_installed=False)
    break
if chosen is None or not (headers / 'usr/include/python3.10/Python.h').is_file():
    raise RuntimeError('Could not obtain compatible CPython3.10 development headers')
(work / 'private-headers-source.json').write_text(json.dumps(chosen, indent=2) + '\n')
print(json.dumps(chosen, indent=2))
