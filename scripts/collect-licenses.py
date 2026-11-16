"""Copy dependency license notices without requiring build-only metadata at runtime."""
from importlib import metadata
from pathlib import Path
import json
import shutil
import sys

destination = Path(sys.argv[1])
destination.mkdir(parents=True, exist_ok=True)
manifest = []
for distribution in metadata.distributions():
    name = distribution.metadata.get('Name', 'unknown')
    package_dir = destination / name
    collected = []
    for entry in distribution.files or []:
        filename = Path(str(entry)).name.lower()
        if not (filename.startswith(('license', 'copying', 'notice')) or '/licenses/' in str(entry).replace('\\', '/').lower()):
            continue
        source = Path(distribution.locate_file(entry))
        if not source.is_file():
            continue
        safe_name = str(entry).replace('..', '_').replace('\\', '_').replace('/', '_')
        package_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, package_dir / safe_name)
        collected.append(safe_name)
    manifest.append({'name': name, 'version': distribution.version,
                     'license': distribution.metadata.get('License-Expression') or distribution.metadata.get('License', ''),
                     'homepage': distribution.metadata.get('Home-page', ''), 'notices': collected})
runtime_license = Path(sys.base_prefix) / 'LICENSE.txt'
if runtime_license.is_file():
    shutil.copy2(runtime_license, destination / 'Python-LICENSE.txt')
# Tcl/Tk are included by PyInstaller's hooks and have separate upstream notices.
for folder in (Path(sys.base_prefix) / 'tcl').glob('*'):
    if folder.is_dir():
        for source in folder.glob('license*'):
            if source.is_file():
                shutil.copy2(source, destination / f'{folder.name}-{source.name}')
(destination / 'DEPENDENCIES.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')

