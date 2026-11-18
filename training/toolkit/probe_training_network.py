"""Read-only HTTPS check for the official dependency sources."""
import json
import urllib.request

results = []
for url in (
    'https://pypi.org/pypi/virtualenv/json',
    'https://bootstrap.pypa.io/virtualenv/3.10/virtualenv.pyz',
    'https://download.pytorch.org/whl/cu118/torch/',
):
    try:
        with urllib.request.urlopen(url, timeout=15) as response:
            row = dict(url=url, status=response.status,
                       content_length=response.headers.get('Content-Length'))
            if url.endswith('/json'):
                row['version'] = json.load(response)['info']['version']
            results.append(row)
    except Exception as exc:
        results.append(dict(url=url, error=type(exc).__name__, detail=str(exc)))
print(json.dumps(results, indent=2))
