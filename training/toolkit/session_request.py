"""Submit one local request to the visible, user-authenticated SSH helper."""
import argparse
import json
from pathlib import Path
import re
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['status', 'exec', 'upload', 'download', 'close', 'response'])
    parser.add_argument('--command')
    parser.add_argument('--stdin-file', type=Path)
    parser.add_argument('--local', type=Path)
    parser.add_argument('--remote')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--stdout-only', action='store_true')
    parser.add_argument('--id')
    parser.add_argument('--timeout', type=int, default=60)
    parser.add_argument('--wait', type=float, default=30)
    args = parser.parse_args()
    if not 0 <= args.wait <= 45:
        parser.error('--wait must be 0-45 seconds')
    active = json.loads((ROOT/'reports/active-ssh-session.json').read_text(encoding='utf-8'))
    folder = Path(active['session_dir']).resolve()
    if folder.parent != (ROOT/'reports/ssh-sessions').resolve():
        raise ValueError('Unexpected session directory')
    if args.action == 'status':
        print((folder/'state.json').read_text(encoding='utf-8'))
        return 0
    if args.action == 'response':
        if not args.id or not re.fullmatch('[0-9]{4}', args.id):
            parser.error('--id must contain four digits')
        identifier = args.id
    else:
        state = json.loads((folder/'state.json').read_text(encoding='utf-8'))
        if state.get('phase') != 'connected':
            raise RuntimeError('SSH session is not connected: '+state.get('phase', 'unknown'))
        existing = [int(p.stem) for p in (folder/'requests').glob('*.json')
                    if re.fullmatch('[0-9]{4}', p.stem)]
        identifier = f'{max(existing, default=0)+1:04d}'
        if len(identifier) != 4:
            raise RuntimeError('Session request limit reached')
        request = dict(type=args.action)
        if args.action == 'exec':
            if not args.command:
                parser.error('--command is required')
            request.update(command=args.command, timeout_seconds=args.timeout)
            if args.stdin_file:
                request['stdin'] = args.stdin_file.read_text(encoding='utf-8-sig')
        elif args.action in ('upload', 'download'):
            if not args.local or not args.remote:
                parser.error('--local and --remote are required')
            request.update(local_path=str(args.local.resolve()), remote_path=args.remote)
            if args.overwrite:
                request['overwrite'] = True
        target = folder/'requests'/f'{identifier}.json'
        temporary = target.with_name('.request-'+uuid.uuid4().hex+'.partial')
        temporary.write_text(json.dumps(request, ensure_ascii=False), encoding='utf-8')
        temporary.replace(target)
    response = folder/'responses'/f'{identifier}.json'
    deadline = time.monotonic()+args.wait
    while not response.exists() and time.monotonic() < deadline:
        time.sleep(.2)
    if response.exists():
        result = json.loads(response.read_text(encoding='utf-8'))
        if args.stdout_only and result.get('ok') and 'stdout' in result:
            print(result['stdout'], end='')
            if result.get('stderr'):
                print(result['stderr'], end='')
        else:
            print(json.dumps(dict(request_id=identifier, **result), ensure_ascii=False, indent=2))
        return 0 if result.get('ok') and result.get('exit_code') in (None, 0) else 1
    print(json.dumps(dict(request_id=identifier, pending=True), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
