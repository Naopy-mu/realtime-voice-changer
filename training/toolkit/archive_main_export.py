"""Archive a completed main run's inference files for private Windows use."""
import hashlib
import json
from pathlib import Path
import zipfile


WORK = Path.home() / 'notebook/koeswitch-kokage-20261118'
RUN = WORK / 'KokageMonoTraining/output/main-01'
NAME = 'paraphernalia_train_00010000'
BINS = {'phone_extractor.bin', 'pitch_estimator.bin', 'waveform_generator.bin',
        'embedding_setter.bin', 'speaker_embeddings.bin'}
CREDIT = '学習元音声：きみのともだち（ITAコーパスを読み上げたもの）'


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    state = json.loads((WORK / 'jobs/main-01.json').read_text())
    metadata = json.loads((RUN / 'runner_metadata.json').read_text())
    if (state['exit_code'] != 0 or metadata['status'] != 'completed_training'
            or metadata['saved_steps_after'] != 10000):
        raise RuntimeError('Main training has not completed 10,000 steps successfully')

    source = RUN / NAME
    files = sorted(source.iterdir())
    if {p.name for p in files if p.suffix == '.bin'} != BINS:
        raise ValueError('Missing or unexpected inference binaries')
    if sum(p.suffix == '.toml' for p in files) != 1:
        raise ValueError('Expected a single model TOML')
    for path in files:
        if (path.is_symlink() or not path.is_file() or path.suffix not in ('.bin', '.toml', '.png')
                or not 0 < path.stat().st_size < 128 * 1024 * 1024):
            raise ValueError('Unexpected inference export file: ' + path.name)

    payloads = {p.name: p.read_bytes() for p in files}
    credit = CREDIT + '\n\n公式配布 https://booth.pm/ja/items/7273556\n'
    payloads['CREDIT.txt'] = credit.encode('utf-8')
    manifest = {name: dict(bytes=len(data), sha256=sha256(data))
                for name, data in payloads.items()}
    archive = WORK / 'main-01-export.zip'
    temporary = archive.with_suffix('.zip.partial')
    if archive.exists():
        with zipfile.ZipFile(archive) as package:
            expected_names = {f'{NAME}/{name}' for name in payloads}
            if set(package.namelist()) != expected_names:
                raise ValueError('Existing archive has unexpected members')
            if any(package.read(f'{NAME}/{name}') != data for name, data in payloads.items()):
                raise ValueError('Existing archive differs from completed model')
    else:
        with zipfile.ZipFile(temporary, 'x', zipfile.ZIP_DEFLATED) as package:
            for name, data in payloads.items():
                package.writestr(f'{NAME}/{name}', data)
        temporary.rename(archive)

    print(json.dumps(dict(path=str(archive), bytes=archive.stat().st_size,
                          sha256=sha256(archive.read_bytes()), files=manifest,
                          completed_steps=metadata['saved_steps_after'],
                          wall_seconds=metadata['wall_seconds'],
                          started_at_utc=metadata['started_at_utc'],
                          finished_at_utc=metadata['finished_at_utc'],
                          speaker_id=0, user_voice_used=False), indent=2))


if __name__ == '__main__':
    main()
