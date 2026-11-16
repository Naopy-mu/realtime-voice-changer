"""Download official VST and model for this PC; external assets are never repacked."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tomllib
import urllib.request
import uuid
import zipfile

TERMS_URL = 'https://prj-beatrice.com/2.0.0-rc.0-official-model-1-terms'
HOME_URL = 'https://prj-beatrice.com/'
FILES = {
    'plugin': ('https://storage.prj-beatrice.com/beatrice_2.0.0-rc.3_win.zip',
               'FA5B05196796194155618360079EFF5471CAD5F58FBD108B5A0C6948CA2BF0A1'),
    'model': ('https://storage.prj-beatrice.com/beatrice_2.0.0-rc.0_official_model_1.zip',
              '046273ADF7403143C64FABE1F84645F3A0349FDAF6AAD23055A0DDA23A2EFE8F'),
}
BIN_FILES = ('phone_extractor.bin', 'pitch_estimator.bin', 'waveform_generator.bin',
             'embedding_setter.bin', 'speaker_embeddings.bin')


def resolve_installation(app_dir):
    base = Path(app_dir).resolve()
    path = base/'external/beatrice/installation.json'
    if not path.is_file():
        raise FileNotFoundError('Beatrice未準備です。「日本語モデルを準備」から公式ファイルを取得してください。')
    data = json.loads(path.read_text(encoding='utf-8'))
    return {**data, 'plugin': str((base/data['plugin']).resolve()),
            'model': str((base/data['model']).resolve())}


def validate_files(plugin, model):
    plugin, model = Path(plugin), Path(model)
    if not plugin.is_file():
        raise FileNotFoundError(f'公式VST3ファイルが見つかりません: {plugin}')
    if not model.is_file():
        raise FileNotFoundError(f'モデル設定TOMLが見つかりません: {model}')
    data = tomllib.loads(model.read_text(encoding='utf-8-sig'))
    if data.get('model', {}).get('version') != '2.0.0-rc.0':
        raise ValueError('この試作はBeatrice 2.0.0-rc.0形式のモデルに対応しています。')
    for name in BIN_FILES:
        path = model.parent/name
        if not path.is_file() or path.stat().st_size < 1024:
            raise FileNotFoundError(f'モデルの必要ファイルが見つかりません: {path}')
    return data


def _extract(archive, destination):
    base = destination.resolve()
    with zipfile.ZipFile(archive) as source:
        if sum(i.file_size for i in source.infolist()) > 512*1024*1024:
            raise ValueError('公式パッケージの想定サイズを超えています。')
        for item in source.infolist():
            name = PurePosixPath(item.filename.replace('\\', '/'))
            if name.is_absolute() or '..' in name.parts or any(':' in p for p in name.parts):
                raise ValueError('ZIPに不正なパスが含まれます。')
            if not (base/str(name)).resolve().is_relative_to(base):
                raise ValueError('ZIPの展開先が範囲外です。')
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('ZIPのシンボリックリンクには対応していません。')
        source.extractall(base)


def install(app_dir, progress_callback=None, archives=None, force=False):
    base = Path(app_dir).resolve()
    notify = progress_callback or (lambda text: None)
    try:
        if force:
            raise FileNotFoundError('Reinstall requested')
        existing = resolve_installation(base)
        validate_files(existing['plugin'], existing['model'])
        notify('公式プラグインとモデルは準備済みです。')
        return existing
    except (FileNotFoundError, ValueError, KeyError, OSError):
        pass
    root = base/'external/beatrice'
    downloads = root/'downloads'
    downloads.mkdir(parents=True, exist_ok=True)
    # Inherit the application's directory ACL. tempfile.mkdtemp() deliberately
    # grants only its creator access on Windows, which can hide installed files
    # from the desktop user when a build/diagnostic account prepared them.
    staged = root/('official-'+uuid.uuid4().hex)
    staged.mkdir()
    for kind, (url, expected) in FILES.items():
        target = downloads/Path(url).name
        if archives and archives.get(kind):
            source = Path(archives[kind])
            if hashlib.sha256(source.read_bytes()).hexdigest().upper() != expected:
                raise ValueError(f'{kind}のSHA256が公式検証済みファイルと一致しません。')
            shutil.copy2(source,target)
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest().upper() != expected:
            notify('公式プラグインを取得中…' if kind == 'plugin' else '公式の日本語音声モデルを取得中…')
            request = urllib.request.Request(url, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36',
                'Referer': HOME_URL,
            })
            temporary = target.with_suffix('.download')
            try:
                with urllib.request.urlopen(request,timeout=60) as response, temporary.open('wb') as output:
                    total = 0
                    while block := response.read(1024*1024):
                        total += len(block)
                        if total > 128*1024*1024:
                            raise ValueError('公式配布物の想定サイズを超えました。')
                        output.write(block)
            except Exception as exc:
                raise RuntimeError(f'公式ファイルを取得できません: {exc}\n入手先: {HOME_URL}\nZIPを保存したら「使い方」の手動取得手順を参照してください。') from exc
            if hashlib.sha256(temporary.read_bytes()).hexdigest().upper() != expected:
                raise ValueError('ダウンロードした公式ファイルのSHA256が一致しません。')
            os.replace(temporary,target)
        notify('公式ファイルを展開・検査中…')
        _extract(target, staged/kind)
    plugin = next((p for p in (staged/'plugin').rglob('*.vst3')
                   if p.is_file() and 'x86_64-win' in p.parts), None)
    model = next((staged/'model').rglob('*.toml'),None)
    if plugin is None or model is None:
        raise ValueError('公式ZIP内にWindows VST3またはモデルTOMLが見つかりません。')
    validate_files(plugin,model)
    manifest = dict(schema_version=1, plugin=plugin.relative_to(base).as_posix(),
                    model=model.relative_to(base).as_posix(), plugin_version='2.0.0-rc.3',
                    model_version='2.0.0-rc.0', model_terms=TERMS_URL,
                    sources={k:dict(url=v[0],sha256=v[1]) for k,v in FILES.items()},
                    distribution='External files downloaded for this PC; excluded from release archives')
    path = root/'installation.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temporary,path)
    notify('日本語向けAI変換の準備ができました。')
    return resolve_installation(base)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--app-dir',type=Path,required=True)
    parser.add_argument('--plugin-zip',type=Path)
    parser.add_argument('--model-zip',type=Path)
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    data=install(args.app_dir,print,dict(plugin=args.plugin_zip,model=args.model_zip),force=args.force)
    print(json.dumps(data,ensure_ascii=False,indent=2))
