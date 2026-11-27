"""MIT application-side IPC client for the separate GPL VST host executable."""
from __future__ import annotations
import json
import os
from pathlib import Path
import queue
import struct
import subprocess
import sys
import threading
import time
import numpy as np
from settings import app_dir
from setup_beatrice import resolve_installation, validate_files


class BeatriceEngine:
    sample_rate = 48000
    model_delay_estimate_ms = 37.5  # VST source design value, not an acoustic measurement

    def __init__(self, settings, chunk_factor=1):
        self._closed=False
        self._lock=threading.RLock()
        self._replies=queue.Queue(maxsize=4)
        self.chunk_size=624*int(chunk_factor)
        self.last_inference_ms=0.
        self.last_roundtrip_ms=0.
        self.optimization='official VST3 / CPU / separate process'
        self.engine_name='Beatrice v2（日本語向け）'
        base=app_dir()
        profile_dir=settings.get('beatrice_app_dir')
        runtime_dir=Path(profile_dir).resolve() if profile_dir else base
        plugin=settings.get('beatrice_plugin')
        model=settings.get('beatrice_model')
        if not plugin or not model:
            installed=resolve_installation(runtime_dir)
            plugin=plugin or installed['plugin']
            model=model or installed['model']
        plugin=(runtime_dir/Path(plugin)).resolve()
        model=(runtime_dir/Path(model)).resolve()
        validate_files(plugin,model)
        executable=runtime_dir/'engines/KoeSwitch-VSTHost/KoeSwitch-VSTHost.exe'
        if (profile_dir or getattr(sys,'frozen',False)) and executable.is_file():
            command=[str(executable)]
        elif getattr(sys,'frozen',False):
            raise FileNotFoundError('VSTホストが見つかりません。こえスイッチの配布フォルダー全体を展開してください。')
        else:
            command=[sys.executable,'-u',str(Path(__file__).with_name('vst_host.py'))]
        logs=base/'logs'
        logs.mkdir(exist_ok=True)
        self._log=(logs/'vst-host.log').open('ab',buffering=0)
        environment=dict(os.environ,PYTHONUTF8='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        self._process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                       stderr=self._log,bufsize=0,env=environment,
                                       creationflags=0x08000000 if os.name=='nt' else 0)
        self._reader=threading.Thread(target=self._read_loop,daemon=True,name='VST-host-replies')
        self._reader.start()
        try:
            config=dict(plugin_path=str(plugin),model_toml=str(model),
                        voice_id=int(settings.get('beatrice_voice',1)),
                        pitch_shift=float(settings.get('pitch_shift',7.0)),
                        formant_shift=float(settings.get('formant_shift',0.0)),
                        vq_neighbors=int(settings.get('vq_neighbors',0)),
                        tail_protection=bool(settings.get('tail_protection',True)),
                        chunk_size=self.chunk_size)
            intonation = settings.get('intonation_intensity', 1.0)
            if intonation != 1.0 or isinstance(intonation, bool):
                config['intonation_intensity'] = intonation
            reply=self._request(json.dumps(config).encode('utf-8'),timeout=45)
            ready=json.loads(reply)
            if not ready.get('ok'):
                raise RuntimeError(ready.get('error','VSTホストの準備に失敗しました。'))
            if ready.get('sample_rate')!=self.sample_rate or ready.get('chunk_size')!=self.chunk_size:
                raise RuntimeError('VSTホストの音声形式が一致しません。')
            self.host_info=ready
        except BaseException:
            self._terminate()
            raise

    def _read_exact(self,n):
        blocks=[]
        remaining=n
        while remaining:
            data=self._process.stdout.read(remaining)
            if not data:
                raise EOFError('VSTホストが停止しました。logs/vst-host.log を確認してください。')
            blocks.append(data)
            remaining-=len(data)
        return b''.join(blocks)

    def _read_loop(self):
        try:
            while True:
                size=struct.unpack('<I',self._read_exact(4))[0]
                if size>8*1024*1024:
                    raise RuntimeError('VSTホストから不正な応答サイズを受信しました。')
                self._replies.put(self._read_exact(size))
        except Exception as exc:
            try:
                self._replies.put_nowait(exc)
            except queue.Full:
                pass

    def _request(self,payload,timeout=3):
        with self._lock:
            if self._closed:
                raise RuntimeError('VSTホストは終了しています。')
            try:
                self._process.stdin.write(struct.pack('<I',len(payload))+payload)
                self._process.stdin.flush()
                result=self._replies.get(timeout=timeout)
            except queue.Empty as exc:
                self._terminate()
                raise RuntimeError('VSTホストが応答しないため変換を停止しました。') from exc
            except (OSError,BrokenPipeError) as exc:
                raise RuntimeError('VSTホストとの接続が切れました。') from exc
            if isinstance(result,Exception):
                raise RuntimeError(str(result)) from result
            if result.startswith(b'E'):
                try:
                    message=json.loads(result[1:]).get('error','VST変換に失敗しました。')
                except ValueError:
                    message=result[1:].decode('utf-8','replace')
                raise RuntimeError(message)
            return result

    def process(self,audio):
        if audio.dtype!=np.float32 or audio.shape!=(self.chunk_size,) or not np.isfinite(audio).all():
            raise ValueError('Beatriceの入力音声形式が不正です。')
        begin=time.perf_counter()
        reply=self._request(b'A'+audio.astype('<f4',copy=False).tobytes())
        self.last_roundtrip_ms=(time.perf_counter()-begin)*1000
        if len(reply)!=9+self.chunk_size*4 or reply[:1]!=b'A':
            raise RuntimeError('VSTホストが不正な音声応答を返しました。')
        self.last_inference_ms=struct.unpack('<d',reply[1:9])[0]
        result=np.frombuffer(reply[9:],dtype='<f4').copy()
        if not np.isfinite(result).all() or not np.isfinite(self.last_inference_ms):
            raise RuntimeError('VSTホストが無効な音声を返しました。')
        return result

    def reset(self):
        if self._request(b'R')!=b'R':
            raise RuntimeError('VSTホストの履歴をリセットできませんでした。')

    def _terminate(self):
        self._closed=True
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=2)
        if self._reader is not threading.current_thread():
            self._reader.join(timeout=1)
        for stream in (self._process.stdin,self._process.stdout):
            try:
                stream.close()
            except OSError:
                pass
        self._log.close()

    def close(self):
        with self._lock:
            if self._closed:
                return
            try:
                self._request(b'Q',timeout=2)
                self._process.wait(timeout=2)
            except Exception:
                pass
            finally:
                self._terminate()
