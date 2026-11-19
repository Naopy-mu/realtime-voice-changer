"""Compare HyperX WASAPI start on fresh workers with and without COM.

The callback only counts frames. This probe never retains microphone samples.
"""
import ctypes
import json
from pathlib import Path
import threading
import time

import sounddevice as sd


def main():
    hosts = sd.query_hostapis()
    endpoints = [index for index, device in enumerate(sd.query_devices())
                 if 'hyperx quadcast 2' in device['name'].lower()
                 and hosts[device['hostapi']]['name'] == 'Windows WASAPI'
                 and device['max_input_channels'] >= 1]
    if len(endpoints) != 1:
        raise RuntimeError('Expected one HyperX QuadCast 2 WASAPI input')
    microphone = endpoints[0]
    ole32 = ctypes.WinDLL('ole32')
    ole32.CoInitializeEx.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    ole32.CoInitializeEx.restype = ctypes.c_int32
    ole32.CoUninitialize.restype = None
    trials = []

    def trial(initialize):
        result = dict(initialize_com=initialize, callbacks=0, frames=0, status_callbacks=0)
        initialized = False

        def callback(indata, frames, time_info, status):
            result['callbacks'] += 1
            result['frames'] += frames
            result['status_callbacks'] += bool(status)

        try:
            if initialize:
                code = ole32.CoInitializeEx(None, 0)
                result['com_hresult'] = f'0x{code & 0xffffffff:08X}'
                initialized = code in (0, 1)
                if not initialized:
                    raise RuntimeError('COM initialization failed')
            with sd.InputStream(device=microphone, channels=1, samplerate=48000,
                                blocksize=0, dtype='float32', latency=.04,
                                extra_settings=sd.WasapiSettings(auto_convert=True), callback=callback):
                time.sleep(.5)
            result['ok'] = result['frames'] > 0 and result['status_callbacks'] == 0
        except Exception as exc:
            result.update(ok=False, error=str(exc))
        finally:
            if initialized:
                ole32.CoUninitialize()
            trials.append(result)

    for initialize in (False, True, False, True):
        worker = threading.Thread(target=trial, args=(initialize,), daemon=True)
        worker.start()
        worker.join(timeout=6)
        if worker.is_alive():
            raise RuntimeError('Capture worker did not finish')
    report = dict(device='HyperX QuadCast 2', hostapi='Windows WASAPI', device_index=microphone,
                  sample_rate=48000, channels=1, waveform_saved=False, trials=trials)
    report_path = Path(__file__).resolve().parents[1] / 'reports/recorder-worker-com-probe.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
