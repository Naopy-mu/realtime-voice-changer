"""Test only HyperX stream callbacks; no waveform/file recording or playback."""
import json
from pathlib import Path
import time
import sounddevice as sd

hosts = sd.query_hostapis()
choices = [(i, device) for i, device in enumerate(sd.query_devices())
           if 'hyperx quadcast 2' in device['name'].lower()
           and 'WASAPI' in hosts[device['hostapi']]['name']
           and device['max_input_channels'] >= 1]
if len(choices) != 1:
    raise RuntimeError('Expected one HyperX WASAPI input; no default mic fallback')
index, device = choices[0]
results = []
for name, options in (
    ('original_recorder', dict(blocksize=1024, latency='low')),
    ('working_main_app_settings', dict(blocksize=0, latency=.04,
                                     extra_settings=sd.WasapiSettings(auto_convert=True))),
):
    counters = dict(callbacks=0, frames=0, status_callbacks=0)
    def callback(indata, frames, timing, status):
        counters['callbacks'] += 1
        counters['frames'] += frames
        counters['status_callbacks'] += bool(status)
    row = dict(mode=name, device_index=index, device_name=device['name'],
               hostapi=hosts[device['hostapi']]['name'], audio_saved=False)
    try:
        with sd.InputStream(device=index, samplerate=48000, channels=1,
                            dtype='float32', callback=callback, **options) as stream:
            row['device_latency_seconds'] = stream.latency
            time.sleep(.5)
        row.update(ok=counters['frames'] > 0, **counters)
    except Exception as exc:
        row.update(ok=False, error=str(exc), **counters)
    results.append(row)
report = dict(results=results, waveform_saved=False, output_stream_opened=False)
path = Path(__file__).resolve().parents[1] / 'reports/recorder-real-stream-probe.json'
path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(report, ensure_ascii=False, indent=2))
