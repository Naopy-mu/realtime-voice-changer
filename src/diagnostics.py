"""Opt-in local diagnostics. Results explicitly separate timing scopes."""
from __future__ import annotations
import json
from pathlib import Path
import time
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def benchmark(model_dir, factors=(1, 2, 4), blocks=120):
    from engine import LLVCEngine
    report = {'scope': 'AI inference only; no microphone, device or output buffering',
              'acoustic_end_to_end_ms': None, 'results': []}
    for factor in factors:
        engine = LLVCEngine(model_dir, chunk_factor=factor)
        x = np.random.default_rng(19).normal(0, .03, engine.chunk_size).astype(np.float32)
        times = []
        for _ in range(blocks):
            before = time.perf_counter()
            y = engine.process(x)
            times.append((time.perf_counter()-before)*1000)
        report['results'].append({'factor': factor, 'audio_block_ms': 13*factor,
                                  'optimization': getattr(engine, 'optimization', 'eager'),
                                  'blocks': blocks, 'mean_ms': float(np.mean(times)),
                                  'p50_ms': float(np.percentile(times, 50)),
                                  'p95_ms': float(np.percentile(times, 95)),
                                  'max_ms': float(max(times)),
                                  'real_time_factor': float(np.mean(times)/(13*factor)),
                                  'finite_output': bool(np.isfinite(y).all())})
        engine.close()
    return report


def convert_file(model_dir, source, destination, factor=2):
    from engine import LLVCEngine
    sr, audio = wavfile.read(source)
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32)/max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
    else:
        audio = audio.astype(np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    import math
    divisor = math.gcd(sr, 16000)
    if sr != 16000:
        audio = resample_poly(audio, 16000//divisor, sr//divisor).astype(np.float32)
    engine = LLVCEngine(model_dir, chunk_factor=factor)
    outputs = []
    timings = []
    # Flush the 32-sample rolling context and FIR-free model stream at EOF.
    padded = np.pad(audio, (0, (-len(audio)) % engine.chunk_size + engine.chunk_size))
    for pos in range(0, len(padded), engine.chunk_size):
        start = time.perf_counter()
        outputs.append(engine.process(padded[pos:pos+engine.chunk_size]))
        timings.append((time.perf_counter()-start)*1000)
    result = np.concatenate(outputs)
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(destination, 16000, (np.clip(result, -1, 1)*32767).astype(np.int16))
    engine.close()
    return {'source': str(source), 'output': str(destination), 'input_seconds': len(audio)/16000,
            'model_output_rms': float(np.sqrt(np.mean(result**2))),
            'input_rms': float(np.sqrt(np.mean(audio**2))),
            'mean_inference_ms': float(np.mean(timings)), 'subjective_quality_verified': False}


def capture_convert(model_dir, device, destination, seconds=8):
    """Capture only on explicit CLI invocation, never send source audio to an output."""
    import sounddevice as sd
    from audio import RATE, RateConverter
    from engine import LLVCEngine
    engine = LLVCEngine(model_dir)
    converter = RateConverter()
    frames = engine.chunk_size*3
    inputs, outputs, timings = [], [], []
    info = sd.query_devices(device)
    extra = sd.WasapiSettings(auto_convert=True) if 'WASAPI' in sd.query_hostapis(info['hostapi'])['name'] else None
    overflow_count = 0
    with sd.InputStream(device=device, samplerate=RATE, channels=1, dtype='float32',
                        blocksize=frames, latency=.01, extra_settings=extra) as stream:
        reported_ms = stream.latency*1000
        for _ in range(int(seconds/(frames/RATE))):
            data, overflow = stream.read(frames)
            overflow_count += bool(overflow)
            x = converter.down(data[:, 0])
            inputs.append(x)
            begin = time.perf_counter()
            outputs.append(engine.process(x))
            timings.append((time.perf_counter()-begin)*1000)
    x, y = np.concatenate(inputs), np.concatenate(outputs)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    wavfile.write(destination/'microphone-input.wav', 16000, (np.clip(x,-1,1)*32767).astype(np.int16))
    wavfile.write(destination/'microphone-converted.wav', 16000, (np.clip(y,-1,1)*32767).astype(np.int16))
    engine.close()
    return {'device': dict(info), 'seconds': len(x)/16000, 'input_peak': float(np.max(np.abs(x))),
            'input_rms': float(np.sqrt(np.mean(x*x))), 'converted_rms': float(np.sqrt(np.mean(y*y))),
            'capture_overflows': overflow_count, 'mean_inference_ms': float(np.mean(timings)),
            'p95_inference_ms': float(np.percentile(timings,95)), 'device_reported_input_ms': reported_ms,
            'acoustic_end_to_end_ms': None, 'spoken_content_verified': False,
            'subjective_female_naturalness_verified': False}


def live_test(model_dir, input_device, output_device, monitor_device, factor=2):
    from audio import AudioController
    controller = AudioController()
    settings = dict(model_dir=str(model_dir), input_device=input_device, output_device=output_device,
                    monitor_device=monitor_device, block_factor=factor, device_latency_ms=10,
                    monitor_enabled=True, call_gain=0.0, monitor_gain=0.0)
    # Muted at the final gains. This tests the actual hardware streams and queues
    # without playing unpredictable captured audio into a headset or a call.
    controller.start(settings)
    report = {'final_gains': 0.0, 'acoustic_end_to_end_ms': None, 'phases': []}
    try:
        for enabled in (True, False, True, False):
            controller.set_monitor(enabled)
            time.sleep(1.5)
            stats = controller.snapshot()
            report['phases'].append(dict(monitor_on=enabled, **stats))
            if stats['error']:
                raise RuntimeError(stats['error'])
        assert report['phases'][-1]['processed_blocks'] > 100, 'too few converted blocks'
        for first, second in zip(report['phases'], report['phases'][1:]):
            assert second['processed_blocks'] > first['processed_blocks'], 'conversion stopped'
        assert all(p['monitor_queue_ms'] == 0 for p in report['phases'] if not p['monitor_on'])
        assert all(p['call_queue_ms'] <= 26*factor+1 for p in report['phases'])
    finally:
        controller.stop()
        report['after_stop'] = controller.snapshot()
    return report


def enhancement_check():
    """Check the actual bundled neural filter independently of audio devices."""
    from noise_suppression import StreamingNoiseSuppressor
    suppressor = StreamingNoiseSuppressor('balanced')
    block = 624
    zeros = np.zeros(block, np.float32)
    result = dict(source='generated harmonics; no microphone or audio devices',
                  mode='balanced', algorithmic_delay_design_ms=suppressor.delay_ms,
                  acoustic_end_to_end_ms=None, subjective_quality_verified=False)
    timings, converted = [], []
    try:
        startup = [suppressor.process(zeros) for _ in range(5)]
        result['startup_peak'] = float(np.max(np.abs(np.concatenate(startup))))
        assert result['startup_peak'] == 0., 'unexpected audio during initial silence'
        t = np.arange(block*80, dtype=np.float32)/48000.
        source = (.08*np.sin(2*np.pi*180*t)+.035*np.sin(2*np.pi*360*t)
                  +.01*np.sin(2*np.pi*540*t)).astype(np.float32)
        for start in range(0, len(source), block):
            begin = time.perf_counter()
            output = suppressor.process(source[start:start+block])
            timings.append((time.perf_counter()-begin)*1000)
            assert output.shape == (block,) and np.isfinite(output).all()
            converted.append(output)
        audio = np.concatenate(converted)
        result['output_samples'] = len(audio)
        result['input_samples'] = len(source)
        result['output_peak'] = float(np.max(np.abs(audio)))
        assert result['output_peak'] > 1e-6, 'no neural-filter output'
        result['mean_processing_ms'] = float(np.mean(timings))
        result['p95_processing_ms'] = float(np.percentile(timings, 95))
        suppressor.reset()
        result['reset_silence_peak'] = float(np.max(np.abs(suppressor.process(zeros))))
        assert result['reset_silence_peak'] == 0., 'old audio survived reset'
    finally:
        suppressor.close()
    result['ok'] = True
    return result


def gui_live_test(with_voice_diagnostic=False):
    """Exercise the GUI's real background start/stop path with final gains zero.

    Uses saved device selections, but never saves the diagnostic volume changes.
    No audio samples are recorded. Tk stays hidden throughout the test.
    """
    import tkinter as tk
    from gui import VoiceChangerWindow
    root = tk.Tk()
    root.withdraw()
    window = VoiceChangerWindow(root)
    if window.save_job:
        root.after_cancel(window.save_job)
        window.save_job = None
    window._persist = lambda: None
    window.call_gain.set(0.)
    window.monitor_gain.set(0.)
    window.monitor_enabled.set(True)
    window._update_monitor_button()
    result = dict(scope='Real GUI background start/stop; three hardware streams; final output gains zero',
                  phases=[], cycles_completed=0, acoustic_end_to_end_ms=None)
    deadline = time.monotonic()+60
    state = 'starting'
    marker = 0
    failed = ''
    voice_diagnostic_done = False
    window.toggle_start()

    def advance():
        nonlocal state, marker, failed, voice_diagnostic_done
        stats = window.controller.snapshot()
        error = str(stats.get('error') or window.error.get() or '')
        if time.monotonic() > deadline:
            error = error or 'GUI audio test timed out'
        if error:
            failed = error
            result['error'] = error
            result['last_state'] = stats
            window.close()
            return
        blocks = stats.get('processed_blocks',0)
        if state == 'starting' and window.running and blocks >= 30:
            if with_voice_diagnostic and not voice_diagnostic_done:
                window.start_voice_diagnostic()
                state = 'voice_diagnostic'
                root.after(100, advance)
                return
            result['phases'].append(dict(phase='monitor_on', **stats))
            window.toggle_monitor()
            marker = blocks
            state = 'off'
        elif state == 'voice_diagnostic':
            diagnostic = window.controller.voice_diagnostic_snapshot()
            if diagnostic and diagnostic['phase'] == 'done':
                value = diagnostic['result']
                if value['audio_file_saved'] or value['secondary_microphone_opened']:
                    failed = 'Diagnostic unexpectedly opened or saved secondary audio'
                    window.close()
                    return
                if value['quiet']['seconds'] != 2. or value['speech']['seconds'] != 12.:
                    failed = 'Diagnostic phases did not collect their complete input'
                    window.close()
                    return
                result['voice_diagnostic'] = value
                result['voice_diagnostic_scope'] = 'Automated GUI path; no spoken reading requested; not a naturalness test'
                voice_diagnostic_done = True
                state = 'starting'
            elif diagnostic and diagnostic['phase'] in ('error', 'cancelled'):
                failed = diagnostic['error'] or 'Voice diagnostic was cancelled'
                window.close()
                return
        elif state == 'off' and blocks-marker >= 20:
            if stats['monitor_queue_ms'] != 0:
                failed = 'Monitor queue did not clear'
                window.close()
                return
            result['phases'].append(dict(phase='monitor_off', **stats))
            window.toggle_monitor()
            marker = blocks
            state = 'on_again'
        elif state == 'on_again' and blocks-marker >= 20:
            result['phases'].append(dict(phase='monitor_on_again', **stats))
            window.toggle_start()
            state = 'stopping'
        elif state == 'stopping' and not window.running and not window.busy:
            result['phases'].append(dict(phase='stopped', **stats))
            result['cycles_completed'] += 1
            if result['cycles_completed'] == 2:
                window.close()
                return
            state = 'starting'
            window.toggle_start()
        root.after(100,advance)

    root.after(100,advance)
    root.mainloop()
    if failed:
        raise RuntimeError(failed)
    return result
