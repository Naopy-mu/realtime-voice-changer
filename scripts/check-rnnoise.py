"""Exercise the bundled C ABI with generated signals; never opens audio devices."""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time


def check(library: Path) -> dict:
    library = library.resolve(strict=True)
    previous_path = os.environ.get('PATH', '')
    windows = Path(os.environ.get('SystemRoot', r'C:\Windows'))
    os.environ['PATH'] = str(windows / 'System32') + ';' + str(windows)
    try:
        # Loading in this stdlib-only process, with MSYS2 absent from PATH,
        # avoids accidentally satisfying missing imports with compiler DLLs.
        lib = ctypes.CDLL(str(library))
        pointer = ctypes.POINTER(ctypes.c_float)
        lib.rnnoise_get_frame_size.argtypes = []
        lib.rnnoise_get_frame_size.restype = ctypes.c_int
        lib.rnnoise_get_size.argtypes = []
        lib.rnnoise_get_size.restype = ctypes.c_int
        lib.rnnoise_create.argtypes = [ctypes.c_void_p]
        lib.rnnoise_create.restype = ctypes.c_void_p
        lib.rnnoise_process_frame.argtypes = [ctypes.c_void_p, pointer, pointer]
        lib.rnnoise_process_frame.restype = ctypes.c_float
        lib.rnnoise_destroy.argtypes = [ctypes.c_void_p]
        lib.rnnoise_destroy.restype = None
        size = lib.rnnoise_get_frame_size()
        assert size == 480, f'Unexpected RNNoise frame length: {size}'
        state_bytes = lib.rnnoise_get_size()
        assert state_bytes > 0
        state = lib.rnnoise_create(None)
        assert state, 'Default-model state allocation failed'
        try:
            values = ctypes.c_float * size
            output = values()
            zero_peak = 0.
            for _ in range(8):
                probability = float(lib.rnnoise_process_frame(state, output, values()))
                assert math.isfinite(probability) and 0 <= probability <= 1
                zero_peak = max(zero_peak, max(abs(v) for v in output))
            random_source = random.Random(0)
            probabilities, timings = [], []
            input_peak, output_peak = 0., 0.
            for frame in range(80):
                # RNNoise's float ABI represents PCM16-scale samples.
                samples = [3000*math.sin(2*math.pi*150*(frame*size+i)/48000.)
                           + 1000*math.sin(2*math.pi*300*(frame*size+i)/48000.)
                           + random_source.gauss(0, 300) for i in range(size)]
                data = values(*samples)
                begin = time.perf_counter()
                probability = float(lib.rnnoise_process_frame(state, output, data))
                timings.append((time.perf_counter()-begin)*1000)
                probabilities.append(probability)
                assert all(math.isfinite(v) for v in output)
                assert math.isfinite(probability) and 0 <= probability <= 1
                input_peak = max(input_peak, max(abs(v) for v in data))
                output_peak = max(output_peak, max(abs(v) for v in output))
            assert output_peak > 0, 'Generated voiced signal produced only zero output'
        finally:
            lib.rnnoise_destroy(state)
        return dict(ok=True, library=str(library),
                    sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                    frame_size=size, sample_rate=48000, frame_ms=size/48,
                    state_size_bytes=state_bytes, abi='C cdecl, float PCM16 scale',
                    load_with_only_windows_system_path=True,
                    silence_frames=8, initial_silence_peak=zero_peak,
                    generated_frames=80, all_output_finite=True,
                    generated_input_peak=input_peak, generated_output_peak=output_peak,
                    vad_probability_min=min(probabilities),
                    vad_probability_max=max(probabilities),
                    processing_mean_ms=statistics.mean(timings[10:]),
                    processing_max_ms=max(timings[10:]),
                    state_create_process_destroy_completed=True,
                    audio_source='Generated harmonic signal plus seeded noise; no microphone',
                    subjective_quality='not evaluated', acoustic_end_to_end_ms=None,
                    audio_files_written=False)
    finally:
        os.environ['PATH'] = previous_path


if __name__ == '__main__':
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--library', type=Path, default=root / 'native/rnnoise.dll')
    parser.add_argument('--report', type=Path, default=root / 'artifacts/rnnoise-native-smoke.json')
    args = parser.parse_args()
    result = check(args.library)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
