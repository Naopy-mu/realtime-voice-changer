# SPDX-License-Identifier: GPL-3.0-only
"""Isolated GPL VST3 host: framed stdio only; never opens an audio device.

Protocol: u32 LE payload length; first request JSON configuration. Thereafter
A+float32 audio -> A+float64 plugin-processing milliseconds+float32 audio,
R -> R, Q -> Q then exit. Any exception -> E+UTF-8 JSON and exit with code 1.
All VST calls stay on the helper's main thread, as required by Pedalboard.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import time
import traceback

MAX_FRAME = 1024*1024


def read_exact(stream, count):
    result = bytearray()
    while len(result) < count:
        part = stream.read(count-len(result))
        if not part:
            if not result:
                raise EOFError("host input closed")
            raise ValueError("VSTホストへの通信が途中で切れました。")
        result.extend(part)
    return bytes(result)


def read_frame(stream):
    length = struct.unpack("<I", read_exact(stream, 4))[0]
    if not 0 < length <= MAX_FRAME:
        raise ValueError("VSTホストの通信サイズが不正です。")
    try:
        return read_exact(stream, length)
    except EOFError as error:
        raise ValueError("VSTホストの通信本文が途中で切れました。") from error


def write_frame(stream, payload):
    stream.write(struct.pack("<I", len(payload)) + payload)
    stream.flush()


def serve(input_stream, output_stream):
    import numpy as np
    from beatrice_vst import BeatriceVSTEngine
    engine = None
    try:
        configuration = json.loads(read_frame(input_stream).decode("utf-8"))
        if not isinstance(configuration, dict):
            raise ValueError("VSTホストの設定はJSONオブジェクトで指定してください。")
        engine = BeatriceVSTEngine(**configuration)
        ready = dict(ok=True, sample_rate=engine.sample_rate, chunk_size=engine.chunk_size,
                     engine=engine.engine_name, voice_name=engine.voice_name,
                     reported_latency_samples=engine.reported_latency_samples,
                     algorithmic_latency_base_ms=engine.algorithmic_latency_base_ms,
                     vq_neighbors=getattr(engine,'vq_neighbors',0),
                     tail_protection=getattr(engine,'tail_protection',True),
                     latency_note="37.5 ms + resampler is a source design value; acoustic end-to-end latency is unmeasured")
        write_frame(output_stream, json.dumps(ready, ensure_ascii=False).encode("utf-8"))
        while True:
            request = read_frame(input_stream)
            command, payload = request[:1], request[1:]
            if command == b"A":
                if len(payload) != engine.chunk_size*4:
                    raise ValueError("VSTホストに届いた音声の長さが不正です。")
                audio = np.frombuffer(payload, dtype="<f4").copy()
                begin = time.perf_counter()
                converted = engine.process(audio)
                elapsed_ms = (time.perf_counter()-begin)*1000
                write_frame(output_stream, b"A" + struct.pack("<d", elapsed_ms)
                            + converted.astype("<f4", copy=False).tobytes())
            elif command == b"R" and not payload:
                engine.reset()
                write_frame(output_stream, b"R")
            elif command == b"Q" and not payload:
                engine.close()
                write_frame(output_stream, b"Q")
                return 0
            else:
                raise ValueError("VSTホストのコマンドが不正です。")
    except EOFError:
        return 0
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        message = json.dumps(dict(error=str(error), error_type=type(error).__name__), ensure_ascii=False).encode("utf-8")
        try:
            write_frame(output_stream, b"E" + message)
        except (OSError, ValueError):
            pass
        return 1
    finally:
        if engine is not None:
            engine.close()


def main():
    # Preserve the binary protocol pipe, then redirect regular/native stdout to
    # stderr so third-party plugin diagnostics cannot corrupt a framed reply.
    output_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    if os.name == "nt":
        import msvcrt
        msvcrt.setmode(sys.stdin.fileno(), os.O_BINARY)
        msvcrt.setmode(output_fd, os.O_BINARY)
    with os.fdopen(output_fd, "wb", buffering=0) as output_stream:
        return serve(sys.stdin.buffer, output_stream)


if __name__ == "__main__":
    raise SystemExit(main())
