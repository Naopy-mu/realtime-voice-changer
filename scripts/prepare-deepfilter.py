"""Prepare the licensed, stateful DeepFilterNet3_ll CPU models from originals.

Standalone within the source ZIP; it does not depend on research/ or training.
Build dependencies: numpy==2.2.6, onnx==1.19.1, onnxruntime==1.23.2.
Run: python scripts/prepare-deepfilter.py
Offline archive: python scripts/prepare-deepfilter.py --archive /path/model.tar.gz
All downloaded files use the fixed upstream commit and model SHA256 below.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import urllib.request

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from deepfilter import MODEL_SHA256, SOURCE_ARCHIVE_SHA256, SOURCE_COMMIT

BASE = f"https://raw.githubusercontent.com/Rikorose/DeepFilterNet/{SOURCE_COMMIT}/"
ARCHIVE_URL = BASE+"models/DeepFilterNet3_ll_onnx.tar.gz"
ARCHIVE_FILES = ("enc.onnx", "erb_dec.onnx", "df_dec.onnx", "config.ini")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def download(url, path, maximum):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+".download")
    total = 0
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "KoeSwitch-model-preparation/0.3"})
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            while chunk := response.read(512*1024):
                total += len(chunk)
                if total > maximum:
                    raise RuntimeError(f"Download exceeds expected size: {url}")
                output.write(chunk)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def open_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def transform(path, destination):
    model = onnx.load(path)
    shape_model = onnx.load(path)
    for value in shape_model.graph.input:
        for dimension in value.type.tensor_type.shape.dim:
            if dimension.dim_param == "S":
                dimension.dim_value = 24
    shape_model = onnx.shape_inference.infer_shapes(shape_model, data_prop=True)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in [*shape_model.graph.input, *shape_model.graph.value_info, *shape_model.graph.output]}
    arrays = {x.name: numpy_helper.to_array(x) for x in model.graph.initializer}
    states, nodes = [], []
    for node in model.graph.node:
        if node.op_type == "GRU":
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            if attrs["hidden_size"] != 512:
                raise ValueError("Unexpected GRU dimensions")
            shape = [1, 1, int(attrs["hidden_size"])]
            name = f"stream_gru_{len(states)}"
            while len(node.input) < 6:
                node.input.append("")
            node.input[5] = name
            model.graph.input.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
            model.graph.output.append(helper.make_tensor_value_info(node.output[1], TensorProto.FLOAT, shape))
            states.append(dict(input=name, output=node.output[1], shape=shape, kind="GRU"))
        if node.op_type == "Pad":
            consumers = [n for n in model.graph.node if node.output[0] in n.input]
            if len(consumers) != 1 or consumers[0].op_type != "Conv":
                raise ValueError(f"Unexpected Pad consumer: {node.name}")
            conv = consumers[0]
            attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
            delay = (attrs["kernel_shape"][0]-1)*attrs.get("dilations", [1, 1])[0]
            if delay < 1:
                raise ValueError(f"Unexpected non-temporal Pad: {node.name}")
            dimensions = shapes.get(node.input[0], [])
            width = dimensions[3] if len(dimensions) == 4 else 0
            channels = arrays[conv.input[1]].shape[1]*attrs.get("group", 1)
            if width < 1:
                # Explicit architecture from the fixed model's config and
                # frequency strides; dynamic Pad hides these sizes in ONNX.
                width = {"erb_conv0": 32, "erb_conv1": 32, "erb_conv2": 16,
                         "erb_conv3": 8, "df_conv0": 96, "df_conv1": 96,
                         "convt3": 8, "conv0_out": 32, "df_convp": 96}[node.name.split("/")[1]]
            name = f"stream_conv_{len(states)}"
            output = name+"_out"
            shape = [1, channels, delay, width]
            model.graph.input.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
            model.graph.output.append(helper.make_tensor_value_info(output, TensorProto.FLOAT, shape))
            nodes.append(helper.make_node("Concat", [name, node.input[0]], [node.output[0]],
                                          axis=2, name=name+"_concat"))
            for suffix, values in [("start", [-delay]), ("end", [2**63-1]), ("axis", [2])]:
                model.graph.initializer.append(numpy_helper.from_array(np.array(values, np.int64), name+suffix))
            nodes.append(helper.make_node("Slice", [node.output[0], name+"start", name+"end", name+"axis"],
                                          [output], name=name+"_slice"))
            states.append(dict(input=name, output=output, shape=shape, kind="causal_conv"))
            continue
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    onnx.checker.check_model(model)
    onnx.save(model, destination)
    return states


def check_parity(original_path, prepared_path, states, rng):
    original, prepared = open_session(original_path), open_session(prepared_path)
    inputs = {}
    for item in original.get_inputs():
        shape = [24 if x == "S" else int(x) for x in item.shape]
        inputs[item.name] = rng.normal(0., .2, shape).astype(np.float32)
    expected = dict(zip([o.name for o in original.get_outputs()], original.run(None, inputs)))
    state = {s["input"]: np.zeros(s["shape"], np.float32) for s in states}
    outputs = {name: [] for name in expected}
    for t in range(24):
        one = {name: value[:, t:t+1] if value.ndim == 3 else value[:, :, t:t+1]
               for name, value in inputs.items()}
        result = dict(zip([o.name for o in prepared.get_outputs()], prepared.run(None, dict(one, **state))))
        state = {s["input"]: result[s["output"]] for s in states}
        for name in outputs:
            outputs[name].append(result[name])
    errors = {}
    for name, parts in outputs.items():
        axis = 1 if original_path.name == "df_dec.onnx" or expected[name].ndim == 3 else 2
        actual = np.concatenate(parts, axis=axis)
        error = float(np.max(np.abs(actual-expected[name])))
        if not np.isfinite(actual).all() or error > 2e-5:
            raise RuntimeError(f"Stateful parity failed: {original_path.name} {name}: {error}")
        errors[name] = error
    return errors


def prepare_notices():
    folder = ROOT/"licenses/deepfilter"
    references = {"LICENSE-MIT": "LICENSE-MIT", "LICENSE-APACHE": "LICENSE-APACHE",
                  "README.upstream.md": "README.md", "upstream/libDF-lib.rs": "libDF/src/lib.rs",
                  "upstream/libDF-tract.rs": "libDF/src/tract.rs",
                  "upstream/df-modules.py": "DeepFilterNet/df/modules.py"}
    for target, source in references.items():
        destination = folder/target
        if not destination.is_file():
            download(BASE+source, destination, 1024*1024)
    readme = (folder/"README.upstream.md").read_text(encoding="utf-8")
    if "All code and model weights" not in readme:
        raise RuntimeError("Upstream model-weight license clarification is missing")
    write_json(folder/"UPSTREAM.json", dict(
        repository="https://github.com/Rikorose/DeepFilterNet", commit=SOURCE_COMMIT,
        source_url=f"https://github.com/Rikorose/DeepFilterNet/tree/{SOURCE_COMMIT}",
        model_archive_url=ARCHIVE_URL, model_archive_sha256=SOURCE_ARCHIVE_SHA256,
        license="MIT OR Apache-2.0", files={name: dict(source=BASE+source, sha256=digest(folder/name))
                                            for name, source in references.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Already-downloaded official tar.gz (offline)")
    parser.add_argument("--output", type=Path, default=ROOT/"models/enhancement/DeepFilterNet3_ll")
    args = parser.parse_args()
    if onnx.__version__ != "1.19.1":
        raise RuntimeError("Reproducible preparation requires onnx==1.19.1")
    archive = args.archive or ROOT/".tools/model-cache/DeepFilterNet3_ll_onnx.tar.gz"
    if not archive.is_file():
        if args.archive:
            raise FileNotFoundError(archive)
        print("Downloading the official DeepFilterNet3_ll model...", flush=True)
        download(ARCHIVE_URL, archive, 64*1024*1024)
    if digest(archive) != SOURCE_ARCHIVE_SHA256:
        raise RuntimeError("Official DeepFilterNet3_ll archive SHA256 mismatch")
    args.output.mkdir(parents=True, exist_ok=True)
    states, errors = {}, {}
    rng = np.random.default_rng(23)
    # Never extract archive paths. Read only the four exact expected files.
    with tempfile.TemporaryDirectory(prefix="koeswitch-deepfilter-") as temporary:
        original = Path(temporary)
        with tarfile.open(archive, "r:gz") as data:
            for name in ARCHIVE_FILES:
                member = data.getmember("tmp/export/"+name)
                if not member.isfile() or member.size > 40*1024*1024:
                    raise RuntimeError("Unexpected model archive entry")
                stream = data.extractfile(member)
                if stream is None:
                    raise RuntimeError("Cannot read model archive entry")
                (original/name).write_bytes(stream.read())
        config = (original/"config.ini").read_text(encoding="utf-8")
        import configparser
        settings = configparser.ConfigParser()
        settings.read_string(config)
        for section, key, value in [("df", "sr", 48000), ("df", "fft_size", 960),
                                    ("df", "hop_size", 480), ("df", "nb_erb", 32),
                                    ("df", "nb_df", 96), ("df", "df_lookahead", 0),
                                    ("deepfilternet", "conv_lookahead", 0)]:
            if settings.getint(section, key) != value:
                raise RuntimeError("Unexpected DeepFilterNet3_ll configuration")
        for filename in ARCHIVE_FILES[:3]:
            states[filename] = transform(original/filename, args.output/filename)
            errors[filename] = check_parity(original/filename, args.output/filename, states[filename], rng)
            print(filename, "states", len(states[filename]), "max error", max(errors[filename].values()), flush=True)
    kinds = [s["kind"] for values in states.values() for s in values]
    if kinds.count("GRU") != 6 or kinds.count("causal_conv") != 9:
        raise RuntimeError("Unexpected recurrent/convolution state count")
    write_json(args.output/"state.json", states)
    for filename, expected in MODEL_SHA256.items():
        if digest(args.output/filename) != expected:
            raise RuntimeError(f"Prepared model SHA256 differs from the validated release: {filename}")
    write_json(args.output/"MODEL.json", dict(
        schema_version=1, name="DeepFilterNet3_ll", sample_rate=48000,
        frame_size=480, delay_samples=480, conditioning_gain=4.,
        source_commit=SOURCE_COMMIT, archive_url=ARCHIVE_URL,
        archive_sha256=SOURCE_ARCHIVE_SHA256, files=MODEL_SHA256,
        license="MIT OR Apache-2.0",
        modifications="Expose 6 GRU initial/final states and 9 causal convolution caches; trained weights unchanged; host advances every frame without VAD or local-SNR hard gates.",
        parity=errors))
    prepare_notices()
    print(f"Prepared and verified: {args.output}", flush=True)


if __name__ == "__main__":
    main()
