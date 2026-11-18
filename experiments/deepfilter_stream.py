"""Research prototype: official DeepFilterNet3_ll with explicit ONNX state.

All GRU hidden values and causal convolution caches are retained across calls.
The generated models are checked against original whole-sequence inference.
Feature/STFT processing follows upstream libDF/src/lib.rs, MIT/Apache-2.0.
This file never opens audio devices or edits app settings.
"""
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "research/dfn3-ll/tmp/export"
STATEFUL = ROOT / "research/dfn3-ll/stateful"


def options():
    result = ort.SessionOptions()
    result.intra_op_num_threads = 1
    result.inter_op_num_threads = 1
    result.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    result.log_severity_level = 3
    return result


def session(path):
    return ort.InferenceSession(str(path), sess_options=options(), providers=["CPUExecutionProvider"])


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
    states = []
    new_nodes = []
    for node in model.graph.node:
        if node.op_type == "GRU":
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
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
                raise ValueError(f"Unexpected Pad: {node.name}")
            conv = consumers[0]
            attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
            delay = (attrs["kernel_shape"][0]-1)*attrs.get("dilations", [1, 1])[0]
            if delay < 1:
                raise ValueError(f"Unexpected non-temporal Pad: {node.name}")
            dimensions = shapes.get(node.input[0], [])
            width = dimensions[3] if len(dimensions) == 4 else 0
            channels = arrays[conv.input[1]].shape[1]*attrs.get("group", 1)
            if width < 1:
                # The official export's dynamic Pad shape hides spatial sizes
                # from ONNX shape inference. These are the config's 32 ERB /
                # 96 DF bins and the encoder's frequency stride-two stages.
                known_widths = {"erb_conv0": 32, "erb_conv1": 32,
                                "erb_conv2": 16, "erb_conv3": 8,
                                "df_conv0": 96, "df_conv1": 96,
                                "convt3": 8, "conv0_out": 32, "df_convp": 96}
                width = known_widths[node.name.split("/")[1]]
            name = f"stream_conv_{len(states)}"
            output = name + "_out"
            shape = [1, channels, delay, width]
            model.graph.input.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
            model.graph.output.append(helper.make_tensor_value_info(output, TensorProto.FLOAT, shape))
            new_nodes.append(helper.make_node("Concat", [name, node.input[0]], [node.output[0]],
                                              axis=2, name=name+"_concat"))
            for suffix, values in [("start", [-delay]), ("end", [2**63-1]), ("axis", [2])]:
                model.graph.initializer.append(numpy_helper.from_array(np.array(values, np.int64), name+suffix))
            new_nodes.append(helper.make_node("Slice", [node.output[0], name+"start", name+"end", name+"axis"],
                                              [output], name=name+"_slice"))
            states.append(dict(input=name, output=output, shape=shape, kind="causal_conv"))
            continue
        new_nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    # Remove stale inferred annotations for temporal Pad outputs (old S+N).
    del model.graph.value_info[:]
    onnx.checker.check_model(model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, destination)
    return states


class StatefulSession:
    def __init__(self, path, states):
        self.session = session(path)
        self.states = states
        self.original_outputs = [x.name for x in self.session.get_outputs()
                                 if x.name not in {s["output"] for s in states}]
        self.reset()

    def reset(self):
        self.state = {s["input"]: np.zeros(s["shape"], np.float32) for s in self.states}

    def process(self, inputs):
        inputs = dict(inputs, **self.state)
        result = dict(zip([x.name for x in self.session.get_outputs()], self.session.run(None, inputs)))
        self.state = {s["input"]: result[s["output"]] for s in self.states}
        return {name: result[name] for name in self.original_outputs}


def build_and_check():
    metadata, errors = {}, {}
    rng = np.random.default_rng(23)
    for filename in ("enc.onnx", "erb_dec.onnx", "df_dec.onnx"):
        original = session(ORIGINAL/filename)
        states = transform(ORIGINAL/filename, STATEFUL/filename)
        sequential = StatefulSession(STATEFUL/filename, states)
        inputs = {}
        for item in original.get_inputs():
            shape = [24 if x == "S" else int(x) for x in item.shape]
            inputs[item.name] = rng.normal(0., .2, shape).astype(np.float32)
        reference = dict(zip([o.name for o in original.get_outputs()], original.run(None, inputs)))
        outputs = {name: [] for name in reference}
        for t in range(24):
            one = {name: value[:, t:t+1] if value.ndim == 3 else value[:, :, t:t+1]
                   for name, value in inputs.items()}
            out = sequential.process(one)
            for name, value in out.items():
                outputs[name].append(value)
        model_errors = {}
        for name, parts in outputs.items():
            axis = 1 if filename == "df_dec.onnx" or reference[name].ndim == 3 else 2
            whole = np.concatenate(parts, axis=axis)
            error = float(np.max(np.abs(whole-reference[name])))
            if error > 2e-5:
                raise AssertionError(f"Streaming mismatch {filename} {name}: {error}")
            model_errors[name] = error
        metadata[filename] = states
        errors[filename] = model_errors
        print(filename, "state_count", len(states), "max_abs_error", max(model_errors.values()))
    (STATEFUL/"state.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    report = dict(original_archive_sha256=hashlib.sha256((ROOT/"research/DeepFilterNet3_ll_onnx.tar.gz").read_bytes()).hexdigest(),
                  test="24 seeded random sequential frames vs original whole-sequence ONNX",
                  absolute_errors=errors, states=metadata)
    (ROOT/"artifacts/dfn-stream-parity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return metadata


def erb_widths():
    erb_high = np.float32(9.265)*np.log1p(np.float32(24000)/(np.float32(24.7)*np.float32(9.265)))
    step = erb_high/np.float32(32)
    previous, over, widths = 0, 0, []
    for i in range(1, 33):
        f = np.float32(24.7)*np.float32(9.265)*(np.exp(np.float32(i)*step/np.float32(9.265))-np.float32(1))
        index = int(np.floor(float(f/np.float32(50))+.5))
        count = index-previous-over
        if count < 2:
            over, count = 2-count, 2
        else:
            over = 0
        widths.append(count)
        previous = index
    widths[-1] += 1
    widths[-1] -= sum(widths)-481
    assert sum(widths) == 481 and min(widths) >= 2
    return np.array(widths)


class DeepFilter:
    """Exact-480-sample research adapter, no LSNR/VAD gating."""
    def __init__(self, gain=1., attenuation_limit_db=100.):
        metadata = json.loads((STATEFUL/"state.json").read_text())
        self.encoder = StatefulSession(STATEFUL/"enc.onnx", metadata["enc.onnx"])
        self.erb_decoder = StatefulSession(STATEFUL/"erb_dec.onnx", metadata["erb_dec.onnx"])
        self.df_decoder = StatefulSession(STATEFUL/"df_dec.onnx", metadata["df_dec.onnx"])
        self.gain = float(gain)
        self.limit = 10**(-attenuation_limit_db/20.) if attenuation_limit_db < 100. else 0.
        self.widths = erb_widths()
        self.borders = np.r_[0, np.cumsum(self.widths)]
        self.window = np.sin(.5*np.pi*np.sin(np.pi*(np.arange(960)+.5)/960.)**2).astype(np.float32)
        self.reset()

    def reset(self):
        for session_ in (self.encoder, self.erb_decoder, self.df_decoder):
            session_.reset()
        self.analysis = np.zeros(480, np.float32)
        self.synthesis = np.zeros(480, np.float32)
        self.mean = np.linspace(-60., -90., 32, dtype=np.float32)
        self.unit = np.linspace(.001, .0001, 96, dtype=np.float32)
        self.spectra = np.zeros((5, 481), np.complex64)

    def process(self, audio):
        if audio.dtype != np.float32 or audio.shape != (480,):
            raise ValueError("Expected 480 mono float32 samples")
        scaled = audio*self.gain
        frame = np.r_[self.analysis, scaled]*self.window
        self.analysis = scaled.copy()
        spec = (np.fft.rfft(frame)/960.).astype(np.complex64)
        power = np.abs(spec)**2
        features = np.array([np.mean(power[a:b]) for a, b in zip(self.borders[:-1], self.borders[1:])], np.float32)
        features = 10.*np.log10(features+1e-10)
        self.mean = features*.01+self.mean*.99
        features = (features-self.mean)/40.
        self.unit = np.abs(spec[:96])*.01+self.unit*.99
        normalized = spec[:96]/np.sqrt(self.unit)
        complex_features = np.stack((normalized.real, normalized.imag))[None, :, None].astype(np.float32)
        enc = self.encoder.process(dict(feat_erb=features[None, None, None], feat_spec=complex_features))
        mask = self.erb_decoder.process({name: enc[name] for name in ("emb", "e3", "e2", "e1", "e0")})["m"].reshape(32)
        coefs = self.df_decoder.process({name: enc[name] for name in ("emb", "c0")})["coefs"].reshape(96, 5, 2)
        # Advance every neural state for every frame, without the optional
        # upstream low-RMS / local-SNR hard-zero or inference-skipping paths.
        self.spectra[:-1] = self.spectra[1:]
        self.spectra[-1] = spec
        enhanced = spec*np.repeat(mask, self.widths)
        cplx_coefs = coefs[:, :, 0]+1j*coefs[:, :, 1]
        enhanced[:96] = np.sum(self.spectra[:, :96].T*cplx_coefs, axis=1)
        enhanced = enhanced*(1.-self.limit)+spec*self.limit
        wave = (np.fft.irfft(enhanced, n=960)*960.).astype(np.float32)*self.window
        output = (wave[:480]+self.synthesis)/self.gain
        self.synthesis = wave[480:].copy()
        return output.astype(np.float32)

    def close(self):
        pass


if __name__ == "__main__":
    build_and_check()
