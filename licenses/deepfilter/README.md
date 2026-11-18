# DeepFilterNet3 low-latency model

KoeSwitch uses the pretrained `DeepFilterNet3_ll_onnx.tar.gz` model by Hendrik
Schröter and the DeepFilterNet contributors. Inference runs locally on the CPU
with ONNX Runtime. No new model training is performed.

Official repository: https://github.com/Rikorose/DeepFilterNet

Pinned source revision: `7b14b895fe7fc42cab72b4a4c1e49c982bd6404b`

Original model:
https://raw.githubusercontent.com/Rikorose/DeepFilterNet/7b14b895fe7fc42cab72b4a4c1e49c982bd6404b/models/DeepFilterNet3_ll_onnx.tar.gz

Original archive SHA256:
`5998e58e8ba0e09bb76986ef97b84afa065a571ef282d4a1222f341e3251cf3a`

The upstream author explicitly includes **all code and model weights** under
the user's choice of MIT or Apache-2.0. The unchanged official README containing
that grant is included as `README.upstream.md`; both complete license texts are
included here. Copyright (c) 2021 Hendrik Schröter. Upstream references and their
SHA256 values are recorded in `UPSTREAM.json`.

KoeSwitch's changes:

- Expose the six GRU initial/final hidden states as standard ONNX inputs/outputs.
- Replace nine left temporal zero-padding nodes with finite causal convolution
  caches exposed as standard ONNX inputs/outputs. Trained weights are unchanged.
- Keep those 15 states between calls. Model preparation verifies every output
  against original whole-sequence inference using 24 seeded random frames.
- Implement the upstream 48kHz/960-sample Vorbis-window STFT, 480-sample hop,
  32 ERB features, normalization and five-frame complex filtering in NumPy.
- Advance every state on every frame. Upstream optional RMS/local-SNR hard-zero
  gates and inference-skipping paths are omitted to preserve quiet speech/tails.
- Use constant internal conditioning gain 4 followed by division by 4; this does
  not change the intended output volume. No automatic gain tracking is used.

Reference implementations are included under `upstream/`. The runtime is
`src/deepfilter.py`; it requires `onnxruntime`, not the `onnx` graph-building
package. Models are kept separately under
`models/enhancement/DeepFilterNet3_ll/`. Every model/state file has a fixed
SHA256 checked before inference. There is no raw-microphone fallback.

To recreate the models from the source ZIP, first install the application's
build dependencies (`onnx==1.19.1`, `onnxruntime==1.23.2`, `numpy==2.2.6`), then run:

```powershell
.venv/Scripts/python.exe scripts/prepare-deepfilter.py
```

The script downloads the fixed original model, checks its SHA256, reads only
the four expected archive files, transforms the graphs, performs the streaming
parity check, and emits the separately stored model files and `MODEL.json`.
It does not require `research/`, training data, Rust, GCC or CUDA. For an existing
original archive use `--archive path/to/DeepFilterNet3_ll_onnx.tar.gz`.

The neural model has zero lookahead; the STFT overlap contributes 480 samples
(10ms). KoeSwitch's arbitrary-block adapter adds 480 priming samples, for a
20ms design delay measured by waveform correlation in the offline public-speech
test. Audio-device buffering, conversion and output queues add further delay.
This is not an acoustic microphone-to-headphone latency measurement.
