# LLVC source and model provenance

- Upstream architecture: https://github.com/KoeAI/LLVC
- `src/llvc/model.py` and `cached_convnet.py` copied from the downloaded upstream `main` archive on 2026-11-15.
- Code license: MIT, copyright 2023 Koe AI. Full notice in `LLVC-MIT.txt`.
- Local modifications: package-relative imports and standalone sinusoidal positional encoding replacing the SpeechBrain import. Network architecture and pretrained parameter names remain unchanged.
- Model: https://huggingface.co/KoeAI/llvc_models
- Checkpoint: `models/checkpoints/llvc/G_500000.pth` (official pretrained LLVC, female target speaker LibriSpeech 8312).
- Model card declares MIT: https://huggingface.co/KoeAI/llvc_models/raw/main/README.md
- Config: https://github.com/KoeAI/LLVC/blob/main/experiments/llvc/config.json
- Research paper: https://arxiv.org/abs/2311.00873

The inference runtime needs only the generator checkpoint and config. HuBERT,
RVC, RMVPE, speechbrain, and training discriminators are not used at runtime.
The model runs locally on CPU at 16 kHz and does not need CUDA or a GPU.
The paper describes training on clean English speech; Japanese quality must be
evaluated separately, and the published paper's latency is not this app's measured
microphone-to-headphone latency.
