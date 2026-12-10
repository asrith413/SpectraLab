# SpectraLab V2 repository audit

Baseline commit `6a10317df0f8a5a1446650c8273d2a305e77d857` on `main`. Work proceeds on `spectralab-v2`.

- The RF core owns waveform generation, normalization, fitting, scoring, calibration, and checkpoint reload. The API uses this same core for inference and durable workers publish checksummed artifacts.
- The current independent study uses source-protected partitions and frozen CPU protocol files. Its raw residual rankings were near chance. The classifier benchmark added per-SNR confusion matrices and an independently tested residual classifier.
- The historical reconstructor's convolutional latent shape is `[batch, latent, 16]`. The default is 512 scalar activations for a 256-scalar input. Reproducibility requires keeping its weights and architecture available.
- The historical frontend has a static browser interpreter for a small list of operators. The authenticated research workspace can run PyTorch detectors through the API.
- The local stack covers SQLite and the repository documents a separate PostgreSQL, Redis, Celery and Nginx check. Acceptance with live identity, storage, and compute services requires access to those services.
- RadioML inspection exists. A labeled external benchmark and measured transfer performance are separate work. This CPU execution has no available CUDA device.

The first implementation uses opt-in models and score methods. The existing pilot assets and routes provide a stable historical reference. See the [previous implementation status](implementation-status.md) and [classifier benchmark](classifier-benchmark.md).
