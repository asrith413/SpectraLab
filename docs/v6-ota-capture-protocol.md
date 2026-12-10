# V6 over-the-air capture protocol

**Status. Awaiting an authorized capture facility or a recording-to-window map.** The published [OTA-ModSet schema](https://github.com/penguin8867/OTA-ModSet/blob/main/README.md) contains the required labels and sample partitions but does not document recording/session membership per window. It is insufficient for recording-independent evaluation. No RF transmission, recording, equipment purchase or external disclosure was performed.

## Capture and specimen registration

Run this protocol only within the facility's written authorization. Capture full, immutable I/Q recordings and produce a manifest before windowing. Include BPSK, QPSK and 16QAM as known classes, and 64QAM in the independent evaluation cohort. Document the available additional unknowns and their provenance. Assign labels from the transmitter recipe and schedule, independently of receiver predictions.

Use persistent IDs with these fields:

| Record list | Required fields |
| --- | --- |
| `sessions` | `session_id`, `acquired_utc`, `receiver_id`, `setup_id`, `collection_authorization_ref` |
| `captures` | `capture_id`, `session_id`, `source_waveform_id`, `split`, `label`, `sample_rate_hz`, `samples`, `asset`, `iq_sha256` |
| `windows` | `capture_id`, `start_sample`, `sample_count` |

Preserve source waveform identity across replays, hardware changes, and receiver views. Record acquisition chain version, gain settings, format, clock configuration, channel condition, and independently measured SNR where available. Keep proof of authorization private. `asset` is relative to the supplied raw-asset root. Use whole independent session cohorts and avoid reused source waveform IDs across splits. Repeated receiver views of the transmission remain dependent, even if they have different recordings. For uncertainty, group at least by session or by shared source waveform, whichever induces the larger connected group.

## Separation and execution

Use `fit`, `calibration`, `development`, and `evaluation` assignments at session/source registration. Restrict fit and cutoff calibration to known modulations. Put separate receiver setups or acquisition sessions into evaluation and preregister the supported conditions. Treat multiple SNR windows and other derived variants from one recording as the same capture. Use 128 complex samples, non-overlapping offsets, the frozen RMS normalization and known-only calibration. Record total and per-label counts, capture duration, acquisition window budget, and CPU score latency before inspecting the held-out cohort.

Run the metadata and raw-file preflight before scoring:

```bash
python -m scripts.audit_v6_capture_manifest capture-manifest.json capture-audit.json --asset-root recorded-iq
```

The preflight rejects session/source/digest leakage, duplicate bytes, unknowns in fit or calibration, and overlapping/out-of-bounds windows. Recordings must trace to real sessions and independent class labels. Verify those facts with the collection log and checksum manifest. A structural pass plus verified file hashes is a prerequisite for scoring. Keep the final asset manifest, scorer versions, thresholds, and hashes with the experimental report.
