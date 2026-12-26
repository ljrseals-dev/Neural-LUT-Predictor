# Cache architecture and integration status

## Implemented in this repository

- LUTAssetCache hashes the complete source bytes on every load; no path, mtime, or size identity shortcut.
- Parsed LUT entries are held in a bounded LRU. A caller-held LUT3D remains usable after eviction or source-file deletion.
- Cache key dimensions include parser version, content digest, expected LUT size, and interpolation mode.
- Expected-size and header validation run on every load, including cache hits.
- CPU application supports trilinear and tetrahedral interpolation.
- NeuralInferenceCache keys include model/checkpoint identity, reference and target tensor digests, architecture/version, preprocessing, inference parameters, LUT size, precision, and implementation version.
- Neural result caching is opt-in. No model weights are downloaded or represented as production weights.
- gpu_backend_status explicitly reports GPU LUT execution as unavailable. The protocol is an interface contract only; it does not claim upload or execution.

## FTLC status — external dependency, not bundled here

The identified compiler repository is https://github.com/rysana-os/ftlc, default branch master. Its documented interface includes:

- --cache, --cache=off, --cache=stats, and --cache=clear.
- FTLC_CACHE, FTLC_CACHE_DIR, and FTLC_CACHE_SIZE.
- GCC-style -MD / -MMD and -MF dependency output.
- Internal dependency tracking for reads, probes, directory observations, and canonical paths.
- The plugin documentation says --plugin-trace prints generated C++; it is not a filesystem-read trace.

Source inspection also shows plugin loader paths calling Track::read for loaded file bytes. This is evidence for those built-in loader paths, not proof that arbitrary custom plugin side effects or every external file read are captured.

FTLC is not part of this repository and the linked account has read-only access to its upstream repository. This PR therefore does not modify FTLC, does not add a competing wrapper around its native cache, and does not claim complete plugin dependency coverage. Use FTLC's native cache only after verifying the exact installed compiler version and its cache behavior in the consuming build. A custom wrapper remains deferred until arbitrary plugin reads and dependency completeness are proven.

## Not claimed

- No GPU backend or hardware acceleration.
- No production neural model weights or production-quality grading claim.
- No FTLC build-cache wrapper or end-to-end FTLC benchmark.
- No measured speedup claim. Performance baselines must be collected in the target runtime.
