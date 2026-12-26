# Architecture

The classical path imports NumPy only: validate RGB float data in [0,1], compute reference-image statistics, build a deterministic heuristic 3D LUT, then apply by trilinear interpolation or exchange conventional red-fastest .cube files.

Reference statistics describe the supplied pixels. They do not identify film stock, camera, lens, lab process, lighting, or historical provenance. Creative grading presets are explicitly separate from measured statistics.

The neural path is optional and isolated behind lazy PyTorch imports. It uses independent reference and target encoders and predicts a LUT. The synthetic dataset creates distinct reference/target samples and a known inverse transform target. It tests plumbing only, not historical emulation or real-world generalization.

Video support is limited to FFprobe metadata inspection. It does not currently perform frame-accurate grading, audio muxing, frame-rate conversion, optical-flow stabilization, or resume-safe transcoding.
