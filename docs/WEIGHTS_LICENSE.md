# Model weights and licensing

No pretrained weights are bundled or downloaded automatically. Installation does not clone or execute third-party model code.

Any future DeOldify, RAFT, or other model adapter must document its exact upstream repository, pinned commit, weight URL, SHA-256, license, provisioning procedure, and compatibility before enabling inference. Users must provision model files explicitly. Global PyTorch serialization monkey-patches are prohibited. Do not load arbitrary pickle checkpoints; prefer safetensors or restricted state-dict formats with documented provenance.
