# Third-party notices

The framework incorporates or depends on the components below. This file is the
customer-facing attribution record; [`NOTICE`](NOTICE) is its summary, and
[`docs/PROVENANCE.md`](docs/PROVENANCE.md) records which individual files came
from where.

Licence texts are reproduced in [`licenses/`](licenses/).

## Incorporated source (code copied into this repository)

### Transformers

- Upstream: <https://github.com/huggingface/transformers> (pinned 5.19.0)
- Copyright: Google Inc., the HuggingFace Inc. team
- Licence: Apache License 2.0 — [`licenses/LICENSE-Apache-2.0.txt`](licenses/LICENSE-Apache-2.0.txt)
- Extent: `rehearsal/policies/openpi/transformers5_compat.py` ports upstream
  model components (through openpi's Transformers replacements, see below)
  and retains the Google / Hugging Face notice.

### openpi

- Upstream: <https://github.com/Physical-Intelligence/openpi>, consumed via the
  `RLinf/openpi` fork @ `c5dc4b9` plus `patches/openpi/rehearsal-metadata.patch`
  and `rehearsal-torch214.patch` (torch 2.14.1)
- Licence: Apache License 2.0 — [`licenses/LICENSE-Apache-2.0.txt`](licenses/LICENSE-Apache-2.0.txt)
- Additional terms: Gemma-derived components are subject to the Gemma Terms of
  Use — [`licenses/GEMMA-TERMS-OF-USE.txt`](licenses/GEMMA-TERMS-OF-USE.txt)
- Extent: installed as a dependency, not vendored. Two files include openpi
  code and state it in their headers (openpi ships no per-file copyright
  notice to retain): `rehearsal/policies/openpi/pi0_compat.py` (`PI0Pytorch`'s
  module construction) and `rehearsal/policies/openpi/transformers5_compat.py`
  (openpi's Gemma/PaliGemma/SigLIP replacements and `PaliGemmaWithExpertModel`,
  ported to Transformers 5; RoPE as in openpi's JAX Gemma). The rest of
  `rehearsal/policies/openpi/` uses openpi's API (transforms, configs, model) and is
  our own code.

### SGLang test helpers

`tests/_fakes/sglang_standalone.py` adapts single-process setup from
[SGLang](https://github.com/sgl-project/sglang) under
[Apache-2.0](licenses/LICENSE-Apache-2.0.txt).
Copyright 2023-2024 SGLang Team.

### Native world model serving

Saros includes diffusion code derived from
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)
(Apache-2.0). The GigaWorld implementation follows the parameter layout of
[GigaWorld-1](https://github.com/open-gigaai/giga-world-1) from the GigaWorld
Team and The HuggingFace Team (Apache-2.0). Model weights are separate assets.

### NVIDIA cosmos-framework

The marked files in `rehearsal/world_models/cosmos/conditioning/` adapt the
inference subset of [NVIDIA cosmos-framework at 4e0fe14](https://github.com/NVIDIA/cosmos-framework/tree/4e0fe142e2aeb74b456fbf9e0c0748d7028bdd7c)
and retain the
[OpenMDW-1.1 licence](licenses/LICENSE-OpenMDW-1.1.txt),
[NVIDIA notice](licenses/NOTICE-cosmos-framework.txt) and
[upstream attribution record](licenses/cosmos-framework-ATTRIBUTIONS.md.gz).
The compressed record includes credits for the full upstream project.

## Runtime dependencies and install-time source

Runtime dependencies installed from PyPI or from pinned upstream repositories
are listed in `requirements/` and `pyproject.toml`. They are not redistributed
as part of this repository and their licences travel with their own packages.
