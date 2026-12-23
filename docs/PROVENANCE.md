# Provenance

English | [简体中文](PROVENANCE.zh-CN.md)

This page records where Rehearsal's source code comes from and how that is checked.
Attribution for third-party components is in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)
and [NOTICE](../NOTICE).

## Own code

Everything under `rehearsal/`, `configs/`, `examples/`, `scripts/`, `tools/` and `tests/` is
Cirquar Technologies' own code, licensed under the Apache License 2.0, except the upstream
portions described below. The code base started from a copy of
[RLinf](https://github.com/RLinf/RLinf) (Apache-2.0); every file has since been compared
against RLinf's main branch and its v0.2 and v0.3 releases, and no RLinf code remains.
The rubric formats and the [RoboDojo toy protocol](../configs/reward_model/protocols/robodojo_toy.yaml),
including its example prompt, were written for Rehearsal. Users supply their own
checkpoint-specific reward protocols separately.

The BAJIE policy transforms (`rehearsal/policies/openpi/policies/bajie_policy.py`,
`rehearsal/policies/openpi/dataconfig/bajie_dataconfig.py` and the bounded action decoding
in `rehearsal/policies/openpi/normalization.py`) were written for Rehearsal to reproduce
the input and output transforms used to train a BAJIE π0.5 policy. No code was copied.
`tests/fixtures/openpi/aloha_bajie_mix_transforms.json` holds the outputs of the policy's
training transforms on synthetic rows, against which the transforms are tested.

## Files that include upstream code

| File | Upstream | Retained notice |
| --- | --- | --- |
| `rehearsal/policies/openpi/pi0_compat.py` | [openpi](https://github.com/Physical-Intelligence/openpi): the module construction of `PI0Pytorch` | "Portions derived from openpi (Physical Intelligence)" (openpi publishes no per-file notice) |
| `rehearsal/policies/openpi/transformers5_compat.py` | openpi's Gemma / PaliGemma / SigLIP replacements and `PaliGemmaWithExpertModel`, ported to Transformers 5; [Transformers](https://github.com/huggingface/transformers) model components | Google Inc. and HuggingFace Inc. team copyright, and the openpi statement |
| `rehearsal/world_models/saros/models/wan_video_dit.py` and `wan_video_text_encoder.py` | [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) | DiffSynth-Studio attribution |
| `tests/_fakes/sglang_standalone.py` | [SGLang](https://github.com/sgl-project/sglang) single-process test setup | SGLang Team copyright |

Each of these files keeps the upstream notice, states that it includes third-party code
under the Apache License 2.0, and states that it was modified (Apache-2.0 sections 4(b)
and 4(c)). The upstream portions remain under their own licence.

## World model inference and dependencies

Rehearsal ships its world model backends, the shared Diffusion runtime and the
dual-arm action transforms. The Cosmos3 backend
includes code from [NVIDIA cosmos-framework](https://github.com/NVIDIA/cosmos-framework)
under OpenMDW-1.1. The installer fetches openpi and LeRobot from pinned commits.
See the upstream revisions and licences in
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## How it is checked

- The original source review compared tracked Python files with upstream checkouts
  (RLinf, openpi, Transformers, DiffSynth-Studio) by normalized body similarity and
  classified them as unmodified upstream (A), derived (B) or own work (C). Files that
  similarity could not settle were decided by reading them.
- The result is `tests/fixtures/license_manifest.json`: the derived files with the notices
  each must keep, and the own files. Notices are only ever added; removing one is a
  reviewed edit.
- `tools/apply_license_headers.py` writes every header from the manifest, and
  `tests/repo/test_license_headers.py` fails if a header or a retained notice is missing.
