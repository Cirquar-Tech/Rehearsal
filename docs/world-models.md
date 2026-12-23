# World models

English | [简体中文](world-models.zh-CN.md)

A run selects one frozen world model. The built-in Saros, Cosmos3 and GigaWorld-1
backends share the SGLang Diffusion runtime. [External backends](#adding-a-backend)
can use it or run inference directly in their own worker. World model workers
are independent of the policy workers and can [share GPUs or use their own](configuration.md#gpu-placement).

Choose a Hydra group under `configs/wm/`. For example, `wm=realworld_cosmos`
selects Aloha's Cosmos3 assets, its adapter settings and one-frame conditioning.
`wm=custom` drops the previous group's options and lets you supply an import path
in `world_model_env.model.model_type`. See [external models](configuration.md#external-models).

## Overview

| | Saros | Cosmos3 | GigaWorld-1 |
| --- | --- | --- | --- |
| `model_type` | `saros` | `cosmos` | `gigaworld` |
| Backend | `SarosBackend` (`rehearsal/world_models/saros/`) | `CosmosBackend` (`rehearsal/world_models/cosmos/`) | `GigaWorldBackend` (`rehearsal/world_models/gigaworld/`) |
| Engine (`serving/engine.py`) | `SarosSGLangEngine` | `CosmosSGLangEngine` | `GigaWorldSGLangEngine` |
| Conditions on | The last `world_model.condition_length` observations of the branch (frames, native states) and the actions between them, the chunk's actions, the task instruction | The current frame of every camera and the current native state, the chunk's actions, the task instruction | The current frame of every camera, up to `condition_length` native states, the chunk's actions, a reference pose (fixed-base arms), a latent memory of the branch's past, the task instruction |
| Predicts | `target_length` frames and native states | `target_length` frames and native states | `target_length` frames and native states |
| Checkpoint | `model.safetensors` + `saros_config.json`, with the shared Wan 2.2 VAE, UMT5 encoder and tokenizer | A Diffusers checkpoint with `cosmos_wm_serving.json` | A portable checkpoint (`model.safetensors` + `gigaworld_config.json`) and the GigaWorld-1 Pro root for its frozen encoders |
| GPU | Ampere or Hopper | Hopper only (FlashAttention 3) | Ampere or Hopper |

The toy uses a chunk of 20 frames (`world_model.target_length: 20`, the policy's
`actor.model.num_action_chunks`) and two chunks per branch.

## One chunk

Each built-in backend processes one chunk of a batch of branches as follows.

1. The policy worker sends the context and actions to a world model worker, which converts
   the actions into the model's declared action space (`Embodiment.action_converter`).
   `WorldModelRolloutRequest.from_policy_actions` converts the context's history actions with the same map, so recorded and generated
   history are encoded alike. Contexts always store actions in the policy's space.
2. The embodiment's adapter for this backend encodes the actions (for example relative to
   the branch's current end-effector pose) and the branch's states.
3. The model submits one engine request per branch. The engine's scheduler groups requests
   with compatible sampling settings and layouts, up to
   `world_model.inference_micro_batch_size` branches per denoising call.
4. Each request carries its own seed, `world_model_env.model.seed` plus the branch's chunk
   index (`ROLLOUT_CHUNK_INDEX` in the context). The noise therefore does not depend on how
   branches are batched. Branches of one group share the world model's seed at each chunk;
   they differ through the policy's sampling.
5. The adapter decodes the predicted native states into the observation's `states` (and
   may truncate branches it cannot follow, see RoboDojo in
   [embodiments.md](embodiments.md)). `advance_contexts` builds each branch's next context
   from the last generated observations.

Observations keep each camera at the size its producer emitted. A model resizes its own
copy of each frame to its served size (PIL bilinear), so recordings and generated frames
of different sizes can feed the same model.

## Embodiment contracts

Set `world_model_env.model.embodiment` to a built-in name or an
[external entry](embodiments.md#adding-an-embodiment) such as
`my_lab.arm_a.cosmos:COSMOS`. An import path must point to an instance of the
selected backend's entry type. Its `embodiment` must match `env.train.env_type`.
The same entry defines checkpoint validation, the action space and the adapter
used for inference.

| Backend | Entry type | Built-in examples under `rehearsal/embodiments/<name>/` | Backend-specific fields |
| --- | --- | --- | --- |
| Saros | [SarosEmbodiment](../rehearsal/world_models/saros/embodiments.py) | `saros_contract.py` (`SAROS`) | Supported domains and sidecar validator |
| Cosmos3 | [CosmosEmbodiment](../rehearsal/world_models/cosmos/adapter.py) | `cosmos_contract.py` (`COSMOS`) | Serving contract's `embodiment`, action and state widths, view names |
| GigaWorld-1 | [GigaWorldEmbodiment](../rehearsal/world_models/gigaworld/adapter.py) | `gigaworld_contract.py` (`GIGAWORLD`) | Action, native state and reference pose widths |

The bundled entries declare these action spaces.

| Embodiment (`env_type`) | Saros | Cosmos3 | GigaWorld-1 |
| --- | --- | --- | --- |
| RoboCasa (`robocasa`) | `executed_osc12` | `executed_osc12` | `executed_osc12` |
| RoboDojo (`robodojo`) | `joint14` | `joint14` | `joint14` |
| Aloha (`realworld`) | `eef_world16` | `eef_world16` | `eef_world16` |
| BAJIE (`bajie`) | `eef_body12` | Not served | Not served |
| Unitree G1-D (`unitree`) | `unitree19` | `unitree19` | Not served |

At startup the backend checks the checkpoint's own description (the Saros sidecar, the
Cosmos serving contract, the GigaWorld sidecar) against the entry: widths, cameras and
their order, chunk length, link names and base transforms. Keep the matching URDF,
sidecar and weights together ([assets.md](assets.md)). File contents are not compared.

## Configuration

The section-by-section reference is in [configuration.md](configuration.md); this page adds
what each backend requires.

### Built-in configuration keys

| Key | Meaning |
| --- | --- |
| `world_model.condition_length` | Observations a branch conditions on. Must equal `reset_sampler.context_length` |
| `world_model.target_length` | Frames per chunk; must equal the policy's chunk length |
| `world_model.inference_micro_batch_size` | Largest group of branches the engine denoises at once (the engine's `batching_max_size`); compiled or warmed up for every size from 1 at startup |
| `world_model.num_images_in_input` | Must equal the number of cameras the model reads |
| `world_model_env.model.model_type` | `saros`, `cosmos` or `gigaworld` for the built-ins. External backends use `package.module:Backend`. |
| `world_model_env.model.seed` | Base seed; each chunk adds the branch's chunk index |
| `world_model_env.model.num_inference_steps` | Denoising steps |
| `world_model_env.model.serving` | Engine options (below); each backend requires exactly its own set of keys |
| `rollout.services.world_model` | How the rollout batches requests before they reach the engine ([architecture.md](architecture.md#services-and-batching)) |

### Serving and memory

| `serving` key | Saros | Cosmos3 | GigaWorld-1 | Meaning |
| --- | :---: | :---: | :---: | --- |
| `batching_delay_ms` | ✓ | ✓ | ✓ | How long the engine's scheduler waits to fill a group |
| `reply_timeout_s` | ✓ | ✓ | ✓ | Upper bound on one rollout call; a timeout or an engine exit raises |
| `release_memory` | ✓ | ✓ | ✓ | `true`: the engine sleeps and frees its GPU memory outside its rollout phase; `false`: it stays resident |
| `compile` | ✓ | | ✓ | `torch.compile` the DiT for every group size at startup |
| `warmup` | | ✓ | ✓ | Run every group size once at startup |

A WM worker starts its Diffusion engine through the same
[launcher](../rehearsal/serving/sglang/launcher.py) that runs managed SRT reward servers.
The launcher checks readiness and applies the initial residency policy before
returning the handle. The worker owns the engine and its scheduler processes.
With `release_memory: true` it wakes the engine for generation and puts it to sleep
after in-flight requests finish. With `false` the engine stays resident.
The policy calls the WM host over [binary HTTP](serving.md).

### Saros

| Key under `world_model_env.model` | Meaning |
| --- | --- |
| `init_checkpoint` | The `.safetensors` weights |
| `saros_config_path` | The sidecar; must be `saros_config.json` in the same directory as the weights |
| `domain` | The sidecar embodiment to serve: its `name`, or a dataset name that only one active embodiment uses |
| `embodiment` | An import path to a [SarosEmbodiment](../rehearsal/world_models/saros/embodiments.py) instance or a built-in name (`robocasa_native_v1`, `robodojo_eef_v1`, `aloha_realworld_v1`, `bajie_eef`, `unitree_g1d_dex1`) |
| `vae_path`, `text_encoder_path`, `tokenizer_path` | Wan 2.2 VAE, UMT5 encoder and tokenizer (`paths.wan`, or per embodiment) |
| `image_size` | Per-view `[height, width]` |
| `view_metadata` | One entry per camera: `camera_key` (`observation.images.<name>`), `description`, `dropout_protected` |
| `num_inference_steps`, `sigma_shift` | Sampling (`configs/wm/saros.yaml` sets 50 and 5.0, with 20 steps in `saros_20.yaml`) |

Saros checks camera order and descriptions against `saros_config.json` before
startup. The [BAJIE defaults](../configs/wm/bajie_saros.yaml) use uppercase
`BAJIE` in both descriptions. If a checkpoint uses different capitalization,
copy its camera entries verbatim into `world_model_env.model.view_metadata`
in your run configuration. Leave the checkpoint files unchanged.

Saros needs `condition_length % 4 == 1` and `target_length % 4 == 0` (the Wan VAE packs
four frames per latent after the first). The sidecar decides the resolutions and the
condition and prediction lengths it was trained for. RoboDojo adds `robodojo_urdf_path` and
`ik`. Aloha, BAJIE and Unitree G1-D add `realworld_urdf_path`, `bajie_urdf_path` and
`unitree_urdf_path` respectively
([embodiments.md](embodiments.md)).

### Cosmos3

| Key under `world_model_env.model` | Meaning |
| --- | --- |
| `checkpoint_dir` | The converted checkpoint |
| `embodiment` | `realworld`, `robocasa`, `robodojo`, `unitree` or an import path to a `CosmosEmbodiment` instance |
| `cameras` | The embodiment cameras of the contract's views, in order |
| `num_inference_steps`, `sigma_shift`, `seed` | Sampling settings from `configs/wm/cosmos.yaml` |

For a custom Cosmos3 group, set `embodiment` explicitly. Aloha uses
`embodiment: realworld`. The entry's `contract_embodiment` must match the
`embodiment` in `cosmos_wm_serving.json` (`aloha_arx_x5` for Aloha).

Cosmos3 conditions on one frame. Set `world_model.condition_length=1` and
`reset_sampler.context_length=1`. `target_length` must equal the contract's `chunk_length`.
The engine returns a reconstruction of the input frame and state first; it is dropped, and
the following frames form the chunk.

### GigaWorld-1

| Key under `world_model_env.model` | Meaning |
| --- | --- |
| `checkpoint_dir` | The portable checkpoint |
| `assets_dir` | The GigaWorld-1 Pro root holding `vae/`, `text_encoder/` and `tokenizer/` |
| `embodiment` | `realworld`, `robocasa`, `robodojo` or an import path to a `GigaWorldEmbodiment` instance |
| `domain` | Embodiment name or unique dataset name in `gigaworld_config.json` |
| `cameras` | The sidecar's `camera_keys`, in order |
| `num_inference_steps`, `seed` | Sampling settings from `configs/wm/gigaworld.yaml` |
| `state_transform` | `null`, or `package.module:function` applied to every predicted native state |

To migrate an older GigaWorld-1 group, move the checkpoint identifier from
`embodiment` to `domain` and select the adapter with `embodiment`. For example,
replace RoboDojo's `embodiment: robodojo_arx_x5` with these two settings under
`world_model_env.model`.

```yaml
embodiment: robodojo
domain: robodojo_arx_x5
```

The sidecar fixes the temporal layout. `world_model.condition_length` must equal its
`condition_states`, `target_length` its `prediction_frames`, and
`offline_data.history_frames` its `history_frames`. With history frames set, an anchor's
context also carries up to that many recorded frames before the anchor and the episode's
frame 0. The first chunk of a branch sends them and the server encodes the memory from
them; the memory the server returns travels in the next context's metadata
(`gigaworld_memory`) and goes back with the branch's next chunk. The server keeps no branch
state. The RoboCasa group sets `state_transform:
rehearsal.embodiments.robocasa.poses:yaw_only_base`, which keeps only the heading of the
predicted base orientation, as the Saros RoboCasa adapter does.

## Checkpoint formats

Saros, Cosmos3 and GigaWorld-1 share the embodiment registry format. For
end-effector actions expressed relative to the last conditioning frame, the
`chunk_anchor.format` field must be `absolute_eef_geometry`. A missing or
different format is rejected. Embodiments that do not use this representation
keep `chunk_anchor` set to `null`.

**Saros.** `model.safetensors` and its `saros_config.json` sidecar in one directory. The
weights load strictly by key and shape; the sidecar describes the embodiments, their action
and state fields, cameras and training resolutions. Point `paths.wan` at the
Wan2.2-TI2V-5B-Diffusers component directories under `models/wan2.2/`, namely
`vae/`, `text_encoder/` and `tokenizer/`. Preserve the component configs with
their weights. Both the initial asset check and the engine use those directories.

**Cosmos3.** Point `world_model_env.model.checkpoint_dir` (or `paths.<embodiment>.cosmos`)
at a Diffusers checkpoint directory with `cosmos_wm_serving.json`. This file specifies
the embodiment, view names, frame size, chunk length and action and state widths.
Keep the `cosmos_config.json` registry with the checkpoint for the RoboDojo, Aloha and Unitree G1-D
geometry checks. Export the Unitree G1-D serving directory with `conditioning: registry`
and the matching `embodiment_id`. Each 240×320 view gets 8 black rows above and
below for a 256×320 canvas.

**GigaWorld-1.** A portable checkpoint is `model.safetensors` and `gigaworld_config.json`.
Use the sidecar exported with the weights. The VAE and UMT5 come from `assets_dir`.
In both Cosmos3 and GigaWorld-1 configs, frozen asset references contain only
`name`. Export configs with this structure before loading them.

Asset locations and environment variables are listed in [assets.md](assets.md).

### Joint checkpoints

The worker opens one engine per deployment and lends it to every adapter. Each
replica loads one set of weights. In mixed runs, select each robot's entry with
`embodiments.<name>.world_model_env.model.embodiment`. The key `<name>` matches
`env.train.env_type`. The policy still needs transforms and statistics for each
robot, and the reward backend must accept all of them. CPU tests use simulated
exports. Check the training assets before running with real weights.

- **Saros** selects each `domain` from the common sidecar.
- **GigaWorld-1** resolves `world_model_env.model.domain` in
  `gigaworld_config.json`. Each entry defines its cameras, renderer and native
  state schema. The context keeps each branch's own memory. Numeric `temporal.fps`
  must match every entry. A joint model trained at native rates can explicitly
  export `temporal.fps: "per_embodiment"`. In this mode the registry supplies the
  rate for both conditioning and prediction, e.g. Aloha at 30 Hz and RoboDojo at
  25 Hz.
- **Cosmos3** keeps the flat `cosmos_wm_serving.json` for single-protocol exports.
  A joint export sets `version` to `2` and `contracts` to a map of each `env_type`
  to a complete serving contract. Each entry uses `conditioning: registry` and a
  distinct numeric `embodiment_id` from the same `cosmos_config.json`. Camera order,
  canvas, frame rate, chunk length, channel widths and domain must match that
  training entry. The `realworld` contract sets `embodiment: aloha_arx_x5` and
  the `robodojo` contract sets `embodiment: robodojo_arx_x5`. When warmup is
  enabled, each protocol runs once at every group size. A single robot can
  also select its entry from a joint export.

Cosmos3 and GigaWorld-1 batch only requests with matching protocols, views,
resolution, horizon and sampling settings. Each branch retains its own seed.
Editing a single-robot export cannot supply the missing training entries or weights.

## Adding a backend

### Direct inference

Install a zero-argument `WorldModelBackend` subclass in your package on all
nodes. Rehearsal imports it on demand. The package can live outside the repo.
See the [CPU test](../tests/world_model/test_custom_wm.py) for a
checkpoint-free implementation using synthetic Aloha observations. To select
your plugin in a compatible configuration, replace the WM group with
`wm=custom` and set `world_model_env.model.model_type=my_pkg.wm:Backend`.

1. `validate_offline_cfg(cfg, embodiment)` validates the plugin's assets and
   options. `spec(cfg)` returns a `WorldModelSpec` with condition and chunk
   lengths, action space, camera names and whether the model predicts native states.
2. The worker passes a copy of the model settings to `runtime_cfg(cfg, model_cfg)`.
   Use this optional hook to include other inputs such as the condition length.
   Retain `precision` so the factory can derive `torch_dtype`.
3. `build(model_cfg, torch_dtype)` returns a `BaseWorldModel`. The default
   `serving_spec` returns `None`. This path allocates no SGLang ports and starts
   no scheduler. A model that owns resources can implement `offload`, `reload`
   and `close`. Use `max_concurrency=1` if it can process only one batch at a time.
4. Declare the input space once in `WorldModelSpec.action_space`. The worker
   resolves each embodiment's converter before starting the engine.
   `rollout(request)` receives the converted actions and history along with
   the original policy actions. Return a `WorldModelEnvOutput` with batched
   observations for every frame and a required `next_contexts` list with one
   entry per branch. Use `advance_contexts` with `request.policy_actions` to
   keep action history in policy coordinates.

For RoboDojo, `joint14` passes joint commands to the plugin directly.
If a plugin takes world-frame end-effector targets (`eef_world16`), add
`robodojo_urdf_path: ${paths.robodojo.urdf}` and `robodojo_base_transforms`
under `world_model_env.model`. The latter maps `left` and `right` to the
calibrated 4×4 transforms from each arm base to the world. The converter
uses only this geometry. The three built-in adapters read their own
checkpoint geometry and all take `joint14`.

### Managed Diffusion

A plugin can ask the worker to manage one Diffusion engine by returning a
`DiffusionSpec`. In this example the plugin's `Backend` validates and forwards
`checkpoint_dir` and `serving.release_memory`. `DynamicsModel` adapts requests
to the plugin's `VideoEngine`.

```python
from functools import partial

from rehearsal.serving.sglang.diffusion.launch import DiffusionSpec
from my_pkg.wm import Backend, DynamicsModel, VideoEngine


class ServedBackend(Backend):
    def serving_spec(self, model_cfg):
        factory = partial(VideoEngine, model_cfg.checkpoint_dir)
        return DiffusionSpec(factory, release_memory=model_cfg.serving.release_memory)

    def build(self, model_cfg, torch_dtype=None, *, engine):
        return DynamicsModel(model_cfg, scheduler=engine)
```

The launcher calls the factory with the reserved ports in the `server_args`
keyword. For a new pipeline, subclass `SGLangEngine` as in
[Saros](../rehearsal/world_models/saros/serving/engine.py), set `_plugin_module` and
`_pipeline_name` and implement `_build_requests` and `_parse_outputs`. The shared
engine supplies `health`, `sleep`, `wake` and `shutdown`. The model receives a `DiffusionClient` and calls
`engine.rollout(...)` for inference. Only the worker can change residency or
close the shared scheduler. Startup uses the native SGLang worker bootstrap and
tracks each rank from spawn. A missing readiness reply times out after
`reply_timeout_s` within the rollout manager's overall startup budget.
The [launcher tests](../tests/services/test_sglang_launcher.py) exercise this contract
using a CPU scheduler fixture.

### Multiple embodiments

A run with one named robot uses `build`. For two or more robots, use the same
class path throughout the run. Implement `validate_embodiments(cfgs)` to check
shared settings and `build_embodiments(model_cfgs, torch_dtype)` to return a
model per robot.
If they share a managed engine, also implement `embodiments_serving_spec(model_cfgs)`
and accept the keyword `engine` in `build_embodiments`. The worker creates and closes
the shared engine once.
