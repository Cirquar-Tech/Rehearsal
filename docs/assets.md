# Assets

English | [简体中文](assets.zh-CN.md)

Rehearsal never downloads weights or data on its own. The runtime reads local
files whose locations come from `configs/paths/default.yaml`. All of them are
built from two roots:

| Variable | Default | Holds |
| --- | --- | --- |
| `REHEARSAL_DATA_ROOT` | `data/` in the repository | Offline datasets, reward windows and rubrics |
| `REHEARSAL_MODEL_ROOT` | `models/` in the repository | Policies, world models, reward models and shared encoders |

A single entry can be pointed elsewhere with a Hydra override of its key in
`configs/paths/default.yaml`, for example when a checkpoint lives on another disk:
`paths.robodojo.policy=/your/path/policy`.

## Availability

### Required for the toy

Supply the [recordings, windows and rubrics](data.md#example-data) and the
following files. The toy uses GRPO without a critic or simulator.

- Place the RoboDojo π0.5 policy under `models/robodojo/policy/`. Include
  `model.safetensors`, `config.json` with `"source_config": "pi05_robodojo"`,
  and `assets/pi05_robodojo/norm_stats.json` with 14-channel state and action
  statistics. The [built-in configuration](../rehearsal/policies/openpi/dataconfig/__init__.py)
  requires 224 × 224 images. The training step is optional.
- Saros weights and matching `saros_config.json` in `models/robodojo/saros/`,
  plus `models/robodojo/ARX-X5.urdf` for ARX-X5 arm kinematics.
- Image-only Rubric checkpoint in `models/robodojo/reward_rubric/` that can
  return the single JSON rating requested by [`robodojo_toy`](rewards.md#protocol-files).
  If `rubrics.json` specifies `protocol.name`, the toy expects `robodojo_toy`.
- [Wan components](#wan-components-for-saros) and PaliGemma tokenizer.

The data archive and source code contain no model checkpoints.

### Component reference

Other entries below are needed only by the corresponding components.

| Asset | Path under the root | Availability |
| --- | --- | --- |
| Wan 2.2 VAE, UMT5 encoder and tokenizer | `models/wan2.2/` | Public upstream (Wan 2.2) |
| Qwen3.5-0.8B (PPO critic backbone) | `models/qwen3.5-0.8b/` | Public upstream (Qwen) |
| PaliGemma tokenizer (OpenPI) | `$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model` (default `~/.cache/openpi/`) | Public upstream (OpenPI) |
| RoboCasa π0.5 policy | `models/robocasa/policy/` | Not shipped |
| RoboCasa Saros world model | `models/robocasa/saros/` | Not shipped |
| RoboCasa Cosmos3 world model | `models/robocasa/cosmos3/` | Not shipped |
| RoboCasa GigaWorld-1 world model | `models/robocasa/gigaworld/` | Not shipped |
| RoboCasa rubric reward model | `models/robocasa/reward_rubric/` | Not shipped |
| RoboCasa success reward model | `models/robocasa/reward_success/` | Not shipped |
| RoboCasa offline rollouts, windows and rubrics | `data/robocasa/` | Not shipped |
| RoboDojo recordings, windows and rubrics | `data/robodojo/` | Separate toy archive (`rehearsal_example.zip`), or supply your own data |
| RoboDojo models and URDF | `models/robodojo/` | Not shipped |
| Aloha data, models and URDF | `data/aloha/`, `models/aloha/` | Not shipped |
| BAJIE data, models and URDF | `data/bajie/`, `models/bajie/` | Not shipped |
| [Unitree G1-D](embodiments.md#unitree-g1-d) data, models and URDF | `data/unitree/`, `models/unitree/` | Not shipped |
| Aloha + BAJIE world and reward models | `models/aloha_bajie/` | Not shipped |
| RoboCasa simulator | `models/robocasa/simulator/env.sh` | Not shipped: install RoboCasa yourself, see [simulator-evaluation.md](simulator-evaluation.md). Only evaluation needs it. |

## Layout

```text
data/
  robocasa/
    rollout/                 LeRobot v3 rollout episodes for the selected tasks
    rubric/
      windows.json           reward windows over the rollouts
      windows_train.json     the reviewed training keyframes among them
      rubrics.json           one rubric per window
    scene_cache/             recorded scenes for fixed-scene simulator evaluation
  robodojo/
    training/rollout/        LeRobot v3 policy recordings (train split)
    training/expert/         Optional expert recordings for custom configurations
    rubric/                  windows.json, rubrics.json
  aloha/                     LeRobot v3 recordings, one or more sources per task
    rubric/                  windows.json, rubrics.json
  bajie/
    recordings/              LeRobot v3 recordings, one directory per task
    rubric/                  windows.json, rubrics.json
  unitree/
    <task>_clean/            manifest.json, episodes/*.h5
    rubric/                  windows.json, rubrics.json
models/
  wan2.2/
    vae/                     config.json and VAE weights
    text_encoder/            config.json and UMT5 weights
    tokenizer/               tokenizer_config.json and either tokenizer.json or spiece.model
  qwen3.5-0.8b/
  gigaworld-1-pro/           GigaWorld-1 Pro root (VAE, UMT5, tokenizer)
  robocasa/
    policy/                  π0.5 checkpoint (model.safetensors, norm stats)
    saros/                   model.safetensors, saros_config.json
    cosmos3/                 Diffusers checkpoint with cosmos_wm_serving.json
    gigaworld/               portable checkpoint with gigaworld_config.json
    reward_rubric/
    reward_success/
    simulator/env.sh         environment script of a RoboCasa simulator install
  robodojo/
    policy/  saros/  cosmos3/  gigaworld/  reward_success/  reward_rubric/
    ARX-X5.urdf
  aloha/
    policy/  saros/  cosmos3/  gigaworld/  reward_success/  reward_rubric/
    ARX-X5.urdf
  bajie/
    policy/                  User-supplied π0.5 checkpoint (model.safetensors, assets/<asset_id>/)
    saros/                   model.safetensors, saros_config.json with a bajie embodiment
    reward_success/  reward_rubric/
    BAJIE.urdf               arm_base_link -> objects_link forward kinematics
  unitree/
    policy/  saros/  cosmos3/  reward_success/  reward_rubric/
    Unitree-G1-D.urdf
  aloha_bajie/               shared checkpoints for Aloha and BAJIE
    saros/                   model.safetensors, saros_config.json with both embodiments
    reward_success/  reward_rubric/
```

Keep each arm's geometry in the directory for its embodiment. If the files have
different names, override `paths.robodojo.urdf`, `paths.realworld.urdf`,
`paths.bajie.urdf` or `paths.unitree.urdf` in your run configuration.

For RoboDojo and Aloha, use `robodojo_arx_x5` and `aloha_arx_x5`, respectively,
for `world_model_env.model.domain` in Saros and GigaWorld-1 and for the
`embodiment` field in the Cosmos3 serving contract. Use a matching export if the checkpoint uses another identifier.
Keep the numerical training IDs, state layouts and [gripper units](embodiments.md#gripper-units)
associated with the original weights.

A world model's sidecar (`saros_config.json`, `gigaworld_config.json`, or the
Cosmos serving contract) must stay next to its weights: the backend checks the
embodiment contract against it.

## Wan components for Saros

Use the three complete directories from `Wan2.2-TI2V-5B-Diffusers` in the layout above
or point `paths.wan.vae`, `paths.wan.text_encoder` and `paths.wan.tokenizer` at existing
component directories. If your configuration uses standalone `.pth` weights, supply the
corresponding Diffusers components. Rehearsal does not convert weights automatically.

Preflight and SGLang Diffusion startup use the same `SarosServingAssets` checks for
JSON configuration files and a nonempty tokenizer vocabulary. Preflight leaves weight
tensors unread. Each engine creates a temporary directory under
`$XDG_CACHE_HOME/rehearsal/sglang_diffusion` (default `~/.cache/rehearsal/sglang_diffusion`)
with links to read-only components. Shutdown removes the directory and links.
Every worker node needs access to
the same weights and a writable local cache directory.

Cosmos3, GigaWorld-1 and [custom world models](world-models.md) declare their own asset
requirements. Only Saros requires this set of Wan components.
