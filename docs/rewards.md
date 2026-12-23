# Rewards

English | [简体中文](rewards.zh-CN.md)

Choose a frozen scorer with `reward_model.type`. The built-in `sparse` and
`rubric` plugins use SGLang SRT. A [custom plugin](#custom-reward-plugins)
can score locally or request the same SRT runtime. Each run selects one
reward plugin independently of the world model.

| | Sparse | Rubric |
| --- | --- | --- |
| `reward_model.type` | `sparse` | `rubric` |
| Class | `SparseRewardModel` (`rehearsal/rewards/sparse.py`) | `WindowRubricRewardModel` subclasses (`rehearsal/rewards/window_rubric.py`): `RoboCasaRubricRewardModel`, `RoboDojoRubricRewardModel`, `AlohaRealWorldRubricRewardModel`, `BAJIERubricRewardModel`, `UnitreeRubricRewardModel` |
| Scores | Every generated frame (or the last), independently: a success probability read from two answer tokens | A window of consecutive observations, judged once against the window's rubric by a generated answer |
| Reward | 0/1 or the probability on the chunk's last step; a success can end the episode | A rubric score on the last step of the chunk that completes the window |
| Starts | Any, including `offline_data.sampling: uniform_anchors` | Reward windows only (`offline_data.sampling: windows`) |
| Config group | `configs/reward_model/sparse.yaml` | `configs/reward_model/rubric.yaml` |

## Protocol files

The [RoboDojo toy run](../examples/robodojo/toy.yaml) selects the
`robodojo_toy` group. It extends `robodojo_rubric` and selects the
[only bundled protocol](../configs/reward_model/protocols/robodojo_toy.yaml).
This teaching example uses three views per observation, a 40-observation
window and one JSON rating. The model returns `{"rating": 1}` for partial
progress. Ratings 0, 1 and 2 give rewards 0, 0.5 and 1. No reasoning block
is expected. A checkpoint trained to return per-criterion scores may give
invalid answers with this prompt.

For any other built-in group, keep the checkpoint's protocol YAML outside
the repository and set `reward_model.protocol` explicitly. For example,
check the configuration with

```bash
bash train.sh --check-config reward_model=robodojo_rubric reward_model.protocol=/your/path/my_rubric.yaml
```

`--check-config` checks the composed settings. Before training, supply the
matching checkpoint, prompt, image settings and answer format. The YAML
`type` must match `reward_model.type`. If the rubric file declares
`protocol.name`, it must match the YAML filename without its extension
(`my_rubric` above, `robodojo_toy` for the toy). In an Aloha + BAJIE run,
set `embodiments.realworld.reward_model.protocol` and
`embodiments.bajie.reward_model.protocol` separately. Keep the checkpoint
path, success threshold, reward mode and soft weight in the run config.

### Shared sections

Both kinds share the `prompt` and `images` sections (`rehearsal/rewards/protocol.py`).

| Key | Default | Meaning |
| --- | --- | --- |
| `prompt.system`, `prompt.user` | no system turn | `str.format` templates; write literal braces as `{{ }}` |
| `prompt.images` | `after_text` | Images after the user text, or `before_text` |
| `prompt.observation_prefix`, `prompt.observation_suffix` | empty | Text around each observation's images; may use only `{index}` |
| `prompt.chat_template_kwargs` | `{}` | Passed to the checkpoint's chat template, for example `enable_thinking` |
| `prompt.generation_prompt` | not checked | When set, the rendered chat must end with it, so a changed chat template is caught |
| `images.cameras` | required | Camera names and order. The embodiment must supply these views and the world model must generate them. |
| `images.layout` | `side_by_side` | The views of one observation side by side in one image, or one image per view (`separate`) |
| `images.size`, `images.resize` | no resize, `bilinear` | Resize every view to `[height, width]` first (`bilinear` or `bicubic`) |
| `images.cell` | none | Centre each resized view in a black cell of `[height, width]` |
| `images.swap_red_blue` | `false` | For a model trained on BGR images; only the reward model's copy changes |
| `images.processor_kwargs` | `{}` | Arguments of the checkpoint's processor, for example pixel bounds `min_pixels` and `max_pixels` |
| `images.fit` | `processor` | Who fits images to the model's patch grid: the server's `processor`, or `qwen_vl_utils`, which prefits them as the Qwen-VL SFT data loader does so the server does not resize again |

## Sparse rewards

Set `type: sparse`. Write one `prompt.user` template with only the
`{instruction}` field and omit the system turn. Set `answer.format` to
`token_choice`, `answer.score` to `softmax` and `answer.tokens.negative` and
`answer.tokens.positive` to distinct single-token strings for the checkpoint.
Choose `frames: all` or `frames: last`. Use `aggregation.chunk: max` and
set the boolean `aggregation.terminate_on_success`.

Each scored frame is one request: the frame's protocol cameras and the instruction, without
history, actions or states. The server returns the log-probabilities of the two answer
tokens, and a two-way softmax gives P(success). A chunk succeeds when a scored frame
reaches `reward_model.success_threshold` (default 0.5). `reward_model.reward` decides what
the chunk's last step receives: `binary` writes 0 or 1, `probability` writes the best
frame's probability. With `terminate_on_success`, a successful chunk ends the branch.

## Rubric rewards

All built-in rubric scorers use the protocol's camera images as their only observations.
The task instruction, subtask goal and rubric tell the model what to judge. The window
and prompt omit robot states, policy actions and gripper measurements.

### Windows and rubrics

A rubric reward judges reward windows: spans of a recorded episode whose first frame is
also where an imagined rollout starts. The windows file (`offline_data.windows_path`) lists
them, each naming its rubric and goal; the rubric file (`reward_model.rubrics_path`) holds
one rubric per subtask stage, with hard and soft criteria and score anchors. Both formats
are described in [data.md](data.md). A rubric reward therefore needs
`offline_data.sampling: windows`.

Before workers start, Rehearsal checks the file formats, window length and any
declared protocol name. Use matching windows, rubrics and prompts from the same
export. These checks cannot detect changes to the text of a template or prompt.

### How a window is scored

A window starts at the branch's recorded anchor observation and continues through the
observations the world model generates for that branch. The protocol's
`window.observations` must match both `env.train.max_steps_per_rollout_epoch` and
`env.train.max_imagined_chunks_per_episode × world_model.target_length`.
The launcher checks both before starting workers. A 40-observation window with
20-step chunks requires exactly two chunks. The first is recorded with a pending
verdict and the second completes the window. The window then is
rendered with the protocol's prompt, judged by greedy generation, parsed strictly and turned
into a reward on the last step of that chunk. The window travels with the branch in its
context, so branches never share history. The reward does not end the episode.

Training ignores a branch if the answer fails to parse, hits `max_new_tokens`
or the branch ends before its window receives a verdict. The run log keeps
the text of invalid answers. Valid branches remain available to the selected
[advantage function](algorithms.md#custom-algorithm-functions), even when
only one survives in a group. The built-in GRPO estimator drops groups with
fewer than two valid branches.

### Rubric protocol keys

See the [RoboDojo toy protocol](../configs/reward_model/protocols/robodojo_toy.yaml) for a complete `rating` example.

| Key | Meaning |
| --- | --- |
| `prompt.rubric_fields` | Rubric fields shown in `{rubric}` |
| `window.observations` | Observations per window |
| `answer.kinds` | Criterion kinds and their score domains, for example `{hard: [0, 1], soft: [0, 1, 2]}` |
| `answer.format` | `vectors` (criterion order, activation mask and score vector), `items` (one entry per criterion, plus `answer.item_fields`) or `rating` (one overall rating, with `answer.rating: {min, max}`) |
| `answer.prefix` | The part of the answer the prompt already holds |
| `answer.reasoning` | `style`: `none`, `free` (one think block) or `criterion_blocks` (one block per criterion, in rubric order, with `fields` and an optional `decision` line) |
| `answer.require_active_linked_hard` | An active soft criterion needs an active linked hard one |
| `aggregation.method` | How criterion scores become a reward (below) |
| `aggregation.weights` | One weight per criterion kind; `soft_weight` takes `reward_model.soft_weight` |

The templates accept `{instruction}`, `{rubric}`, `{window_length}`, `{last_index}`,
`{answer_schema}`, `{subtask}` and `{goal}`. The renderer derives `{answer_schema}` from
`answer` and the rubric so the prompt and parser agree. Unknown fields fail validation
at startup.

A `rating` answer contains only an integer in the configured range under the key
`rating`. With `vectors` or `items`, list the criteria in rubric order. An inactive
criterion's score must be null, an active score must lie in its kind's domain, and the
reasoning blocks must agree with the final JSON.

### Aggregation, soft weight and normalization

| `aggregation.method` | Reward |
| --- | --- |
| `weighted_sum` | Sum over active criteria of kind weight × score, unnormalized |
| `normalized_mean` | Each kind's mean active score divided by its best score, averaged with the kind weights; in [0, 1] |
| `weighted_mean` | Sum of each active criterion's own `weight` × score / best, over the positive weights; a negative weight marks a pitfall |
| `rating` | (rating − min) / (max − min) |

`reward_model.soft_weight` (default 0.5 in `rubric.yaml`)
scales the soft criteria. `reward_model.normalize_reward: true` divides each window's
reward by its rubric's full-marks reward, so every window scores in [0, 1]; it is allowed
only with `weighted_sum` and `normalized_mean`, whose full marks are the highest reward.
This can align the scores with the critic's value range.

For `rating`, the highest rating gives full marks. For per-criterion scores, every
criterion must be active at its highest score anchor. Rubric reward models report this per branch (`FULL_MARKS` in
`rehearsal/core/reward.py`), and the `retire_full` sampler reads it to retire starts whose
groups already score full marks ([architecture.md](architecture.md#starts-and-samplers)).

## The SGLang server

```text
Policy worker                                    Reward server
  SparseRewardModel / WindowRubricRewardModel        launch(SRTLaunchSpec)
    ScoringModel                                    sglang.launch_server (SRT)
      SglangRewardExecutor
        InferenceClient      ── HTTP + JSON ─────► /generate
```

- The [server group](#server-groups) host calls the same
  `rehearsal.serving.sglang.launcher.launch` as a managed Diffusion engine.
  Its SRT launch spec starts the server with
  `python -I rehearsal/rewards/sglang/server.py <arguments>`. The launcher delegates to
  `sglang.launch_server` and waits for `/health_generate`. A colocated host then releases
  memory before other models load. A dedicated host keeps SRT resident.
  Each managed server has a process group and logs under `<log_path>/rollout_workers/`.
- Sparse and rubric scoring share `ScoringModel` (`rehearsal/rewards/scoring.py`) and
  `SglangRewardExecutor` (`rehearsal/rewards/sglang/executor.py`). The policy worker
  renders the protocol's messages with the checkpoint processor and chat template, then
  sends the text and PNG data URLs to `/generate`. Before the first batch, each executor
  compares its prompt tokens for one chat with those from **every** assigned URL.
  Any mismatch stops scoring.
- Every request decodes greedily. Sparse scoring reads the two answer tokens'
  log-probabilities, and its server runs the LM head in FP32 (`--enable-fp32-lm-head`) so
  the two-token softmax is not quantized.
- A failed, timed-out or malformed response raises an error. The client never imputes
  a missing reward or automatically repeats a POST.

### HTTP requests

Reward and world model clients share the asynchronous
[`InferenceClient`](../rehearsal/serving/client.py). Rewards use SRT's native
`/generate` with JSON. The world model uses Rehearsal's binary
`/v1/world_model/step` endpoint, which calls the model in its worker.

The scorer exposes synchronous methods to plugins. Each SRT client owns one
event loop and an `aiohttp` connection pool. Scoring threads can submit concurrently.
The client sends each micro-batch to one assigned URL, issues its individual
requests concurrently and returns answers in input order. Successive micro-batches
rotate across the assigned URLs. Health checks and memory operations always
target a specific server.

`inference_micro_batch_size` also caps concurrent requests **per scoring client**
across batches. The shared transport limits the total encoded request bodies
in flight to 256 MiB per SRT client and each response to 512 MiB.
`server.options.timeout_seconds` covers admission and HTTP exchange for each
request. A failed request cancels unfinished siblings on the client and releases
their local reservations. Work already accepted by SRT may still finish.

The `perf/rollout/reward/http/` metrics include `queue_wait_time`, `http_time`,
`sent_bytes` and `received_bytes`. Durations are seconds summed over requests.
Concurrent calls can add up to more than elapsed wall time. The parent
`perf/rollout/reward/` group reports `encode_time`, `server_time` and `decode_time`
for preparation, waiting for whole micro-batches and parsing JSON.

### Reward model keys

The built-in `reward_model` sections use the defaults of `configs/reward_model/sparse.yaml`
and `rubric.yaml` (see also [configuration.md](configuration.md)):

| Key | Sparse default | Rubric default | Meaning |
| --- | --- | --- | --- |
| `model.path` | | | Local checkpoint directory; the server also loads the processor (tokenizer, chat template) from it |
| `protocol` | | | Protocol name or path |
| `inference_micro_batch_size` | 20 | 4 | Requests sent to a server at once; also its `--max-running-requests` |
| `max_length` | 2048 | 32768 | Context length; the KV pool holds `inference_micro_batch_size × max_length` tokens |
| `success_threshold` | 0.5 | | Sparse only |
| `reward` | `binary` | | Sparse only: `binary` or `probability` |
| `rubrics_path` | | | Rubric only |
| `soft_weight` | | 0.5 | Rubric only |
| `normalize_reward` | | `false` | Rubric only |
| `max_new_tokens` | | 2048 | Rubric only; must be below `max_length` |
| `server.urls` | `null` | `null` | Running servers to use instead of launching any |
| `server.gpus_per_server` | 1 | 1 | GPUs one launched server spans; must equal `server.options.engine_args.pp_size` |
| `server.options.chunked_prefill_size` | 8192 | 8192 | Prefill chunk length |
| `server.options.cuda_graph` | `false` | `true` | Capture decode CUDA graphs (prefill always runs eagerly) |
| `server.options.release_weights` | `false` | `false` | Also release the weights outside the reward phase |
| `server.options.timeout_seconds` | 900 | 900 | Startup, memory release and resume, and each request |
| `server.options.engine_args` | `dtype: bfloat16`, `random_seed: 42` | same | Further `sglang.launch_server` arguments, for example for the architecture |

A key of the other kind, or an unknown key, is an error. `server.options` must set exactly
the five keys above; the config groups set all of them, and a recipe overrides only what it
changes.

The launch derives the remaining server arguments from the section (`server_arguments` in
`rehearsal/rewards/sglang/serve.py`): tensor parallel size 1, the context length, the
running requests and the KV pool size above, no radix cache, the memory saver, the
protocol's processor arguments and images per prompt, and OpenAI sampling defaults (so
`generation_config.json` never changes unset sampling parameters). `engine_args` cannot set
any of these (`DERIVED_ARGUMENTS` in `rehearsal/rewards/sglang/config.py`); a switch is given
as `true`. The dtype and the random seed are ordinary `engine_args`. Use snake_case
names such as `pp_size`. Set `server.gpus_per_server` to the same integer for a
managed server. The launcher converts these names into CLI flags once.

### Memory

Between reward phases a server that shares its GPU releases its KV cache and CUDA graphs;
the frozen weights stay on the GPU. With `release_weights: true` the weights are released
too, and the server keeps a CPU copy to restore them (`--enable-weights-cpu-backup`).
Release and resume are then much slower, but the trainer gets the whole GPU. The toy enables this option.

### Server groups

**Shared GPUs.** The default is `rollout.placement.reward_mode=colocate` with
`rollout.placement.reward_slots=null`.
For each node, the manager collects the distinct GPUs in the policy and world model
pools and sorts them by device ID. With `server.gpus_per_server=k`, the count on each
node must be a multiple of `k`. A worker on the first GPU of each group starts one
server with `k` pipeline stages. A GPU shared by both pools counts once.

Only the host worker owns the engine handle and controls memory. It can be
a policy or a world-model worker. The manager routes clients to their own
GPU group first, then to the same node, then to another node. Scorers receive
read-only URLs and rotate micro-batches across their assigned endpoints.
When a phase changes, workers finish outstanding requests before the host
releases the service. A failed release stops the transition.

**Dedicated GPUs.** Set `rollout.placement.reward_mode=dedicated` and supply
`rollout.placement.reward_slots` as a nonempty list of distinct zero-based slot
numbers in the complete Ray reservation, sorted by node and device. Rehearsal
reserves those slots first and excludes them from the trainer, policy and world
model pools. Policy and world model indices refer to the remaining rollout
slots. Each node's reward GPU count must be divisible by `server.gpus_per_server`.

For instance, to reserve the last two GPUs in an eight-slot allocation for
two one-GPU SRT servers, set `rollout.placement.reward_slots=[6,7]`. That leaves
six GPUs for the other roles. Check that any explicit trainer rank count,
rollout worker count and batch sizes fit the smaller pool.

Each dedicated `RewardController` launches one SRT service, checks its health
when the reward phase wakes and stops it at shutdown. Dedicated services stay
resident through training. `release_weights` affects phase transitions only
on shared GPUs. A scorer rotates across servers on its node, using the full
pool if the node has none. Dedicated slots require managed SRT. Local plugins
and external URLs use the default placement settings.

### External servers

`server.urls` makes the run use servers that are already running, for example on other
machines, instead of launching its own. Successive micro-batches go to the listed servers in
turn, and the run does not manage their memory. Use the same reward settings for the [server](running.md#a-reward-server-by-hand)
and the training job. To inspect an override for a local endpoint before
training, run the following command.

```bash
bash train.sh --check-config 'reward_model.server.urls=[http://127.0.0.1:8000]'
```

`server.gpus_per_server` must stay 1 with `server.urls`.

### Runtime requirements

The server compiles SGLang kernels on first use and needs a CUDA 13 `nvcc` and `ninja` on
`PATH`, which `scripts/runtime_env.sh` puts there. The server uses its assigned GPUs and inherits the
worker's toolkit and cache settings. The launcher removes Ray and distributed variables
and the Diffusion plugin setting (`SGLANG_EXTERNAL_MODEL_PACKAGE`), and disables
Hugging Face downloads. See [install.md](install.md) and
[troubleshooting.md](troubleshooting.md).

## Several embodiments in one run

A [mixed run](configuration.md#several-embodiments-in-one-run) selects the
same `reward_model.type` for each embodiment. Each worker builds a scorer from
each embodiment's normalized configuration and batches only that embodiment's
chunks together. Local plugins can use different settings per embodiment.

When the plugin requests SRT, all embodiments share a checkpoint, server
settings, request limits, processor arguments and output head precision.
The server accepts the maximum number of images across the protocols.
Each scorer can use a different protocol, rubric, threshold or window.
The checkpoint must support every protocol used.

## Batching and phases

The rollout's reward service batches chunk requests (`rollout.services.reward`) before the
reward model splits them into micro-batches of `inference_micro_batch_size`. Its
`max_concurrency: 2` (used in the toy) keeps the next batch's images encoding while the
server scores the current one. With `rollout.phases: [[policy, world_model], [reward]]`,
requests wait during generation and are scored together in the reward phase; see
[architecture.md](architecture.md#taking-turns-on-a-gpu). The reward model's own batch
metrics (`WorldRewardOutput.metrics`) are logged as `rollout/reward/<key>`: keys ending in
`_count` summed over the step, the rest averaged over the scored chunks.

## Adding a reward model

**Another checkpoint of a supported kind.** Write a protocol file with the prompt, image
preparation and answer format the model was trained on, and point `reward_model.protocol`
and `reward_model.model.path` at it. Any multimodal checkpoint that SGLang supports and
whose processor has a chat template works without code. Pass architecture-specific server
arguments through `server.options.engine_args`.

**A rubric reward for a new embodiment.** Subclass `WindowRubricRewardModel`, set
`cameras` to the available camera names and implement `_load_rubrics(path)`. The base class
collects the protocol's views and builds the prompt. Return the class from the embodiment's
`rubric_reward_class()` and check windows and rubrics in `validate_rubric_reward(cfg)`
using the shared checks in `rehearsal/rewards/rubric_files.py`.

## Custom reward plugins

Put the following code in `my_reward.py` on the Python import path of the
driver and workers. The backend implements `RewardBackend` by providing three
methods. Each receives the full configuration of one embodiment. This example
penalizes the mean square action at each step. The output has shape
`[batch, steps]`.

```python
from rehearsal.core.reward import BaseRewardModel, RewardSpec, WorldRewardOutput


class ActionCost(BaseRewardModel):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def score(self, request):
        cost = request.actions.float().square().mean(dim=-1)
        return WorldRewardOutput(rewards=-self.scale * cost)


class ActionCostBackend:
    def normalize(self, cfg):
        if cfg.reward_model.scale < 0:
            raise ValueError("scale must be nonnegative")

    def spec(self, cfg):
        return RewardSpec()

    def build(self, cfg, *, urls):
        return ActionCost(cfg.reward_model.scale)
```

Use the `reward_model=custom` group to start with a clean reward section.
This CPU check composes the toy configuration and calls the actual factory without
loading model checkpoints, launching SRT or starting training.

```python
import torch
from rehearsal.core.reward import RewardModelRequest
from rehearsal.embodiment_config import EmbodimentConfigs, resolve_config
from rehearsal.examples import compose_example
from rehearsal.rewards import build_reward_model
from rehearsal.rewards.config import normalize_reward_model_cfg

raw = compose_example("robodojo/toy", [
    "reward_model=custom",
    "reward_model.type=my_reward:ActionCostBackend",
    "+reward_model.scale=0.25",
])
cfg = EmbodimentConfigs(resolve_config(raw))["robodojo"]
normalize_reward_model_cfg(cfg)
model = build_reward_model(cfg, urls=())
try:
    request = RewardModelRequest(
        {}, [], torch.ones(2, 3, cfg.actor.model.action_dim), embodiment="robodojo"
    )
    torch.testing.assert_close(model.score(request).rewards, torch.full((2, 3), -0.25))
finally:
    model.close()
```

To use the plugin during training, install it on each node and apply the
same group and field overrides. The policy and world model still need their assets.

- `normalize(cfg)` validates the plugin's fields and assets. Use the
  `reward_model` section for your own settings. In a mixed run, Rehearsal merges
  the shared defaults with each embodiment's settings before normalization.
  After validation, `embodiments.<name>.reward_model` contains the complete
  normalized section for that embodiment. Workers read this section directly.
  Keys the plugin removed or renamed stay removed.
- `spec(cfg)` declares the inputs the scorer consumes. For example,
  `RewardSpec(cameras=("head", "right_wrist"), needs_native_states=True)`
  requires those two views and the world model's predicted states. Validation
  checks both before any workers start. The default `full_marks="absent"` means
  the scorer omits `WorldRewardOutput.aux[FULL_MARKS]`. Use `"reported"` for
  per-branch verdicts or `"maximum"` if full marks guarantee the highest reward.
  The `retire_full` sampler requires `"maximum"`.
- `build(cfg, *, urls)` receives a tuple of read-only endpoints. A local
  plugin receives `()`. Its scorer can implement `request_metadata` for
  cross-chunk state, `offload` and `reload` for local GPU use, and `close`
  to release its own resources. The rollout service handles batching and
  both immediate and deferred scoring.

Local scorers start ready. Deferred scoring offloads them before the policy
loads. Before the client's first `reload()`, the host wakes a colocated
server or checks a dedicated server's health. An initial evaluation can therefore sleep all roles without
offloading an inactive client.

For a mixed run, the normalized settings live in
`embodiments.<name>.reward_model`. At scoring time, `request.embodiment` carries
the route separately from plugin metadata. If a WM supplies its own
`rewards`, the rollout uses those scores and skips the scorer for that chunk.

`request_metadata` runs as each chunk arrives, even when scoring waits for a
later phase. Store cross-chunk state in `output.next_contexts`. For each
metadata field, return a list, tuple or tensor with one entry per scored
branch in `scoring_indices` order. The scorer receives sequences as lists.
The service can regroup rows from different calls when their keys match
and each corresponding tensor has the same device, dtype and shape after
the batch axis. An omitted optional field and a field with a value stay in
separate scoring batches.

### Custom SRT scorers

Call `normalize_srt_cfg(cfg, keys={"my_option"})` from
`rehearsal.rewards.config` in your plugin's `normalize` method. Supply the
shared `model`, `server`, `inference_micro_batch_size` and `max_length` fields
above, and list your extra keys in `keys`. Return
`RewardSpec(srt=SRTSpec(images_per_prompt=1, processor_kwargs={}, fp32_lm_head=False))`
from `spec`. Set `images_per_prompt=0` for text only. In `build`, use
`with_server_urls(cfg, urls)` from the same config module to construct the
scorer's private section. A `ScoringModel` subclass can reuse prompt checks,
generation, token scores and timing through `SglangRewardExecutor`.
See [the custom SRT test](../tests/reward/test_reward_backends.py)
for a working text scorer. The standalone SRT command also uses the
plugin's specification. Local plugins have no server to launch.
