# Inference services and GPU placement

English | [简体中文](serving.zh-CN.md)

Training and standalone rollout use the same layout. All overrides below apply to the single [RoboDojo toy example](../examples/robodojo/toy.yaml). Use `bash train.sh --check-config` to inspect the merged YAML. The runtime verifies physical groups after Ray reserves devices.

## Inference paths

Ray handles allocation, lifecycle, phase barriers and weight sync. Policies connect directly to the assigned services. Both clients use [InferenceClient](../rehearsal/serving/client.py) and reuse connections within their own event loops.

| Target | Request | Execution |
| --- | --- | --- |
| World model (WM) | Binary `POST /v1/world_model/step`, coalesced by embodiment within one event-loop turn | The host batches across policies. Built-in backends dispatch branches individually through SGLang Diffusion's `AsyncSchedulerClient` |
| Reward model (RM) | Native SGLang SRT `POST /generate` with lossless PNG images | SRT batches requests. The scorer retains prompt checks, next-token probabilities and text generation |
| Local scorer | In-process call | No SRT service required |

The generic Diffusion sampling API in SGLang 0.5.22 lacks the custom controls, geometry and branch memory these backends use. The WM [binary format](../rehearsal/serving/wire.py) describes shapes, types and structure in a versioned header followed by raw arrays. Plugin contexts support string-keyed dictionaries, lists, tuples, JSON scalars, numeric NumPy arrays and dense tensors. Keep arbitrary Python objects out of contexts. Use a trusted private network. A per-launch bearer token authenticates WM traffic over unencrypted HTTP.

The caller associates each reply with its request, branch, chunk and rollout seed. The built-in engines retain their model seed plus chunk index. Policies keep unfinished reward windows locally. An exact match between the next history and a suffix of the predictions allows a reply to encode only the history length. The client rebuilds private copies. Custom history is transmitted in full. New metadata replaces old metadata, so a GigaWorld branch can drop consumed frames and carry its own updated memory.

## WM controls

All keys below live under `rollout.services.world_model`.

| Key | Default | Meaning |
| --- | --- | --- |
| `routing` | `least_in_flight` | Minimize projected load after assigning the batch. `power_of_two` compares two candidates and `round_robin` rotates among eligible engines |
| `max_in_flight` | `null` | Outstanding branches per policy. The automatic value sums reachable engine capacities divided by their respective policy counts, then rounds up |
| `request_timeout_s` | 1800 | Branch deadline including queueing and codecs. Failed POSTs are never replayed automatically |
| `max_bytes` | 268435456 | In-flight request byte budget per client and per WM host. Split oversized batches, fail if one branch exceeds the limit |
| `max_response_bytes` | 536870912 | Maximum bytes per reply |
| `max_batch`, `max_delay_ms`, `max_concurrency` | 8, 10, 2 | Server batch limit, wait in milliseconds and concurrent executions |

### Shared WM pool

Every policy can use all WM engines on its node, including engines on other GPUs. [Placement](architecture.md#processes-and-gpus) also covers nodes with only one role. A busy node cannot send work outside its route. A DP engine is a single destination with `W = replicas × world_model.inference_micro_batch_size` branches per wave and room for `2 × W` outstanding branches.

1. Each policy batches branches of the same embodiment. For `N` ready branches it makes `min(N, max(ceil(N / M), F))` evenly sized batches. `M` is the smallest of the policy's branch budget and the reachable engines' micro-batch sizes and capacities. `F` is the rounded-up sum of `1 / consumer_count` across those engines. The policy splits oversized bodies again before requesting capacity.
2. A [scheduler](../rehearsal/serving/wm_scheduler.py) in the driver reserves branches and request bytes for each final POST. Only compatible engines with space for the whole batch qualify. If a local candidate still has space in its first wave, selection stays local. The default score is `(reserved + executing + incoming branches) / W`. Equal scores favor local engines and rotate among ties. If none fit, the scheduler queues the metadata and considers other work.
3. The policy sends the binary body directly to the selected engine. After decoding, the WM claims the reservation before inference and releases it after local work finishes. Cancellation or expiry can reclaim an unclaimed grant. A policy timeout leaves claimed work charged until the WM finishes. A phase drains before offload.

The [router](../rehearsal/serving/wm_router.py) handles `reserve`, `claim`, `finish` and `cancel` as authenticated JSON requests under `/v1/wm-router/` on a private driver port. The three normal control calls add latency. Waiting requests use separate connections so that cancellations can proceed. Only metadata crosses this port. Video, actions and results stay between policy and WM. Reward traffic goes directly to the scorer.

## GPU groups

1. The default `rollout.placement.reward_mode=colocate` lets SRT share rollout devices. For `dedicated`, specify `reward_slots` in **the full reservation sorted by node and device**. Dedicated controllers stay resident and their devices are unavailable to trainers or rollout workers. Local scorers and external URLs cannot use dedicated slots. Replay training skips inference pools.
2. With training colocated, map trainers to the remaining slots. With separate training, set aside the trainer slots first. The remaining rollout devices **start at zero again** for `policy` and `world_model`. CUDA IPC requires a trainer on each policy GPU.
3. Each node's WM device count must be divisible by `world_model_gpus_per_engine` (default 1). Every GPU holds a full replica. A custom backend must declare `supports_data_parallelism = True` and provide a `DiffusionSpec` accepting `gpu` and `dp_size`. RM groups use `reward_model.server.gpus_per_server` GPUs each and matching SRT `pp_size`.

On eight GPUs the following layout reserves two one-GPU reward servers. Six trainers reuse two policy devices and four WM devices in two DP2 engines.

```bash
bash train.sh --check-config actor.ranks=6 rollout.colocated=true \
  rollout.placement.reward_mode=dedicated 'rollout.placement.reward_slots=[6,7]' \
  'rollout.placement.policy=[0,1]' 'rollout.placement.world_model=[2,3,4,5]' \
  rollout.placement.world_model_gpus_per_engine=2
```

For four nodes with eight GPUs each, the device positions below are per node.

| Policy | WM | Dedicated RM | Total engines | Trainer GPUs |
| --- | --- | --- | --- | ---: |
| 0–1 | 2–7 | Shared | 12 × DP2 or 4 × DP6 | 32 |
| 0–1 | 2–6 | 7 | 20 × DP1 | 28 |
| 0–1 | 2–5 | 6–7 | 8 × DP2 | 24 |

## Verification

- Inspect `deployment.json` under the run directory. A successful run replaces `ready` with `finished`. Match nodes, devices, PIDs and ports to roles and check `completed_branches` per replica. GPU memory is an NVML snapshot and may be unavailable.
- Check `perf/rollout/wm_router/` for `requests`, `branches`, `queued_count` and `cancelled`. Compare `queue_wait_time` and `queue_wait_max` on the driver with `reserve_time` on policies (includes queueing) and `admission_time`, `claim_time` and `finish_time` on WM hosts. These timings overlap.
- Inspect `perf/rollout/wm_http/` for requests, branches, payload and cross-node bytes, codec time and `branch_p95_time`. Percentiles are per policy and the slowest is reported. Engine timings and actual batch sizes are under `perf/rollout/world_model/`.
- Run `python -m tools.benchmark_wm_http --scenario all --policy all` to compare fixed assignments, independent clients and the shared scheduler under uniform demand, skew, early finishes and a slow engine. Use `--clients 2 --engines 6 --branches 16 --micro-batch 4` for a split layout. This CPU check uses loopback and synthetic delays. For training performance, compare full updates on identical hardware with fixed checkpoints, inputs, seeds, denoising steps and batch sizes.
- Each simulated host can execute `W` branches concurrently. `per_host_waited_branches` counts admitted branches that waited for an execution slot. Compare it with `per_host_branches`, `per_host_last_finish_s` and total elapsed time. Equal branch counts over a run can hide short queues on individual engines.
- Multi-embodiment runs require matching [joint checkpoints and model contracts](world-models.md). Verify each embodiment separately and interleaved before a joint update.
