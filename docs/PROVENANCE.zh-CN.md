# 代码来源

[English](PROVENANCE.md) | 简体中文

本页记录 Rehearsal 源代码的来源，以及这些来源是如何核查的。第三方组件的署名见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) 和 [NOTICE](../NOTICE)。

## 自有代码

`rehearsal/`、`configs/`、`examples/`、`scripts/`、`tools/` 和 `tests/` 下的所有内容，除下文说明的上游代码外，都是 Cirquar Technologies 自己的代码，以 Apache License 2.0 授权。代码库最初基于 [RLinf](https://github.com/RLinf/RLinf)（Apache-2.0）的一份副本；此后每个文件都与 RLinf 的 main 分支及其 v0.2、v0.3 发布版做过比对，已经没有任何 RLinf 代码留存。rubric 格式和 [RoboDojo toy 协议](../configs/reward_model/protocols/robodojo_toy.yaml)及其示例提示词专为 Rehearsal 编写。特定奖励检查点的协议由使用者另行提供。

BAJIE 的策略变换（`rehearsal/policies/openpi/policies/bajie_policy.py`、`rehearsal/policies/openpi/dataconfig/bajie_dataconfig.py`，以及 `rehearsal/policies/openpi/normalization.py` 中的有界动作解码）是为 Rehearsal 编写的，用来复现 BAJIE π0.5 策略训练时的输入输出变换。没有复制任何代码；`tests/fixtures/openpi/aloha_bajie_mix_transforms.json` 保存了策略训练时的变换在合成数据上的输出，测试就拿这些变换与它比对。

## 包含上游代码的文件

| 文件 | 上游 | 保留的声明 |
| --- | --- | --- |
| `rehearsal/policies/openpi/pi0_compat.py` | [openpi](https://github.com/Physical-Intelligence/openpi)：`PI0Pytorch` 的模块构建部分 | "Portions derived from openpi (Physical Intelligence)"（openpi 没有提供逐文件的声明） |
| `rehearsal/policies/openpi/transformers5_compat.py` | openpi 对 Gemma / PaliGemma / SigLIP 的替换实现和 `PaliGemmaWithExpertModel`，已移植到 Transformers 5；[Transformers](https://github.com/huggingface/transformers) 的模型组件 | Google Inc. 和 HuggingFace Inc. team 的版权声明，以及 openpi 的声明 |
| `rehearsal/world_models/saros/models/wan_video_dit.py` 和 `wan_video_text_encoder.py` | [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) | DiffSynth-Studio 来源声明 |
| `tests/_fakes/sglang_standalone.py` | [SGLang](https://github.com/sgl-project/sglang) 的单进程测试初始化代码 | SGLang Team 版权声明 |

这些文件都保留了上游声明，注明其中包含以 Apache License 2.0 授权的第三方代码，并注明做过修改（Apache-2.0 第 4(b) 和 4(c) 条）。其中的上游部分仍然遵循各自的许可证。

## 世界模型推理和依赖

Rehearsal 自带世界模型后端、公共 Diffusion 运行时和双臂动作变换。Cosmos3 后端包含来自 [NVIDIA cosmos-framework](https://github.com/NVIDIA/cosmos-framework) 的代码，适用 OpenMDW-1.1 许可证。安装脚本从固定提交安装 openpi 和 LeRobot。上游版本和许可证列在 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) 中。

## 核查方式

- 最初的源码核查将纳入版本管理的 Python 文件与上游源码（RLinf、openpi、Transformers、DiffSynth-Studio）做了比对，按归一化后的代码相似度归为三类：未修改的上游代码（A）、派生代码（B）或自有代码（C）。相似度无法判定的文件，通过人工阅读来决定。
- 比对结果就是 `tests/fixtures/license_manifest.json`：列出派生文件及每个文件必须保留的声明，以及自有文件。声明只会增加；删除任何一条都要经过审查。
- `tools/apply_license_headers.py` 根据这份清单写入所有许可证头；缺少许可证头或应保留的声明时，`tests/repo/test_license_headers.py` 会报错。
