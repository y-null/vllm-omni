# MiniCPM-o 4.5 duplex 优化项总账

静态盘点，截至 2026-12-11。**所有端到端 RTF 数字均来自 NVIDIA L20X**，昇腾
910B1 上尚无端到端实测（见文末「平台状态」）。

## 一、分支与提交的真实构成

`perf/minicpmo-duplex-034-rtf` 分支相对 `ccb8246ef` 有 20 个提交、59 文件、
3887 行改动，但**不是从 `ccb8246ef` 直接开始**：

```text
ccb8246ef  (0.34 基线)
   └─ 6 个前置提交 ── 3ab2b9e9b   ← 分支真实起点，此时已有 52 文件 / 3049 行
        └─ 14 个后续提交 ── HEAD   ← 新增 7 文件 / 838 行
```

前置的 6 个（早期会话产出，已在分支里）：

| 提交 | 内容 |
| --- | --- |
| `a3905dc4f` | backport #11889 Code2Wav/Talker 并发缩减 |
| `e816619c3` | backport #10814 跳过未用 llm2tts latent D2H 拷贝 |
| `d367cfb98` | HiFT 上采样 TF32 opt-in |
| `a5be77f34` | duplex 相机 JPEG 直解 RGB |
| `3ab2b9e9b` | 允许 launch-bound stage 提高 auto batch ceiling |
| `4e79a916a` | C1/C8 duplex RTF A/B runner |

后续 14 个以 bench 脚本、文档、负优化撤回为主，代码改动只有 Talker 图宽度复用
（`e0464dd8e`）和 batch ceiling 回默认（`3da6f393c`）。

**这意味着 C1=0.148 / C8=0.236 不能归功于最后几轮的工作**，那 6 个前置提交是主要
贡献者。

## 二、代码改动清单

### 已采纳（在分支上）

| 项 | 类型 | 实测 | 平台 |
| --- | --- | --- | --- |
| JPEG 直解 RGB 缓冲 | 减少工作量 | 640x480 −15.6%、1280x720 −21.4% | L20X |
| Talker 图宽度按 2 的幂分桶复用 | 减少捕获 | rows 9–16 各 `captures=1`，27–191 ms/次捕获 | L20X |
| Code2Wav/Talker 并发缩减（#11889 backport） | 内存 | — | L20X |
| 跳过未用 llm2tts latent D2H（#10814 backport） | 减少拷贝 | — | L20X |

### 已撤回（实测无收益或有害）

| 项 | 实测 | 撤回原因 |
| --- | --- | --- |
| CFM 步数 5→3 | C8 0.337→0.236，C1 不变，WER 0.0286 | **用户要求不动 CFM**，已 revert（两个分支均恢复默认 5 步） |
| Talker K=8（默认 16） | C8 0.619→0.677，eager 64→200+ | 负优化 |
| `generation_auto_batch_ceiling=8` | chat C8 1.209→1.639 | 负优化 |
| HiFT 上采样 TF32 | 7.5711→7.5424 ms（−0.38%，噪声） | 无收益 |
| device 端 `turn_end_drain` | C8 0.6185→0.6165（噪声） | 无收益；`ends_turn` 无法安全离机 |
| 主机线程 `cpu_isolation` | C1/C8 与无隔离差 3 位小数内 | 空闲机上无收益 |

## 三、昇腾 910B1 候选（四项，全部实测，均未采纳）

在一台 910B1（65 GB HBM，CANN 25.5，vLLM 0.34.0，8 设备）上实测，详见
`docs/design/minicpm_o45_npu_candidate_measurements.md`。

| 项 | 实测 | 裁决 |
| --- | --- | --- |
| Cube 缩放（device `interpolate`） | 算术 0.11–0.16 ms，传输 1.9–4.2 ms，每 slice 净省 3.9–8.6 ms；批量反而 0.55–0.70× | 拒绝：传输吃掉收益 |
| Thinker prefill W8A8 | 18 层每步省 0.948 ms = C1 的 0.2% | 拒绝：低于噪声 |
| Whisper 分页 KV | 组件 32.55→6.68 ms，但历史实测 0/242 embedding 逐位一致 | 阻塞：正确性 |
| SigLIP 单帧分组 QKV | 0.31 ms/帧（1.3%），需 FP32 bias 副本 | 拒绝：收益不抵风险 |

**重要教训**：Cube 缩放最初报「每帧省 21–35 ms」是错的——那次数只计了设备算术，
没算数据搬运。按阶段拆开后真实净收益只有 3.9–8.6 ms/slice。

## 四、真正影响 RTF 的两件事（均为 L20X 实测）

| 措施 | C1 | C8 |
| --- | ---: | ---: |
| 三 stage 同卡（仓库默认布局） | 0.2510 | 0.6185 |
| 每 stage 独占一卡（`minicpmo_4_5_3gpu.yaml`） | 0.1001 | 0.3783 |

三 stage 同卡时三种不同算子形状互相挤占 SM。分卡后 RTF 约减半。

**这是唯一被证实能让 duplex C8 从 0.62 进入 0.5 以内的杠杆。**

## 五、平台状态（重要）

### L20X（NVIDIA，`y00514534-gpu`）

上表所有端到端数字出自这里，**3 卡**（stage0/1/2 各一卡），CFM 默认 5 步。

### 910B1（昇腾，`yangnanxin`）

- 环境已就绪：容器 `ynx_omni034_bench`（`quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler`），
  挂载 `/models/MiniCPM-o-4_5`，分支 `bench034`（= 本 0.34 分支），vllm 0.34.0，8 NPU 可见
- 预约方式已打通：`npu run --gpus N` → 设 `ASCEND_RT_VISIBLE_DEVICES` → 传入容器
- **仓库 NPU 默认布局是三 stage 同卡**（`minicpmo_4_5.yaml` 的 npu 段自注释为
  "single-card co-location budget"）

### 昇腾侧的官方基准与布局

评测口径不是自制的，仓库里已有：`tests/dfx/perf/tests/test_minicpmo_4_5_omni_duplex_eval.json`，
mark 为 `npu: A3 / num_cards: 2`，C1 取 15 条、C8 取 120 条，`duplex_eval_split: PR_correction`、
`duplex_eval_mix: question`，数据集 `omni-duplex-eval`。

该 test 的 server `update` 给出同卡三 stage 的**正确显存切分**：

| 键 | 值 |
| --- | --- |
| `duplex_session.max_sessions` | 8 |
| `platforms.npu.stages.2.num_replicas` | 2 |
| `platforms.npu.stages.2.devices` | `"0,0"` |
| `platforms.npu.stages.2.gpu_memory_utilization` | **0.11** |

主 yaml 的 npu stage2 是 0.22。用 0.22 在同卡上起三 stage 会 OOM
（`LLM stage-2 replica-0 exited before READY`）；官方基准给 0.11 正是为了在同一张
60 GiB 卡上同时容纳 Thinker 的 KV、Talker 与 Code2Wav 的两个副本。**这不是布局问题，
是显存预算问题**——早前把它归因为"同卡不可行"是错的。

官方另有多卡 profile `minicpmo_4_5_2device.yaml`：Thinker 独占一张，Talker 与 Code2Wav
各 2 副本跨两张卡，并带一批昇腾专用开关（`minicpmo_talker_compact_decode`、
`fused_decode`、`hybrid_context`、`wide_graph_capacity: 256`、
`MINICPMO_NPU_KSTEP_SKIP_TERMINAL_TAIL=1`）。

其中 `MINICPMO_NPU_KSTEP_SKIP_TERMINAL_TAIL`（`worker/talker_multiframe.py:266`）就是
turn-end 的正确解法：整批停止后跳过剩余帧的图重放，走 `terminal_kstep_tail`。早前在
L20X 上试图自己实现 device 端 drain 是重复劳动，0.34 的 NPU 路径已经做了。

### 待办

1. 按官方 test 参数（2 卡、stage2 双副本 0.11）测出 910B1 上的 C1/C8 duplex RTF
2. 用 `minicpmo_4_5_2device.yaml` 对照，确认多卡是否优于同卡
3. 两项都带 WER

## 六、操作规范（本清单的合规要求）

在 `y00514534-gpu` 和 `yangnanxin` 上跑任何 benchmark 都必须先预约：

```bash
# GPU
gpu run --gpus 3 -- bash -c '...'      # 自动设 CUDA_VISIBLE_DEVICES

# NPU（进容器）
npu run --gpus 3 -- bash -c '
  docker exec -e ASCEND_RT_VISIBLE_DEVICES="$ASCEND_RT_VISIBLE_DEVICES" <容器> <命令>'
```

不要直接 `pkill` + 后台起服务，那会绕过预约并占用他人已预约的卡
（`canhazgpu status` 可见，`canhazgpu violations` 会记录）。
