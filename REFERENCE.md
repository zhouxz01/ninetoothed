# 参考资源说明（REFERENCE.md）

- **小组名称**：try
- **参赛成员**：周贤泽（GitHub: `zhouxz01`）
- **所选赛题**：赛题1-1：使用九齿（NineToothed）优化九源大模型推理框架（InfiniLM）推理性能（子赛题 3：`Qwen/Qwen3.8-27B`）

本次赛题实现按《诚信守则》“情况 2”披露上游基线、厂商依赖、公开算法、评测资源与 AI 辅助使用情况。

---

## 1. InfiniOps（上游基线仓库）

1. **参考开源项目/资源名称**：InfiniOps
2. **参考资源链接**：https://github.com/InfiniTensor/InfiniOps/commit/c81cd47117ca87bc7675c18117bb43eb25301670
3. **参考的具体内容**：
   - `src/operator.h`：算子注册、多实现 slot 派发与 `CacheKey` 缓存机制；
   - `src/native/cuda/ops/`：既有 CUDA 通用原生算子参考实现（如 `chunk_gated_delta_rule`、`recurrent_gated_delta_rule`、`causal_conv1d`、`fused_gated_delta_net_gating`、`argmax` 等）；
   - `src/native/ascend/`：昇腾原生 ACLNN 封装约定与 `WorkspacePool`；
   - `scripts/generate_wrappers.py`：算子包装与平台隔离扫描脚本。
4. **本人的修改与优化说明**：
   - 保持 `src/base/` 与 `src/native/cuda/ops/` 0 改动；
   - 采用共享三层架构新增 6 个平台的九齿 slot-9 实现目录 `src/ninetoothed/{nvidia,hygon,iluvatar,metax,moore,ascend}/` 及共享配方/派发层 `src/ninetoothed/ops/`，覆盖 `Qwen/Qwen3.8-27B` 核心算子链：`causal_conv1d`、`chunk_gated_delta_rule`、`recurrent_gated_delta_rule`、`fused_gated_delta_net_gating`、`flash_attn_with_kvcache`（`head_dim=256` 零同步 Split-KV Paged Decode 与视觉稠密 FA）、`flash_attn_varlen_func`、`upsample_bilinear2d`、`reshape_and_cache_flash`、`mrope`（昇腾）、Split-K / 单阶段 `gemm`/`gemv` 及 `fused_add_rms_norm`/`rms_norm`/`silu_and_mul`/`silu`/`mul`；
   - 在 `src/operator.h` 中扩展 `CacheKey::AbsorbAlignment` 16B 对齐缓存防撞及 `INFINI_OPS_DISABLE_NINETOOTHED=1` 同进程零九齿消融开关；
   - 按各硬件特性补齐确立国产平台评测基线所需的最小原生/链接算子注册。
5. **开源协议类型**：Apache-2.0
6. **其他补充说明**：无。

---

## 2. NineToothed（上游基线仓库）

1. **参考开源项目/资源名称**：NineToothed
2. **参考资源链接**：https://github.com/InfiniTensor/ninetoothed/commit/4295e9c767805b619418f9ab8d0692f186772b1b
3. **参考的具体内容**：
   - `src/ninetoothed/frontend/python.py`、`src/ninetoothed/ir/operations.py`、`src/ninetoothed/backends/emitters/{ssa,triton,ascendc}.py`：NineToothed 前端 AST、SSA IR、Triton 发射器与既有 AscendC 后端；
   - `src/ninetoothed/backends/materializers/` 与 `src/ninetoothed/backends/toolchain.py`：代码物化架构与工具链探测逻辑。
4. **本人的修改与优化说明**：
   - 扩展前端与 IR 对 `arange`/`program_id` 原语的支持，修复 Triton 标量广播及工具链探测；
   - 独立设计并新增公共 Triton AOT 导出基类 `backends/materializers/_triton_aot.py`（`TritonAotExporter`）及 5 个 GPU 平台轻量子类与纯 C++ 驱动启动头 `{nvidia,hygon,iluvatar,metax,moore}_aot.{py,hpp}`，将 `.cubin`/`.hsaco`/`.mcfatbin`/`.mubin` 静态内嵌至 C++ 编译单元并消除推理期 Python/JIT 依赖；
   - 新增跨平台公共等价性单测 `tests/test_triton_aot_common.py`（含 5 平台契约与 Moore `tt.divisibility` 校验）与各平台 AOT 测试。
5. **开源协议类型**：Apache-2.0
6. **其他补充说明**：无。

---

## 3. InfiniLM（上游基线仓库）

1. **参考开源项目/资源名称**：InfiniLM
2. **参考资源链接**：https://github.com/InfiniTensor/InfiniLM/commit/aad7f15105ac2da588065dec4876ffcf8e84da3f
3. **参考的具体内容**：
   - `csrc/models/qwen3_5/`、`csrc/models/qwen3_next/qwen3_next_gated_deltanet.cpp`：既有 `Qwen3_5ForCausalLM` 模型实现与 Gated DeltaNet 推理路径；
   - `examples/bench.py` 与 `test/bench/test_benchmark.py`：官方端到端吞吐测试与 MMLU 正确性评测脚本。
4. **本人的修改与优化说明**：
   - 子赛题 3 对 `InfiniLM@aad7f151` 保持 **0 源码改动**，全部优化均通过 `NineToothed` 与 `InfiniOps` slot-9 实现。
5. **开源协议类型**：MIT License（见基线 [pyproject.toml](https://github.com/InfiniTensor/InfiniLM/blob/aad7f15105ac2da588065dec4876ffcf8e84da3f/pyproject.toml)）
6. **其他补充说明**：评测直接使用基线脚本。

---

## 4. Triton 编译器及各厂商适配分支

1. **参考开源项目/资源名称**：OpenAI Triton（及各硬件厂商对应的 DTK / Corex / MACA / MUSA Triton 分支）
2. **参考资源链接**：https://github.com/triton-lang/triton
3. **参考的具体内容**：
   - `triton.compile`、`triton.compiler.ASTSource`、`AttrsDescriptor` 编译期 API 与生成的 LLIR/PTX/AMDGCN/ELF 二进制段格式（Triton 3.1 / 3.2 / 3.6）。
4. **本人的修改与优化说明**：
   - 未修改 Triton 本身源码；基于其编译期 API 在 `NineToothed` 中封装统一离线 AOT 导出流程，兼容 5 家厂商不同版本 Triton 的属性构造、隐式 scratch 指针 ABI 校验、ELF 魔数校验及摩尔 `en_wmma` 开关。
5. **开源协议类型**：MIT License
6. **其他补充说明**：仅在构建期调用，推理期零依赖。

---

## 5. 公开算法论文参考（FlashAttention / FlashDecoding / Gated DeltaNet）

1. **参考开源项目/资源名称**：FlashAttention-2、FlashDecoding、Gated Delta Networks
2. **参考资源链接**：
   - FlashAttention-2: https://arxiv.org/abs/2307.08691
   - FlashDecoding: https://crfm.stanford.edu/2023/10/12/flashdecoding.html
   - Gated Delta Networks: https://arxiv.org/abs/2412.06464
3. **参考的具体内容**：
   - Online Softmax 分块注意力计算流程与 Decode 阶段 Split-KV 两阶段并行归约思路；
   - Gated DeltaNet 的分块 WY 表示（Chunkwise Gated Delta Rule）与递推状态更新（Recurrent Gated Delta Rule）数学公式。
4. **本人的修改与优化说明**：
   - 未直接复制第三方核函数源码；基于上述数学公式，使用 NineToothed DSL 及昇腾 AscendC 独立编写面向 6 家异构硬件的 `chunk_gated_delta_rule`、`recurrent_gated_delta_rule`、`causal_conv1d`、`fused_gated_delta_net_gating`、`head_dim=256` Split-KV Paged Decode 及视觉稠密注意力核函数。
5. **开源协议类型**：学术论文 / 公开算法思想（相关开源参考实现多为 MIT / BSD-3-Clause）
6. **其他补充说明**：无。

---

## 6. 华为 CANN AscendC 编程指南与 ACLNN 官方算子文档

1. **参考开源项目/资源名称**：华为 CANN 9.0.0 AscendC 编程指南及 ACLNN C API 文档
2. **参考资源链接**：https://www.hiascend.com/document
3. **参考的具体内容**：
   - ACLNN 算子调用规范与 `WorkspacePool` 显存复用约定；
   - AscendC `TQue` / `DataCopy` / 矢量与标量同步编程范式。
4. **本人的修改与优化说明**：
   - 依据 CANN 文档为昇腾 910B2 独立编写并集成 8 个 slot-9 AscendC 模板算子（`reshape_and_cache_flash`、`fused_gated_delta_net_gating`、`causal_conv1d`、`recurrent_gated_delta_rule`、`chunk_gated_delta_rule`、`mrope`、`flash_attn_with_kvcache`、`upsample_bilinear2d`）。
5. **开源协议类型**：厂商公开技术文档（CANN 配套 SDK 遵循华为 CANN 软件许可协议）
6. **其他补充说明**：无。

---

## 7. 厂商工具链与扩展库

| 平台 | 工具链与扩展库 | 用途 |
| --- | --- | --- |
| 英伟达 | [CUDA](https://developer.nvidia.com/cuda-toolkit)、[Triton](https://github.com/triton-lang/triton) | AOT 编译与 CUDA Driver API 启动 |
| 华为昇腾 | [CANN、ACLNN、AscendC](https://www.hiascend.com/document) | AscendC 核编译与 ACLNN 基线适配 |
| 天数智芯 | [CoreX](https://www.iluvatar.com/) | 厂商 Triton AOT、运行时和算子基线 |
| 沐曦 | [MACA](https://www.metax-tech.com/) | 厂商 Triton AOT、运行时与 PyTorch FlashAttention 绑定 |
| 摩尔线程 | [MUSA](https://developer.mthreads.com/) | 厂商 Triton AOT、运行时与分页注意力基线 |
| 海光 | [DTK](https://www.hygon.cn/)、[HIP API 文档](https://rocm.docs.amd.com/projects/HIP/en/latest/) | HSACO 编译与加载、运行时和 PyTorch FlashAttention 绑定 |

厂商工具链与扩展库仅作为编译运行环境或基线适配依赖，使用其公开 API 和既有上游绑定。未复制外部厂商源码。

## 8. 评测模型、数据集与辅助工具说明

- **目标模型**：`Qwen/Qwen3.8-27B`（赛题官方指定评测模型，基于 Qwen3.5 架构；模型权重及配套代码遵循其官方发布的开源/模型许可协议，仅用于本赛事本地推理评测）。
- **正确性数据集**：`cais/mmlu`（MIT，https://huggingface.co/datasets/cais/mmlu，通过 `InfiniLM/test/bench/test_benchmark.py` 加载 57 学科 test 集）。
- **AI 辅助使用声明**：本人在代码起草、跨平台排查、重构审查与文档整理中使用了 AI 编程助手。所有架构设计、真机验证与最终提交均由本人审核确认。
