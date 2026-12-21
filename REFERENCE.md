# 参考资源说明（REFERENCE.md）

- **小组名称**：try
- **参赛成员**：周贤泽（GitHub: `zhouxz01`）
- **所选赛题**：赛题1-1：使用九齿（NineToothed）优化九源大模型推理框架（InfiniLM）推理性能

本次赛题实现按《诚信守则》“情况 2”披露上游基线、厂商依赖、公开算法、评测资源与 AI 辅助使用情况。

---

## 1. InfiniOps（上游基线仓库）

1. **参考开源项目/资源名称**：InfiniOps
2. **参考资源链接**：https://github.com/InfiniTensor/InfiniOps/commit/c81cd47117ca87bc7675c18117bb43eb25301670
3. **参考的具体内容**：
   - `src/operator.h`：算子注册、多实现 slot 派发与 `CacheKey` 缓存机制；
   - `src/native/cuda/ops/argmax/kernel.h`、`src/native/cuda/ops/layer_norm/kernel.h`：通用 CUDA 模板基类 `CudaArgmax`、`CudaLayerNorm`；
   - `src/native/cuda/moore/ops/flash_attn_varlen_func/paged.h`：摩尔线程既有分页注意力启动函数 `LaunchMoorePagedFlashAttnVarlenFunc`；
   - `src/linked/torch/hygon/ops/flash_attn_with_kvcache/flash_attn.cc` 与 `src/linked/torch/metax/ops/flash_attn_varlen_func/flash_attn.{cc,yaml}`：厂商 PyTorch FlashAttention 绑定接口；
   - `src/native/ascend/`：昇腾原生 ACLNN 封装约定与 `WorkspacePool`。
4. **本人的修改与优化说明**：
   - 在保持 `src/base/` 公共接口 0 改动的前提下，新增 6 个平台的九齿 slot-9 算子目录 `src/ninetoothed/{nvidia,hygon,iluvatar,metax,moore,ascend}/`（统一 `build.py` + `recipes/` + 扁平 `<op>.h` 结构），实现 6D 零拷贝 `Patch Convolution`、Split-KV Paged Decode、标量页表 Paged Prefill、融合 Q+K `RoPE` 及 128-bit 向量化逐元素/归约算子；
   - 在 `src/operator.h` 中扩展 `CacheKey::AbsorbAlignment` 16B 对齐缓存防撞及 `INFINI_OPS_DISABLE_NINETOOTHED=1` 同进程消融开关；
   - 为确立 5 个国产平台评测基线，特化复用上述 CUDA 模板、封装 CANN ACLNN 原生算子并修复海光 256→64 分页映射与沐曦导出符号签名。
5. **开源协议类型**：Apache-2.0
6. **其他补充说明**：无。

---

## 2. NineToothed（上游基线仓库）

1. **参考开源项目/资源名称**：NineToothed
2. **参考资源链接**：https://github.com/InfiniTensor/ninetoothed/commit/4295e9c767805b619418f9ab8d0692f186772b1b
3. **参考的具体内容**：
   - `src/ninetoothed/frontend/python.py`、`src/ninetoothed/ir/operations.py`、`src/ninetoothed/backends/emitters/{ssa,triton,ascendc}.py`：NineToothed 前端 AST、SSA IR、Triton 发射器与原有单核标量 AscendC 后端；
   - `src/ninetoothed/backends/materializers/`：原有代码物化架构与 `toolchain.py` 工具链探测逻辑。
4. **本人的修改与优化说明**：
   - 扩展前端与 IR 对 `arange`/`program_id` 原语的支持，修复 Triton 标量广播及工具链探测；
   - 独立设计并新增公共 Triton AOT 导出基类 `backends/materializers/_triton_aot.py`（`TritonAotExporter`）及 5 个 GPU 平台轻量子类与纯 C++ 驱动启动头 `{nvidia,hygon,iluvatar,metax,moore}_aot.{py,hpp}`，将 `.cubin`/`.hsaco`/`.mcfatbin`/`.mubin` 静态内嵌至 C++ 编译单元并消除推理期 Python/JIT 依赖；
   - 独立设计并新增华为昇腾 48 核 AscendC 向量化与 256B 对齐 UB Ping-Pong 双缓冲流水线后端（`ascendc_vec.py` 及 `_ascendc_vec_{dma,plan2d,body}.py`）；
   - 新增跨平台公共等价性单测 `tests/test_triton_aot_common.py`（65 项）与 5 平台实机 AOT 单测。
5. **开源协议类型**：Apache-2.0
6. **其他补充说明**：无。

---

## 3. InfiniLM（上游基线仓库）

1. **参考开源项目/资源名称**：InfiniLM
2. **参考资源链接**：https://github.com/InfiniTensor/InfiniLM/commit/aad7f15105ac2da588065dec4876ffcf8e84da3f
3. **参考的具体内容**：
   - `csrc/models/minicpmv/siglip_vision.cpp`（`SiglipAttention::forward`）：原有视觉编码器注意力执行分支；
   - `examples/bench.py` 与 `test/bench/test_benchmark.py`：官方端到端吞吐测试与 MMLU 正确性评测脚本。
4. **本人的修改与优化说明**：
   - 仅修改 `csrc/models/minicpmv/siglip_vision.cpp` 1 个文件，新增 `ShouldUseVisionFlashAttn()` 派发门控，按各平台就绪的视觉 FA 提供者统一路由 27 层 SigLIP 视觉注意力，并在设置 `INFINI_OPS_DISABLE_NINETOOTHED=1` 时保持基线行为不变。
5. **协议声明**
   - 指定基线的 Python 包元数据声明 MIT License，链接见 [pyproject.toml](https://github.com/InfiniTensor/InfiniLM/blob/aad7f15105ac2da588065dec4876ffcf8e84da3f/pyproject.toml)。
6. **其他补充说明**
   - 评测使用基线中已有的两个脚本。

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

## 5. FlashAttention / FlashDecoding 论文算法

1. **参考开源项目/资源名称**：FlashAttention / FlashAttention-2 / FlashDecoding
2. **参考资源链接**：
   - FlashAttention-2: https://arxiv.org/abs/2307.08691
   - FlashDecoding: https://crfm.stanford.edu/2023/10/12/flashdecoding.html
3. **参考的具体内容**：
   - Online Softmax 分块注意力计算流程，以及 Decode 阶段沿 KV 序列维切分并行归约（Split-KV）的两阶段算法思路。
4. **本人的修改与优化说明**：
   - 未直接复制第三方核函数源码；基于上述算法思路，使用 NineToothed DSL 独立编写适用于海光、沐曦、天数智芯、摩尔线程的 Split-KV Paged Decode（`S4`/`S16` 分档 + 动态扩容 `ScratchPool`）、标量页表 Paged Prefill 及非因果稠密 `SigLIP` 视觉注意力配方。
5. **开源协议类型**：学术论文 / 公开算法思想（相关参考实现为 BSD-3-Clause）
6. **其他补充说明**：无。

---

## 6. 华为 CANN AscendC 编程指南与 ACLNN 官方算子文档

1. **参考开源项目/资源名称**：华为 CANN 9.0.0 AscendC 编程指南及 ACLNN C API 文档
2. **参考资源链接**：https://www.hiascend.com/document
3. **参考的具体内容**：
   - `aclnnConvolution`、`aclnnGeluV2`、`aclnnLayerNorm`、`aclnnIncreFlashAttentionV4`、`aclnnPromptFlashAttentionV3` 及 `aclSetAclOpExecutorRepeatable` 接口规范；
   - AscendC `TQue` / `DataCopy` 256-byte 对齐与 UB Ping-Pong 双缓冲流水线编程范式。
4. **本人的修改与优化说明**：
   - 依据 ACLNN 接口文档为昇腾补齐确立评测基线必需的原生封装；依据 AscendC 向量化与 UB 双缓冲范式，独立实现 NineToothed 48 核 AscendC 向量化代码生成后端（`ascendc_vec.py` 及子模块）与 NeoX RoPE 模板（`rotary.ascendc.in`）。
5. **开源协议类型**：厂商公开技术文档（CANN 配套 SDK 遵循华为 CANN 软件许可协议）
6. **其他补充说明**：无。

---

## 7. 厂商工具链与扩展库

| 平台 | 工具链与扩展库 | 用途 |
| --- | --- | --- |
| 英伟达 | [CUDA](https://developer.nvidia.com/cuda-toolkit)、[Triton](https://github.com/triton-lang/triton) | AOT 编译与 CUDA Driver API 启动 |
| 华为昇腾 | [CANN、ACLNN、AscendC](https://www.hiascend.com/document) | 向量 kernel 编译与 ACLNN 基线适配 |
| 天数智芯 | [CoreX](https://www.iluvatar.com/) | 厂商 Triton AOT、运行时和算子基线 |
| 沐曦 | [MACA](https://www.metax-tech.com/) | 厂商 Triton AOT、运行时与 PyTorch FlashAttention 绑定 |
| 摩尔线程 | [MUSA](https://developer.mthreads.com/) | 厂商 Triton AOT、运行时与分页注意力基线 |
| 海光 | [DTK](https://www.hygon.cn/)、[HIP API 文档](https://rocm.docs.amd.com/projects/HIP/en/latest/) | HSACO 编译与加载、运行时和 PyTorch FlashAttention 绑定 |

厂商工具链与扩展库仅作为编译运行环境或基线适配依赖，使用其公开 API 和既有上游绑定。未复制外部厂商源码。

## 8. 评测模型、数据集与辅助工具说明

- **目标模型**。[openbmb/MiniCPM-V-2_6](https://huggingface.co/openbmb/MiniCPM-V-2_6) 用于推理评测。OpenBMB 代码使用 [Apache-2.0](https://github.com/OpenBMB/MiniCPM-V/blob/main/LICENSE)，模型权重单独遵循 [OpenBMB 模型许可](https://github.com/OpenBMB/MiniCPM-V/blob/main/docs/project_en.md#model-license)。
- **正确性数据集**：`cais/mmlu`（MIT，https://huggingface.co/datasets/cais/mmlu，通过 `InfiniLM/test/bench/test_benchmark.py` 加载全量 57 学科 test 集）
- **AI 辅助使用声明**。本人在代码起草、跨平台排查、重构审查与文档整理中使用了 AI 编程助手。所有架构设计、真机验证与最终提交均由本人审核确认。
