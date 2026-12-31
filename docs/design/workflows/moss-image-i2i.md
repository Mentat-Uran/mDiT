# 工作流设计：`moss_image/i2i`（MOSS-Image Edit & SDEdit）

> 对应源码：`csrc/mdit/cuda/quant/int8_convrot.{hpp,cu}`、`csrc/mdit/cuda/dit_ops.{hpp,cu}`、`csrc/mdit/models/moss/{dit.{hpp,cpp},ops.{hpp,cu}}`、`csrc/mdit/models/flux2/vae.{hpp,cpp}`、`csrc/mdit-recipes/moss_image/{t2i,i2i,bridge}.{hpp,cpp}`、`src/ffi/moss_image.rs`、`src/recipes/moss_image/i2i.rs`

## 1. 管线拓扑与双模式架构

`moss_image/i2i` 原生实现官方 `Comfy-Org/MOSS-Image` **`Moss-Image-Edit`**（`index_timestep_zero_text_start` 协议，支持 1–4 张参考图编辑）与零 LoRA **Rectified Flow SDEdit** 重绘双模式：

```mermaid
flowchart LR
    REF["1–4 Reference Images\n(Lanczos3 -> ref_megapixels, 16px 对齐)"] --> VE["Stage 0: FLUX.2 512ch VAE Encode\n(BF16 NHWC Implicit-GEMM Stride-2)"]
    P["Edit Instruction + Negative Prompt\n(内嵌 Qwen3.5 BPE, 纯文本)"] --> TE["Stage 1: Qwen3.5-9B\n(Asym W4A8-INT8 ConvRot256)"]
    LORA["moss_image_edit_lora_rank_64_bf16\n(ConvRot256 基加载期 GPU 融合, 0 运行开销)"] -.->|"load-time merge"| DIT
    VE -->|"ref_latents [128, Hr, Wr]"| PKV["One-Shot preprocess_refs (t=0)\n42 层 Ref-KV 缓存 [42, 2, L_ref, 3072]"]
    PKV -->|"cond & uncond 共享"| DIT["Stage 2: MOSS-Image 5B DiT\n(W8A8-INT8 ConvRot256 + 矩形 Attn + SLG=22)\n静态 CUDA Graph (cond / uncond_slg)"]
    TE -->|"pos/neg [L, 4096] BF16"| DIT
    DIT -->|"latent [128, H/16, W/16] FP32"| VD["Stage 3: FLUX.2 512ch VAE Decode\n(Tiled BF16 NHWC)"]
    VD --> OUT["RGB8 -> PNG / JPEG / WebP"]
```

### 1.1 ConvRot256 正交基下加载期 GPU LoRA 零开销融合
- 官方 `loras/moss_image_edit_lora_rank_64_bf16.safetensors`（284 MiB，rank 64，BF16，504 张量）在每层 42 个块内以 `moss-edit-lora` 格式存储 `layers.i.proj.{q,k,v,o,ffn_up_gate,ffn_down}.lora_{A,B}`（并在 `__metadata__.adapter_config` 中声明每模块 `alpha=64.0`；同时兼容标准 `.lora_A.weight`/`.lora_down.weight` 与 `.alpha` 张量）。
- 利用 $H_{256}$ 的线性正交性，直接在 ConvRot256 旋转基中完成加载期精确融合，避免基权重反旋转/再旋转的额外量化损失：
  $$(W + s B A) H_{256} = W_{\text{rot}} + s B (A H_{256})$$
  1. `dequant_i8_rowwise`（`REG:40, STACK:0, LOCAL:0`）将 `W_i8 * W_scale` 还原为 `W_f32 [N, K]`；
  2. 对 `A [R, K]` 执行 `convrot256_host_inplace`，通过 pinned DMA 上传至 GPU，调用精确 FP32 `cublasSgemm`（`beta=1.0`）累加至目标切片（`q`/`k`/`v` 分别合并至融合 `proj.qkv` 的行 `[0..3071]`、`[3072..6143]`、`[6144..9215]`）；
  3. `quant_rowwise_to_i8`（`REG:38/37, STACK:0, LOCAL:0`）重算逐行对称 INT8 权重与缩放因子。
- **开销**：全部 252 个 rank-64 LoRA 补丁在 RTX 3080 上加载期总融合耗时仅 **`+0.26 s`**（`load_dit` `0.45 s → 0.71 s`），推理期 **0 额外显存、0 额外 FLOPs**。

### 1.2 一次性 `t=0` Reference KV-Cache（`MossImageDiT::preprocess_refs`）
- 对齐 `comfy/ldm/moss_image/model.py` 的 `Moss-Image-Edit`（`index_timestep_zero_text_start`）合约：
  - 每张参考图 `r = 0..N-1`（最多 4 张）使用 `build_moss_rope_ref_segment` 构建 4D 居中 Split-Half RoPE 坐标 $(r + 1,\; 0,\; y - \frac{h_r-1}{2},\; x - \frac{w_r-1}{2})$；目标图像与文本保持 `f_offset = 0`（与 T2I 完全一致）。
  - 在 `t = 0.0` 下顺序通过 42 个 DiT 块，每层统一调用架构分派的 `cache_qkv_attention_layer_d128` 写入不透明 `gpu::AttentionKVCache`（由 `MossRefKV::cache` 持有），末层缓存后直接跳过冗余 Attention/FFN：
    - **SM89 / SM120**：直接从 `[L_ref, 3*H]` 融合执行 K RMSNorm+RoPE→FP8 预量化与 V 转置并持久化至私有 FP8 缓存（单张 1.0 MP 参考图显存由 `2.11 GB` 减半至 **`1.06 GB`**），且前 41 层自注意力直接复用刚写入的 FP8 缓存。
    - **SM86**：后端内直接拆分并写入私有 BF16 `K/V` 缓存（约 `1.97 GiB`），省去中间 D2D 拷贝。
  - **去噪循环零参考 GEMM 开销**：同一份 `MossRefKV` 被 `cond` 与 `uncond` 两个 CFG 分支以及全部 30 个去噪步复用。每层统一调用 `flash_attention_d128_qkv`：SM89 / SM120 直接在 FP8 FA2 内核中两段双缓冲流式读取预定量 `ref` 与 `cur` FP8 tile（以 `ref_V_sc` 初始化 `cur_V_sc` 保证 `0 < ref_V_sc/cur_V_sc <= 1.0`、零溢出，**彻底消除每步 `4.18 GB` BF16 `ref_kv` D2D 拷贝与重定量**，且工作区无需为 `ref` 分配临时缓冲）；SM86 在后端内拼接并走矩形 SageAttention；全部投影层维持 `Q` 长度并 100% 兼容 `cond` / `uncond_norm` / `uncond_slg` 静态参数化 CUDA Graph。

### 1.3 官方 `normal` 调度器、SLG 与 SDEdit 双模式
- **官方 `edit` 默认参数**（对齐 `image_moss_image_edit.json`）：`steps=30`, `cfg_scale=4.0`, `sampler="euler"`, `scheduler="normal"`（精确复现 `ModelSamplingDiscreteFlow(shift=5.0, timesteps=1000)` 上 `linspace(sigma_max=1.0, sigma_min=time_snr_shift(5, 1/1000), steps)` 再经 `time_snr_shift` 映射）, `slg_layer=22`, `slg_start_percent=0.0`, `slg_end_percent=1.0`, `denoise=1.0`, `ref_megapixels=1.0`；`width=0, height=0` 时自动匹配首张参考图缩放后的分辨率。
- **`sdedit` 模式**：不依赖 Edit LoRA，通过 `FLUX.2 Full VAE` 编码源图并按 `flow_init_sdedit`（ComfyUI `CONST::noise_scaling`）在截断后的 `sigmas[0]` 处加噪重绘；亦支持在 `edit` 模式下组合 `denoise < 1.0`。

## 2. 数值验证与 RTX 3080 (`SM86`) 实测性能

### 2.1 单算子数值精度验证（FP64 参考）
- **ConvRot256 加载期 LoRA 权重融合**（`N=1536, K=3072, R=64`，融合切片 `row_offset=512, N_slice=512`）：**`SNR = 46.11 dB`**，`rel_l2 = 0.00495`，`max_abs = 0.00554`
- **融合后 ConvRot256 INT8 GEMM vs FP64 `X @ (W + s·BA)^T`**（未对齐 `M=137`）：**`SNR = 40.05 dB`**，`rel_l2 = 0.00994`
- **`build_moss_rope_ref_segment`**（`13×17, r=2`）：`max_err = 2.965e-8`
- **矩形 Attention**（`Q=327, KV=711, H=24, D=128`，SM86 SageAttention）：**`SNR = 41.83 dB`**，`rel_l2 = 0.00810`

### 2.2 RTX 3080 20 GB (`SM86`) 端到端实测

全部测试启用 `use_cuda_graph=true`、`vae_tile_size=128`、`vae_tile_overlap=16`：

| 场景与驻留模式 | VAE 编码 | 文本加载 + 编码 | DiT 加载 (+LoRA) | Cond + Ref-KV | Denoise | VAE 解码 | 引擎总耗时 | 驻留/峰值显存 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`edit` `1024×1024`（`all_resident` 热态，30 步 `euler+normal` CFG 4.0 SLG 22）** | `74.7 ms` | `0.00 s` + `94.3 ms` | `0.00 s` *(启动 `1.14 s`)* | `2.4 ms` + **`311.5 ms`** | **`22.77 s`**（`0.76 s/it`） | `163.5 ms` | **`23.43 s`** | **`9,563 MiB`** 驻留 |
| **`edit` `1024×1024`（`stage_partitioned` 冷态，30 步）** | `141–145 ms` | `0.34 s` + `96.5–99.4 ms` | `0.70 s` | `6.8–7.1 ms` + **`298.3–299.1 ms`** | **`21.98–22.13 s`**（`0.73–0.74 s/it`） | `147.8 ms` | **`24.18–24.35 s`** | `~8.0 GB` 峰值 |
| **`sdedit` `1024×1024`（`denoise=0.70`, 25 步 `er_sde`, 冷态）** | `140.5 ms` | `0.34 s` + `101.4 ms` | `0.70 s` | `5.9 ms` + `0 ms` | **`15.24 s`**（`0.61 s/it`） | `147.8 ms` | **`17.09 s`** | `~5.8 GB` 峰值 |

- **优化前后精度对比**（固定种子 `seed=42`，30 步 `edit` 同提示词）：全分辨率 **`PSNR = 38.10 dB`**（`MAE = 1.20/255`），4× 下采样结构 **`PSNR = 40.59 dB`**（`MAE = 0.97/255`）。

### 2.3 NVIDIA L4 (`SM89`, 24 GB) 实测剖析与端到端性能

在 NVIDIA L4 (`SM89`) 上，采用封装 FP8 `AttentionKVCache` + 融合 `flash_attention_d128_qkv` 后：
- **单算子验证**（8 组边界/多层/100× V 通道尺度失配用例）：相对 FP32 真值 SNR 在全部用例上持平或优于原非融合路径（省略中间 BF16 舍入，如 `100×` 失配 `26.07 dB` vs 原版 `26.04 dB`，0 NaN/Inf）。
- **`nsys` / `ncu` 实测**：每步 Attention 预处理 + Ref-KV 开销由 `153.9 ms/step` 降至 **`26.4 ms/step`**（**5.8×** 加速，零每步 Ref-KV D2D 拷贝）；`prequant_qkv_split_half_fp8_kernel` 达 **`89.66%` DRAM SOL**，`flash_attention_fp8_d128_kernel<..., 2, true>` 达 **`72.42%` TC Active**、`95.64%` L2 命中、`STACK:0, LOCAL:0`。
- **端到端实测**（`dit_resident`, `use_cuda_graph=true`, `vae_tile_size=128`）：

| 场景（L4 `SM89`, `1024×1024`） | VAE 编码 | 文本编码 | Cond + Ref-KV | Denoise（优化前 → 优化后） | VAE 解码 | 相对基线精度 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`edit`（30 步 `euler+normal` CFG 4.0 SLG 22）** | `255.1 ms` | `148.3 ms` | `7.2 ms` + `524.4 ms →` **`473.7 ms`** (**-9.7%**) | `39.58 s` → **`35.85 s`**（`1.19 s/it`, **-9.4%**） | `0.30 s` | `PSNR = 28.49 dB`（4× **`29.84 dB`**），`MossRefKV` 显存减半 |
| **`sdedit`（25 步 `er_sde`, `denoise=0.70`）** | `256.7 ms` | `200.7 ms` | `7.4 ms` + `0 ms` | **`26.59 s`**（`1.06 s/it`） | `0.30 s` | 清晰无伪影 |

### 2.4 NVIDIA GeForce RTX 5060 Ti (`SM120`, 16 GB) 实测剖析与端到端性能

在 NVIDIA GeForce RTX 5060 Ti (`SM120`, 36 SMs, 448 GB/s GDDR7, Windows WDDM) 上，封装 FP8 `AttentionKVCache` + 融合两段式 `ref+cur` FP8 FA2 实测：`reduce_v_head_scale_kernel` 达 **`90.7%` DRAM SOL**（`63.7 µs`, `0/0` spill），`prequant_qkv_split_half_fp8_kernel` 达 **`91.5%` DRAM SOL**（`153.7 µs`, `0/0` spill），`flash_attention_fp8_d128_kernel<..., 2, true>` 达 **`76.40%` TC Active**（`2.93 ms` / layer，KV 热循环零 spill）。端到端实测（`stage_partitioned`, `use_cuda_graph=true`, `vae_tile_size=128`）：

| 场景（RTX 5060 Ti `SM120`, `1024×1024`） | VAE 编码 | 文本编码 | Cond + Ref-KV | Denoise | VAE 解码 | 引擎总耗时（冷态） | 视觉质检 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`edit`（30 步 `euler+normal` CFG 4.0 SLG 22）** | `198.9 ms` | `130.0 ms` | `20.4 ms` + **`353.9 ms`** | **`24.36 s`**（`0.81 s/it`） | `0.31 s` | `31.82 s` | 精准换衣，人脸与背景招牌完全锁定 |
| **`sdedit`（25 步 `er_sde`, `denoise=0.70`）** | `200.6 ms` | `128.2 ms` | `17.2 ms` + `0 ms` | **`17.68 s`**（`0.71 s/it`） | `0.37 s` | `23.96 s` | 清晰无伪影 |
