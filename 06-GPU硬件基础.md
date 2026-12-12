# GPU 与 AI 推理硬件基础：CUDA、显存、带宽与卡间互联

> 每日知识点 · 模块二 / 第 06 篇 · 2026-12-10
> 前置：01 全景与参考架构、04 五层分层设计（本篇深入"推理层"脚下的硬件）

---

## 一句话概述

给企业选 GPU，不要先看"算力 TFLOPS"，而要先看三件事：**显存容量（装不装得下模型 + KV Cache）、显存带宽（决定每秒能吐多少 token）、卡间互联（多卡能不能高效拼成一张"大卡"）**；CUDA 则是把这些硬件能力交给 vLLM 等推理框架使用的软件地基。

---

## 解决什么问题（企业痛点）

| 现场常见情况 | 背后的问题 |
|---|---|
| 采购按"算力最高"买了卡，跑 70B 模型时显存不够，只能砍到 4bit 量化，效果下降 | 只看 TFLOPS，没先算显存容量 |
| 两台同样显存的卡，A 卡每秒 30 token，B 卡每秒 100 token | 大模型逐字生成主要受**显存带宽**限制，不是算力 |
| 买了 8 张 PCIe 卡做张量并行，速度比预期慢很多 | 卡间只能走 PCIe，没有 NVLink，通信成为瓶颈 |
| 气隙机房里装驱动，CUDA 版本和 vLLM 镜像对不上，容器起不来 | 不理解"驱动 — CUDA 运行时 — 框架"三层版本关系 |
| 售前报价时客户问"为什么要这么贵的卡"，答不上来 | 没有一套能讲清楚的硬件选型逻辑 |

---

## 核心原理

### 先建立直观图像：一家"中央厨房"

| 硬件概念 | 厨房类比 | 对大模型推理的意义 |
|---|---|---|
| **GPU 计算核心（CUDA Core / Tensor Core）** | 几千个厨师，同时切菜 | 做矩阵乘法，算力 = 厨师多快 |
| **显存（VRAM / HBM）** | 灶台边的备料台 | 模型权重和 KV Cache 必须放在这里；放不下就开不了工 |
| **显存带宽** | 从备料台拿料到砧板的速度 | 每生成 1 个 token，几乎要把全部权重"拿一遍"——拿料慢，厨师再多也只能等 |
| **主机内存 / 硬盘** | 后面的大仓库 | 容量大但远，模型启动时从这里搬到备料台 |
| **PCIe** | 厨房与仓库之间的普通走廊 | CPU↔GPU、普通卡↔卡通信走这里 |
| **NVLink / NVSwitch** | 相邻灶台之间的专用传送带 | 多卡协作（张量并行）时高速交换中间结果 |
| **CUDA** | 厨房的统一工作手册 + 工具 | 让软件（PyTorch、vLLM）能指挥这些厨师 |

> 记忆口诀：**容量定"能不能跑"，带宽定"跑多快"，互联定"能不能多卡一起跑"。**

### 再深入 1：推理的两个阶段，瓶颈不同

大模型推理分两段：

1. **Prefill（预填充）**：把用户输入的整段 prompt 一次性算完。很多 token 同时进矩阵乘法，厨师都忙得过来 → **偏计算密集（compute-bound）**，决定**首 token 延迟 TTFT**。
2. **Decode（解码）**：一个字一个字往外吐。每吐一个 token，都要把模型全部权重从显存读一遍，但只做很少的计算 → **偏访存密集（memory-bound）**，决定**每秒输出 token 数**。

于是有一个非常有用的**理想化估算**（单请求、忽略 KV Cache 读取和各种开销，只用于建立量级直觉）：

> 单流解码速度上限 ≈ 显存带宽 ÷ 模型权重字节数

举例（仅为理论上限，实测会更低）：

| 模型（权重精度） | 权重大小（约） | L40S（864 GB/s） | H100 SXM（3.35 TB/s） |
|---|---|---|---|
| 7B（FP16/BF16，2 字节/参数） | ≈ 14 GB | ≈ 60 token/s | ≈ 240 token/s |
| 7B（INT4，0.5 字节/参数） | ≈ 3.5 GB | ≈ 250 token/s | ≈ 950 token/s |

这就解释了两个常见现象：**为什么量化能提速**（要读的字节少了），以及**为什么 vLLM 要做批处理（Continuous Batching）**——一次读权重，同时服务多个请求，把"拿料"的成本摊薄。批越大，越往计算密集方向走，此时算力才开始重要。

### 再深入 2：显存里装了什么

- **模型权重**：参数量 × 每参数字节数（FP16=2，INT8=1，INT4≈0.5）。
- **KV Cache**：每个正在进行的对话，都要缓存之前所有 token 的 Key/Value，和"并发数 × 上下文长度"成正比，高并发长上下文时可能比权重还大。
- **激活值与框架开销**：CUDA 上下文、临时缓冲区等。vLLM 默认用 gpu_memory_utilization 参数（默认 0.9）预先占用显存比例，剩余部分给 KV Cache。

具体怎么算，留给下一篇（07 显存估算）。

### 再深入 3：HBM vs GDDR，SXM vs PCIe

- **HBM（高带宽内存）**：把显存颗粒堆叠在 GPU 旁边，带宽极高（TB/s 级），贵。用于 A100、H100、H20 等数据中心卡。
- **GDDR6**：显卡常见显存，带宽在几百 GB/s 到 1 TB/s 量级，便宜。用于 L40S、L20 等。
- **SXM 形态**：GPU 插在专用主板（HGX）上，卡间通过 NVLink/NVSwitch 全互联，功耗可达 700W，需要整机采购。
- **PCIe 形态**：插在普通服务器 PCIe 插槽，部署灵活；卡间通信通常走 PCIe（部分型号可加 NVLink 桥接两卡）。

### 部分 NVIDIA 数据中心卡关键参数（来自官方页面 / 公开规格库，2026-12 查询）

| 型号 | 显存 | 显存带宽 | 卡间互联 | TDP | 来源 |
|---|---|---|---|---|---|
| A100 80GB SXM | 80GB HBM2e | 2,039 GB/s | NVLink 600 GB/s；PCIe Gen4 64 GB/s | 400W | NVIDIA 官网 |
| A100 80GB PCIe | 80GB HBM2e | 1,935 GB/s | NVLink 桥接 2 卡 600 GB/s；PCIe Gen4 | 300W | NVIDIA 官网 |
| H100 SXM | 80GB HBM3 | 3.35 TB/s | NVLink 900 GB/s；PCIe Gen5 128 GB/s | 最高 700W | NVIDIA 官网 |
| H100 NVL（PCIe） | 94GB | 3.9 TB/s | NVLink 600 GB/s；PCIe Gen5 128 GB/s | 350–400W | NVIDIA 官网 |
| L40S | 48GB GDDR6 ECC | 864 GB/s | 不支持 NVLink；PCIe Gen4 x16 | — | NVIDIA 官网 |
| H20 | 96GB HBM3 | 4 TB/s | NVLink 900 GB/s | 400W | 第三方规格库 computespecsdb |

> 注意：H20 是面向中国市场的型号，算力被大幅削减但显存与带宽很高，因此**特别适合"显存/带宽密集"的大模型解码**。各型号在国内的可采购性受出口管制政策影响、会变化，报价前务必以供应商当期信息为准。国产卡（昇腾、海光等）见第 08 篇。

### 再深入 4：CUDA 软件栈的三层版本关系

1. **NVIDIA 驱动（Driver）**：装在宿主机内核里，决定"最高能支持的 CUDA 版本"。nvidia-smi 右上角显示的 CUDA Version 就是这个上限。
2. **CUDA 运行时 / 库（cuBLAS、cuDNN、NCCL）**：通常打包在容器镜像里，跟着 PyTorch / vLLM 走。
3. **框架（PyTorch → vLLM 等）**：针对某个 CUDA 版本编译。

规则：**宿主机驱动要足够新，能兼容容器里的 CUDA 版本**（驱动向后兼容旧 CUDA）。容器访问 GPU 需要 **NVIDIA Container Toolkit**。NCCL 负责多卡通信，会自动选择走 NVLink 还是 PCIe。

---

## 架构设计图

### 图 1：一台 8 卡推理服务器的内部数据流

```mermaid
flowchart TB
    subgraph Host[推理服务器]
        NVMe[(NVMe SSD<br/>模型权重文件)] -->|启动时加载| RAM[主机内存 DRAM]
        CPU[CPU<br/>调度/分词/HTTP] --- RAM
        RAM -->|PCIe Gen4/Gen5| SW{PCIe Switch}
        SW --> G0[GPU0<br/>HBM: 权重分片+KV Cache]
        SW --> G1[GPU1]
        SW --> G2[GPU2]
        SW --> G3[GPU3 ... GPU7]
        G0 <-->|NVLink/NVSwitch<br/>张量并行通信| G1
        G1 <-->|NVLink| G2
        G2 <-->|NVLink| G3
    end
    Client[业务应用/网关] -->|OpenAI 兼容 API| CPU
    Host -->|RDMA / InfiniBand / RoCE<br/>多机扩展| Other[其他推理节点]
```

**组件说明：**

- **NVMe SSD**：存放模型权重（几十到几百 GB）。读得快，模型冷启动就快。
- **主机内存 DRAM**：权重加载的中转站；建议容量不少于全部 GPU 显存之和。
- **CPU**：跑推理框架的调度器、分词、HTTP 服务；不负责矩阵运算，但太弱会拖慢高并发。
- **PCIe Switch**：连接 CPU 与多张 GPU。PCIe 卡的卡间通信也走这里。
- **GPU + HBM**：真正干活的地方。每张卡存放一部分权重（张量并行时）和对应的 KV Cache。
- **NVLink / NVSwitch**：多卡之间的高速通道。张量并行每一层都要同步中间结果，所以对它高度敏感。
- **RDMA 网络**：模型大到一台机器装不下，或需要多机扩容时使用（第 10 篇展开）。

**数据流：**

1. 启动：权重从 NVMe → DRAM → 经 PCIe 拷贝到各 GPU 显存。
2. 请求到来：网关把请求转给 CPU 上的推理服务，分词后交给 GPU。
3. Prefill：GPU 计算整段 prompt，生成 KV Cache 存入显存。
4. Decode：每一步读取权重 + KV Cache，算出下一个 token；多卡时通过 NVLink 交换结果。
5. 输出：token 回到 CPU 解码成文字，流式返回给用户。

### 图 2：Decode 为什么"卡带宽"

```mermaid
flowchart LR
    W[(显存中的模型权重<br/>例: 14 GB)] -->|每生成 1 个 token<br/>几乎全部读取一遍| TC[Tensor Core<br/>计算量很小]
    KV[(KV Cache<br/>随上下文增长)] -->|同样要读取| TC
    TC --> T[输出 1 个 token]
    B[Batch 多请求] -.一次读取, 服务多个请求.-> TC
```

**说明**：单请求时 Tensor Core 大部分时间在"等料"；把多个请求打包（batch），一次读取权重同时算多个请求的下一个 token，GPU 利用率才高。这就是为什么吞吐（总 token/s）和单用户速度是两个不同指标。

### 图 3：CUDA 软件栈

```mermaid
flowchart TB
    A[vLLM / SGLang / Xinference] --> B[PyTorch]
    B --> C[CUDA 运行时 + cuBLAS / NCCL<br/>打包在容器镜像中]
    C --> D[NVIDIA Container Toolkit]
    D --> E[NVIDIA 驱动<br/>宿主机内核]
    E --> F[GPU 硬件]
```

**说明**：上三层随镜像交付，下两层装在宿主机。气隙环境里最常见的事故，就是这两半版本不匹配。

---

## 典型应用场景

### 案例：某城商行"信贷制度问答助手"的硬件选型（示意案例）

- **需求**：内网部署，约 300 名客户经理使用，峰值并发约 30；模型初定 Qwen 系列 32B 级别；数据不出行。
- **分析思路**：
  1. **容量**：32B 模型 BF16 权重约 64 GB，再加 30 并发的 KV Cache，单张 48GB 卡装不下 → 要么多卡张量并行，要么用大显存卡，要么量化。
  2. **带宽**：客户经理要求回答"打字速度够快"，decode 速度主要看带宽，HBM 卡优势明显。
  3. **互联**：如果用 2～4 张 PCIe 卡做张量并行，要确认是否有 NVLink 桥接或卡间拓扑是否在同一 PCIe Switch 下。
- **可能方案**（比较维度，不是唯一答案）：
  - 方案 A：2 张 HBM 大显存卡，BF16 精度，效果最佳，成本高；
  - 方案 B：4 张 48GB GDDR 卡（如 L40S/L20），张量并行，成本较低但通信走 PCIe；
  - 方案 C：AWQ/GPTQ INT4 量化后单卡或双卡，成本最低，需用黄金测试集验证效果损失。
- **合规要点**：GPU 服务器放在行内 AI 区，不连互联网；驱动与镜像通过离线介质导入并做哈希校验。

### 其他场景速览

- **政务**：信创要求下可能需国产加速卡，但对比逻辑完全相同：容量、带宽、互联、软件生态。
- **制造车间边缘**：单张中低端卡跑 7B 量化模型，带宽决定现场问答是否流畅。

---

## 私有化 / 气隙环境下的落地要点

### 1. 到货验收：先看清硬件"长什么样"

```bash
# 查看 GPU 型号、显存、驱动版本、驱动支持的最高 CUDA 版本
nvidia-smi

# 查看卡间拓扑：NV# 表示 NVLink 连接，PIX/PXB/PHB/SYS 表示走 PCIe 的不同路径
nvidia-smi topo -m

# 查看 NVLink 状态（有 NVLink 的机型）
nvidia-smi nvlink --status

# 检查 PCIe 链路实际速率与宽度（是否掉速到 x8 / Gen3）
nvidia-smi -q | grep -A 4 "Link"
```

> 经验：topo -m 里两卡之间显示 SYS（跨 CPU 插槽）时，张量并行性能会明显变差，部署时应把同一模型的分片放在同一 NVLink 域或同一 PCIe Switch 下的卡上。

### 2. 离线安装驱动与容器工具链（思路）

1. 在**有网的准备机**上，用与目标机**完全相同的操作系统版本和内核版本**，下载：
   - NVIDIA 驱动安装包（.run 或发行版对应的离线软件包）；
   - NVIDIA Container Toolkit 及其依赖的离线包；
   - 推理镜像（如 vLLM 官方镜像），用 docker save 导出为 tar；
   - 数据中心机型（NVSwitch 机型）还需要 Fabric Manager，且版本必须与驱动严格一致。
2. 为所有文件生成 SHA256 校验值，按审批流程刻盘 / 经单向导入设备进入内网。
3. 目标机：安装驱动 → nvidia-smi 验证 → 安装 Container Toolkit → docker load 镜像 → 用 docker run --gpus all 跑一次 nvidia-smi 验证容器内可见 GPU。

### 3. 关键配置提示

```bash
# 用 4 张卡张量并行启动 vLLM（示例，模型路径为内网本地路径）
vllm serve /models/Qwen-32B-Instruct \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 16384
```

- tensor-parallel-size 通常取能整除注意力头数的卡数（1/2/4/8），且这些卡之间互联越好越快。
- 开启 GPU 持久模式（nvidia-smi -pm 1 或 nvidia-persistenced 服务）可减少初始化延迟。
- 机房侧要核算功耗：单台 8 卡 SXM 服务器整机功耗可达数千瓦级，供电与制冷要提前与客户机房确认（第 10 篇展开）。

---

## 常见坑与选型对比

### 常见坑

1. **只看 TFLOPS**：对 LLM 解码，带宽往往比算力更关键。
2. **忽略 KV Cache**：权重刚好装下 ≠ 能上线，高并发长上下文会把显存吃光。
3. **PCIe 卡硬上 8 卡张量并行**：通信开销巨大，此时往往不如"多副本 + 负载均衡"（每 1～2 张卡跑一个完整模型副本）。
4. **驱动与镜像版本不匹配**：气隙环境无法临时下载，必须在准备机上做完整的"预演安装"。
5. **消费级显卡上生产**：如 RTX 系列游戏卡，存在授权条款、无 ECC、散热形态不适合机架、厂商支持等问题，POC 可用，生产需谨慎评估。
6. **PCIe 掉速**：主板插槽或 Riser 问题导致只跑在 x8 / Gen3，加载与通信都变慢，验收时要检查。

### 选型对比（定性）

| 维度 | HBM + NVLink（SXM 整机） | HBM PCIe 卡 | GDDR PCIe 卡 |
|---|---|---|---|
| 单卡带宽 | 很高（TB/s 级） | 很高 | 中（数百 GB/s 级） |
| 多卡张量并行 | 最好 | 视是否有 NVLink 桥接 | 较弱（走 PCIe） |
| 成本 / 采购门槛 | 最高，需整机 | 高 | 较低，通用服务器可用 |
| 适合场景 | 70B+ 大模型、高并发生产 | 30B 级模型、中等并发 | 7B～32B（常配合量化）、多副本部署、边缘 |

---

## 面试式自测题

**Q1：同一个 7B FP16 模型，在显存带宽 864 GB/s 和 3.35 TB/s 的两张卡上，单用户生成速度大约相差多少？为什么？**

> 答：理想情况下大约相差 3.9 倍（3350 ÷ 864）。因为 decode 阶段每生成一个 token 都要读取几乎全部权重，属于访存密集，速度上限约等于"带宽 ÷ 权重字节数"。实际会因 KV Cache 读取、框架开销等低于理论值，但比例关系大体成立。

**Q2：客户问"我们有 8 张 48GB 的 PCIe 卡，能不能把一个大模型切到 8 张卡上跑？"你怎么回答？**

> 答：技术上可以用张量并行，但卡间无 NVLink 时每一层的同步都走 PCIe，扩展效率较差。先用 nvidia-smi topo -m 看拓扑；如果模型在 2～4 张卡上就能装下（必要时量化），更推荐"每 2 或 4 卡一个副本、多副本负载均衡"，吞吐和可用性都更好。最终以实测压测数据为准。

**Q3：气隙机房里 vLLM 容器报"CUDA driver version is insufficient"，原因和处理思路是什么？**

> 答：宿主机驱动太旧，支持的最高 CUDA 版本低于镜像里 CUDA 运行时的要求。处理：在准备机上下载更新的驱动（同 OS / 内核版本），走离线导入审批后升级驱动；或者换用基于较低 CUDA 版本构建的镜像。根本预防措施是交付前在同构环境做完整预演，并把"驱动版本—镜像版本"写进交付清单。

---

## 延伸阅读

- NVIDIA H100 产品页（规格表）：https://www.nvidia.com/en-us/data-center/h100/
- NVIDIA A100 产品页（规格表）：https://www.nvidia.com/en-us/data-center/a100/
- NVIDIA L40S 产品页（规格表）：https://www.nvidia.com/en-us/data-center/l40s/
- CUDA 兼容性与驱动版本说明：https://docs.nvidia.com/deploy/cuda-compatibility/
- NVIDIA Container Toolkit 安装指南：https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
- vLLM 分布式推理与张量并行文档：https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html

---

> 明日预告：07. 显存估算——参数量、精度、KV Cache、并发与上下文长度，教你一页纸算出"要几张卡"。
