# HCU DeepInfer Plugin

**这是 DeepInfer 的海光 DCU 外置模型插件仓库。** 它把模型在 DCU 上需要的适配独立打包维护。当前支持的模型是 DeepSeek-V4.1-Flash-Channel-FP8。在已配好共享 HCU adapter 和算子库的镜像中，安装本插件，即可通过仓库附带的脚本使用原版 DeepInfer 做离线推理，**无需修改 DeepInfer 源码**。

三部分在推理时各有分工：

- **DeepInfer** 提供推理引擎，负责请求调度并执行生成。
- **共享 HCU adapter** 将 DeepInfer 接到 DCU 设备、HIP 扩展和公共算子库。
- **本仓的模型插件** 负责加载逐通道 FP8 权重，为 DeepSeek 的专家层和草稿模型绑定对应实现。启动脚本会注册插件，各个 worker 在加载引擎时完成绑定。

仓库提供三种离线文本生成示例：主模型独立解码（Base）、草稿模型推测解码（DSpark），以及启用专家负载均衡的推测解码（DSpark + EPLB）。三者都使用 8 张 gfx938 DCU，支持单机八卡和配置了 DeepEP MNVL 的双机四卡。两种部署均为 CP8/EP8，使用 DeepGEMM 计算专家输出、DeepEP 分发和收集 token。

## 快速开始：用 Base 生成一段文本

在配套的 DeepInfer DCU 镜像中，从仓库根目录安装插件。将下面的模型路径改为容器中实际挂载的 Channel-FP8 checkpoint 目录。

```bash
python3 -m pip install -e . --no-deps
cd examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8
MODEL=/models/DeepSeek-V4.1-Flash-Channel-FP8

./deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-base.sh --model-path "$MODEL" --prompt "The capital of France is" --max-new-tokens 32
```

脚本加载模型后使用 greedy 解码，将续写文本打印到终端，然后退出。Base 的每个新 token 都由主模型直接生成，专家保持初始分布。默认配置随脚本加载；模型路径是唯一必填参数。[Base 脚本](examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8/deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-base.sh) · [安装与镜像要求](docs/installation.md)

## 切换解码方式

下面两条命令都在上一步的示例目录执行，沿用同一个 `MODEL`。模型目录需包含配套的三层 DFlash 草稿权重。每个脚本都可以独立启动。

### DSpark：由草稿模型提议，主模型验证

每轮由草稿模型连续提出 5 个 token，主模型一次验证这些提议并接受匹配的前缀。专家分布与 Base 相同。要比较启用推测解码前后的行为，可以用同一条 prompt 和相同生成长度分别运行两个脚本。[DSpark 脚本](examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8/deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-dspark.sh)

```bash
./deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-dspark.sh --model-path "$MODEL" --prompt "The capital of France is" --max-new-tokens 32
```

### DSpark + EPLB：按负载调整专家分布

此模式保留相同的五提议解码，额外配置 8 个冗余专家。DeepInfer 每隔 256 个引擎步，根据最近 64 步的专家负载调整副本分布，让不同设备分担热门专家的计算。[EPLB 脚本](examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8/deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-dspark-eplb.sh)

```bash
./deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-dspark-eplb.sh --model-path "$MODEL" --prompt "The capital of France is" --max-new-tokens 32
```

单个短请求通常走不到重排周期。要观察实际重排，在上述命令末尾加 `--repeat 256`，让同一引擎连续处理请求。DeepInfer 的 INFO 日志中出现 `[EPLB] rearranged:` 时，可以看到本次重排的负载统计和耗时。

## 双机四卡运行

两台机器分别安装带双机 DeepInfer bridge 的 HCU adapter 0.5.22 和本插件，使用相同的模型和模式。复制示例 YAML，将 `hosts.deepinfer.physical_device_count` 设为 4，可按节点填写 `x-node-env` 的网卡参数。两台机器使用相同的 `--dist-init-addr`，分别指定 `--node-rank 0` 和 `--node-rank 1`，脚本在各节点启动四个 worker。

```bash
HCU_CONFIG=/path/to/two-node.yaml ./deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-base.sh \
  --model-path "$MODEL" --node-rank "$NODE_RANK" --dist-init-addr "$DIST_INIT_ADDR"
```

DSpark 和 EPLB 脚本接受相同的双机参数。双机环境和网卡配置见 [安装说明](docs/installation.md#双机-cp8ep8)。

## 配置与运行报告

三个脚本共用[生成入口](examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8/generate.py)和[配置文件](examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8/hcu_adapter.yaml)。调整 HIP 扩展目录时修改 YAML 的 `hosts.deepinfer.artifacts`；调整草稿提议或专家重排的运行参数时查看 `x-presets`。各模式支持的参数组合见[配置说明](docs/configuration.md)。

脚本默认从自身所在目录读取 YAML。要使用自定义配置，复制示例 YAML 并修改所需字段，然后指定副本的绝对路径：

```bash
HCU_CONFIG=/path/to/custom.yaml ./deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-dspark.sh --model-path "$MODEL"
```

每个 worker 将插件加载报告写入当前工作目录下的 `outputs/deepseek-v41-flash/`。单机文件名包含 PID，双机还包含全局 rank。`config` 记录模型策略，`bound` 记录已绑定的模型层。比较两次启动时，可用 `--report-dir` 分别指定报告目录。排查模型加载或算子绑定问题见[排障指南](docs/troubleshooting.md)。

## 仓库导航

| 目录 | 内容 |
|---|---|
| [examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8/](examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8/) | 三种启动脚本、共享的生成入口和 adapter YAML |
| [hcu_quant_plugin/](hcu_quant_plugin/) | 插件注册、权重加载、DeepSeek 模型策略与算子实现 |
| [docs/](docs/README.md) | 安装、配置、开发和验证手册 |
