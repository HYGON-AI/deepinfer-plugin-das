# HCU DeepInfer Plugin

**这是 DeepInfer 的 HCU 外置模型插件。** 安装本插件并使用配套 adapter，即可在原版 DeepInfer 上运行 DeepSeek-V4.1-Flash-Channel-FP8，**无需修改 DeepInfer 源码**。

共享 adapter 负责运行环境接入，本插件负责模型权重加载和模型执行策略。

**Base、DSpark 和 DSpark + EPLB 均已完成真实文本生成。** 启用 EPLB 时，主模型和草稿模型完成了专家重排，重排后继续完成了新的生成请求。

## 快速开始：用 Base 生成一段文本

在配套镜像中，从仓库根目录安装插件。将下面的模型路径改为实际挂载的 Channel-FP8 checkpoint 目录。

```bash
python3 -m pip install -e . --no-deps
cd examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8
MODEL=/models/DeepSeek-V4.1-Flash-Channel-FP8

./deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-base.sh --model-path "$MODEL" --prompt "The capital of France is" --max-new-tokens 32
```

脚本加载模型后使用 greedy 解码，将续写文本打印到终端，然后退出。Base 的每个新 token 都由主模型直接生成，专家保持初始分布。默认配置随脚本加载；模型路径是唯一必填参数。[Base 脚本](examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8/deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-base.sh) · [安装与镜像要求](docs/installation.md)

## 切换解码方式

下面两条命令都在上一步的示例目录执行，沿用同一个 `MODEL`。模型目录需包含配套的草稿权重。每个脚本都可以独立启动。

### DSpark：由草稿模型提议，主模型验证

草稿模型提出候选 token，主模型验证并接受匹配的前缀。[DSpark 脚本](examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8/deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-dspark.sh)

```bash
./deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-dspark.sh --model-path "$MODEL" --prompt "The capital of France is" --max-new-tokens 32
```

### DSpark + EPLB：按负载调整专家分布

在推测解码过程中，DeepInfer 根据专家负载重新分布专家副本。[EPLB 脚本](examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8/deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-dspark-eplb.sh)

```bash
./deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-dspark-eplb.sh --model-path "$MODEL" --prompt "The capital of France is" --max-new-tokens 32
```

要观察专家重排，见[启动与日志检查](docs/installation.md#检查接入是否生效)。

## 双机启动

三种模式共用同一套双机启动参数。[双机启动说明](docs/installation.md#双机启动)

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
