# DeepInfer Plugin DAS

**这是 DeepInfer 的 HCU 外置模型插件。** 安装本插件并使用配套 adapter，即可在原版 DeepInfer 上运行 DeepSeek-V4.1-Flash-Channel-FP8，以及 DeepSeek-V4.1-Flash Channel-INT4-w4a8，**无需修改 DeepInfer 源码**。

共享 adapter 负责运行环境接入，本插件负责模型权重加载和模型执行策略。

**DeepInfer `a679bb8` 已跑通 Base、DSpark、DSpark + EPLB 和 Vision。** 三种生成模式均完成了真实文本请求。启用 EPLB 时，主模型和草稿模型完成专家重排，随后继续生成。Vision 完成了单图和双图问答，交换图片顺序后，答案随第二张图变化。[配套运行环境](docs/installation.md#运行环境)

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

## Vision 图文问答

Base 已跑通单图和双图问答。沿用 Base 的模型和配置，在 [generate.py](examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8/generate.py) 初始化 `llm` 后，用下面的代码替换 `try` 中的文本生成逻辑。

```python
from pathlib import Path

from PIL import Image

image_path = Path("/path/to/food.jpg")
with Image.open(image_path) as image:
    image_size = image.size

outputs = llm.generate(
    prompts=["<｜deepseek_image｜>\nQuestion: What food is shown?\nAnswer: The food is"],
    sampling_params=SamplingParams(temperature=0, max_tokens=16, seq_seed=0, first_n_token_no_eos=1),
    use_tqdm=False,
    multi_modal_data=[{"image_bytes": [image_path.read_bytes()], "image_sizes": [image_size]}],
)
print(outputs[0])
```

运行 Base 启动脚本即可输出答案。每张图对应一个 `<｜deepseek_image｜>` 占位符。传入多张图时，按占位符出现的顺序填写 `image_bytes` 和 `image_sizes`，尺寸用 `(宽, 高)`。

## 双机启动

三种模式共用同一套双机启动参数。[双机启动说明](docs/installation.md#双机启动)

## 配置与运行报告

三个脚本共用[生成入口](examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8/generate.py)和[配置文件](examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8/hcu_adapter.yaml)。调整 HIP 扩展目录时修改 YAML 的 `hosts.deepinfer.artifacts`；调整草稿提议或专家重排的运行参数时查看 `x-presets`。各模式支持的参数组合见[配置说明](docs/configuration.md)。

脚本默认从自身所在目录读取 YAML。要使用自定义配置，复制示例 YAML 并修改所需字段，然后指定副本的绝对路径：

```bash
HCU_CONFIG=/path/to/custom.yaml ./deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-dspark.sh --model-path "$MODEL"
```

每个 worker 将插件加载报告写入当前工作目录下的 `outputs/deepseek-v41-flash/`。单机文件名包含 PID，双机还包含全局 rank。`config` 记录模型策略，`bound` 记录已绑定的模型层。比较两次启动时，可用 `--report-dir` 分别指定报告目录。排查模型加载或算子绑定问题见[排障指南](docs/troubleshooting.md)。

## Channel-INT4-w4a8

BW100 没有 FP8 计算单元时，使用 compressed-tensors 的 Channel-INT4-w4a8 checkpoint。该路径与 Channel-FP8 互斥，当前只提供 eager、NEXTN 0 的加载和短文本生成。

```bash
cd examples/deepinfer/deepseek-v4.1-flash-channel-int4/cp8-ep8
MODEL=/models/DeepSeek-V4.1-Flash-1214-Channel-INT4-w4a8

./deepinfer-deepseek-v4.1-flash-channel-int4-cp8-ep8-base.sh --model-path "$MODEL" --prompt "1+1=" --max-new-tokens 8
```

Engram 表放主机，`max_model_len` 默认 32768。gfx936 示例配置关闭 LightOp paged FP4 metadata。接入范围和未完成项见[历史记录](docs/history/2026-12-22-channel-int4.md)。

## 仓库导航

| 目录 | 内容 |
|---|---|
| [examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8/](examples/deepinfer/deepseek-v4.1-flash-channel-fp8/cp8-ep8/) | Channel-FP8 三种启动脚本、共享的生成入口和 adapter YAML |
| [examples/deepinfer/deepseek-v4.1-flash-channel-int4/cp8-ep8/](examples/deepinfer/deepseek-v4.1-flash-channel-int4/cp8-ep8/) | Channel-INT4 eager 启动脚本、生成入口和 adapter YAML |
| [hcu_quant_plugin/](hcu_quant_plugin/) | 插件注册、权重加载、DeepSeek 模型策略与算子实现 |
| [docs/](docs/README.md) | 安装、配置、开发和验证手册 |

## 许可证

本仓库采用 [Apache-2.0](LICENSE) 许可证发布。继承或适配自第三方开源项目的源码声明与许可副本见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 [licenses/](licenses/)。
