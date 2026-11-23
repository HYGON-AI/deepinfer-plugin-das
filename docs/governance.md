# 职责治理与组合契约

本文用于判断实现归属、加载顺序及验收状态，参考 SGLang 插件方法库并适配 DeepInfer。

## 归属与部署

| 行为 | 归属 |
|---|---|
| DeepInfer 参照平台已有、HCU 缺失的 ABI/设备/vendor 行为 | adapter |
| DeepInfer 尚无的量化格式、融合、模型执行策略 | plugin |
| 底层库缺失或错误 | 向 vendor 提交契约与复现；临时实现单独登记 |
| 两类行为同时涉及 | 两仓分别实现，固定组合验收 |

SGLang 已有某能力不等于 DeepInfer 已有，不能仅据此把实现全部归到 adapter。两仓可同时部署。plugin 可以直接使用 vendor，但仍应登记最终实现、目标和所有权。

## 绑定和回退

优先使用目标版本已有的安全接缝；没有时记录 rebind 对象、签名、版本范围和旧别名处理。保存的原函数必须是安装当时的有效函数，可能已被 adapter 包装。回退不能跳过 adapter 直接恢复未经适配的官方函数。

一个目标的最终提供者应明确，多个包装层须记录顺序；重复安装要幂等或明确拒绝冲突。配置变化通过新进程生效，不在已 capture 的进程中切换 provider。

模块和类的 rebind 通过 integrations.bindings.bind 登记到共用 adapter 的 replace API，保存原提供者并检测 target 所有者冲突。模型实例的权重、缓存与方法准备继续记入 plugin 加载报告；判断实际路径需同时核对安装后的 registry overrides、模型报告和 prof，不能使用 plugin 安装前的 adapter dump 代替最终状态。

## 分层和配置

张量计算保持在 kernels 层，公共内核不依赖 DeepInfer 模型类；框架对象翻译和绑定在集成层完成。配置字段集中管理，记录所有者、默认、适用模式、显式覆盖和失败行为。vendor 版本 pin 是兼容合同，修改须重新核验。

## 状态与证据

| 状态 | 含义 |
|---|---|
| pending | 尚待实现或验证 |
| implemented | 实现、入口及适用契约已核验，未必完成模型验收 |
| verified | 指定版本、配置和负载的验证完成 |
| blocked | 缺少具体依赖/接口/资源，记录解除条件 |
| excluded | 有来源依据和接受条件，明确不迁入的能力 |
| not-applicable | 此能力明确不支持该组合，给出理由 |

采用 official + adapter + plugin 的固定组合验证。纯 official 或 official + plugin 只在声明支持时要求执行；当前插件依赖 adapter，不能声称独立运行。历史数值与性能结果不晋级未测特性。验证矩阵与状态用法见[验证规范](validation.md)。

## 共用 adapter 版本

当前代码面向统一 adapter-das 的 DeepInfer bridge。开发规约以该仓为主，参考 hcu-sglang-plugin 的文档组织作补充。模块/类覆盖通过 adapter 的 `replace` API，重复 owner 冲突应报错；安装失败后换新 worker，不在半安装状态继续运行。
