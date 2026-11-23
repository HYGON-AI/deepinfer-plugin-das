# 模型与层结构整理（2026-11-02）

参考仓库：maxiaobetter/sglang-plugin-das，main `c1673ae347794e615d397d06e33debb97e241b75`。
本轮基于已推送的 plugin `1c83d2e`，独立于正在进行的 CP/视觉性能工作区。

## 实现

- `integration.py` 保留公开入口和安装失败锁存。
- `models/deepseek_v41/hooks.py` 承接安装/换绑及幂等状态，`model.py` 承接模型准备与报告。
- `methods.py` 移到 `layers/channel_fp8.py`，内部导入同步迁移，没有保留空别名壳。
- 包根提供轻量 `register()`，保留现有 bootstrap 与 install 公共入口。
- setuptools 元数据包含 JIT 源码、指纹和许可证资源；外部固定依赖继续由部署准备。

采用参考仓库的职责划分，不复制 SGLang HookRegistry 或自动发现机制。数值 kernel、配置默认、source pin、绑定顺序和 adapter registry namespace 保持不变。移动后的报告仍从包根收集源码哈希。

## 验证范围

执行项目 Python 3.12 L0/AST、diff 检查、轻量入口检查和离线 wheel 内容检查。
迁移函数按 AST 比较，允许导入位置、包根计算和报告提供者路径的显式变化。
没有新增单测、启动 GPU 或宣称模型验收完成。正在主工作区进行的性能修改需随后移植到新模型 hooks 路径。
