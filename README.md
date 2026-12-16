# AIHT2027 课题 3.5 · 面向 Agentic 负载的高保真 vLLM Simulator 与推理成本优化

魔搭 AI 公开赛 2027（AI Hackathon Tour 2027）参赛仓库，官网：https://modelscope.cn/active/AIHT2027

- 方向：方向三 · 推理经济性
- 课题代码：3.5
- Mentor：Jiangyun Zhu（vLLM Core Maintainer）

## 当前状态（2026-12-15 立项）

- [x] 本仓已按课题建立，官网课题信息已核对（见文末来源）。
- [x] 本地标准库环境探针和单元测试可跑，只报告缺件，不冒充完成。
- [ ] 核心原型、真实数据、真实硬件验证均未开始，具体阻塞见下方和 `RESEARCH.md`。
- [x] 2026-12-16 最小原型已落地：事件级步进调度 + 5 参数成本模型 + c_recompute 最小二乘拟合/误差报告（`src/event_simulator.py`、`src/cost_model.py`）；`python3 scripts/run_demo.py` 生成 `results/demo.json`（合成 + Weka 头样本各一遍）。无真实 GPU 日志时拟合为演示，参数未标定，详见 RESEARCH 末尾「本轮实测」。

## 快速开始

只依赖 Python 标准库，不需要虚拟环境。先跑探针看本机缺什么：

```bash
# 单元测试（预期输出: Ran 3 tests ... OK）
python3 -m unittest discover -s tests -v

# 环境探针：逐项报告包、命令、数据路径和 GPU 工具的缺件情况
python3 src/env_probe.py

# 把探针报告存盘
python3 src/env_probe.py --output results/env_probe.json
```

## 课题要点（官网摘要）

复用 vLLM 的调度与缓存逻辑，回放多轮请求，并用真实服务校准延迟、吞吐和成本预测，验证至少一项配置优化。

## 计划方法

要回答的问题：

- 仿真器预测与真实服务的延迟/吞吐误差有多大？
- 误差主要来自调度、缓存还是通信假设？
- 用仿真找到的配置优化在真实服务上是否仍成立？

第一步（不依赖大算力也能先做的）：

- 先固定轨迹格式和基线配置
- 实现回放并报告仿真-实测误差原因
- 只把通过真实服务复验的优化写进结论

## 验收判据

- [x] `python3 -m unittest discover -s tests -v` 输出 `OK`。
- [x] `python3 src/env_probe.py --output results/env_probe.json` 能生成报告（缺件如实列出）。
- [ ] 核心原型在真实数据或真实硬件上跑通，并有同口径对照数字。
- [ ] 全部结论能由仓库里的命令和原始结果复跑得到。

## 阻塞与所需资源

- 真实服务校准需要 GPU 运行 vLLM；离线回放可先行

探针会按 `topic_config.json` 逐项检查所需 Python 包、系统命令和本地数据路径，缺什么看探针输出，不凭印象判断。

## 赛程时间（官网公布）

- 报名截止：2027 年 1 月 10 日 18:00（北京时间），滚动初筛。
- 立项实战：初筛通过后至 2027 年 3 月上旬，期间与 Mentor 推进，并在魔搭社区与 GitHub 提交最终代码、模型/数据集、demo、复现说明、实验结果。
- 格造社合作专区课题因算力支持安排不同而单设专区，仍按赛事统一标准参评（见官网说明）。

## 来源说明

- 课题、Mentor、赛程来自赛事主页 https://modelscope.cn/active/AIHT2027（2026-12-14 读取）。
- 本仓为原创标准库探针实现，没有复制外部代码；后续引用上游实现会在此登记并固定版本。

## 许可证

MIT，见 `LICENSE`。
