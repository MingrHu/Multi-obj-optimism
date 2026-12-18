# 文档导航

仓库根目录只保留项目入口和构建配置。详细说明按职责集中在本目录：

| 分类 | 文档 | 维护内容 |
|---|---|---|
| 架构 | [ARCHITECTURE.md](ARCHITECTURE.md) | 分层、数据流、持久化与平台边界 |
| 外部 API | [api/DOE_HTTP_API.md](api/DOE_HTTP_API.md) | 端上调用的唯一 HTTP 协议 |
| 代理模型参数 | [api/SURROGATE_HYPERPARAMETERS.md](api/SURROGATE_HYPERPARAMETERS.md) | 五类代理模型的中文超参数、请求控制字段与参考值 |
| 内部接口 | [api/interface_protocol.md](api/interface_protocol.md) | Python 任务服务协议 |
| 历史索引 | [api/接口参数文档.md](api/接口参数文档.md) | 兼容原中文文件名入口 |
| 后端启动 | [deployment/BACKEND_STARTUP.md](deployment/BACKEND_STARTUP.md) | 本机启动与完整 Demo |
| Docker | [deployment/DOCKER_DEPLOYMENT.md](deployment/DOCKER_DEPLOYMENT.md) | 构建、发布、部署与回滚 |
| 合规 | [compliance/OPEN_SOURCE_DEPENDENCIES.md](compliance/OPEN_SOURCE_DEPENDENCIES.md) | 优化与代理模型模块开源依赖、许可证和交付结论 |
| DEFORM | [deform/DEFORM_KEY_KEYWORDS.md](deform/DEFORM_KEY_KEYWORDS.md) | KEY 关键字与能力映射 |
| 桌面界面 | [Forge-Opt 快速启动](../work_platform/README.md) · [界面说明](ui/DESKTOP_UI.md) | 安装与连接、工作区入口、运行位置与交互约定 |
| 模型研究 | [research/RING_SURROGATE_MODEL_RESULTS.md](research/RING_SURROGATE_MODEL_RESULTS.md) | 三个碾环数据集的代理模型、超参数与定向测试 R² |

## 按改动定位代码和验证入口

| 改动 | 代码入口 | 对应测试 |
|---|---|---|
| HTTP 请求与持久化 | [api](../src/mobo/api)，优化参数校验见 [optimization_validation.py](../src/mobo/api/optimization_validation.py) | [HTTP 和协议示例](../tests/unit/api) |
| 优化规则与算法 | [optimization](../src/mobo/optimization) | [目标库、GA、PPO 与收敛曲线](../tests/unit/optimization) |
| 桌面页面与表格 | [桌面端](../work_platform/mobo_ui)，共享表格见 [tables.py](../work_platform/mobo_ui/tables.py) | [UI 测试](../tests/unit/ui) |
| 本机仿真任务 | [automation](../src/mobo/automation) | [自动化测试](../tests/unit/automation) |
| 分层与质量工具 | [架构说明](ARCHITECTURE.md)、[质量检查入口](../tools/README.md) | [分层契约](../tests/unit/test_architecture.py)、[工具测试](../tests/unit/tools) |

待评估方案见[代理模型工作台](plans/surrogate_workbench.md)。独立求解器见[部署说明](deform/DEFORM_KEY_KEYWORDS.md#tc18-独立部署检查)和[验收范围](plans/isolated_solver.md)。
