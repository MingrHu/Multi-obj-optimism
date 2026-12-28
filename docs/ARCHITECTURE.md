# 架构说明（ARCHITECTURE）

本文档描述 `mobo` 包的分层结构、桌面界面接入、数据流、原子能力层机制、路径与日志策略，
以及平台边界。

## 分层总览

根目录 `work_platform/` 是独立的 PySide6 表现层，不属于后端 `mobo` 单包，也不承载业务或算法逻辑。
它通过 `mobo.automation` 调用本机 DEFORM 流程，通过 DOE HTTP API 调用采样、训练、推理与优化；
因此界面可单独迭代，而既有算法函数体和外部 HTTP 协议保持不变。界面细节见
[`DESKTOP_UI.md`](ui/DESKTOP_UI.md)。

```
                         ┌───────────────────────────┐
                         │        mobo.cli           │  命令行入口
                         │  ga / rl / surrogate /    │  （install_stdout_redirect）
                         │  ring_roundness / demo    │
                         └─────────────┬─────────────┘
                                       │ 调用
        ┌──────────────┬───────────────┼───────────────┬──────────────┐
        ▼              ▼               ▼               ▼              ▼
┌──────────────┐ ┌───────────┐ ┌───────────────┐ ┌──────────────┐ ┌────────────┐
│  surrogate   │ │optimization│ │extraction /   │ │  automation  │ │  （复用）  │
│              │ │           │ │ replacement   │ │              │ │            │
│  代理模型    │ │  ga / rl   │ │  原子能力层   │ │ DEFORM 流水线│ │            │
└──────┬───────┘ └─────┬─────┘ └───────┬───────┘ └──────┬───────┘ │            │
       │               │               │                │         │            │
       └───────────────┴───────────────┴────────────────┴─────────┘            │
                                       │                                         │
                                       ▼                                         │
                         ┌───────────────────────────┐                          │
                         │        mobo.common        │◄─────────────────────────┘
                         │   paths（集中式路径）      │
                         │   logging（全局日志）      │
                         └───────────────────────────┘
```

对外系统不直接依赖 CLI 或历史算法类，而是通过 `mobo.api` 的 Flask HTTP 服务调用
DOE 聚合服务。路由层位于 `api.handler`，实际处理层位于 `api.service`，每个 DOE 的
样本、模型、训练与优化信息统一落盘到 `data/doe_tasks/<id>`。详细协议见
[`DOE_HTTP_API.md`](api/DOE_HTTP_API.md)。

- **common**：最底层基础设施，被其余所有子包依赖。
- [依赖方向测试](../tests/unit/test_architecture.py) 检查静态导入：后端独立于 Qt 与桌面包，
  `common` 独立于业务子包，优化模块独立于 HTTP 和本机仿真编排。桌面端通过 HTTP 客户端访问 DOE 服务。
  桌面共用的可编辑表格与虚拟结果表位于 [tables.py](../work_platform/mobo_ui/tables.py)。
- **surrogate / optimization / extraction / automation**：业务子包。
  - `automation.config.DeformConfig` 复用 `extraction.deform_targets` 的提取函数。
  - HTTP 聚合流程中的 `optimization` 从同一 DOE 指定训练轮次加载模型；不同 DOE 和不同轮次不共享模型目录。
- **cli**：仅编排各子包的入口，是唯一会调用 `logger.install_stdout_redirect()` 的层。

## 目录与模块

| 子包 | 模块 | 职责 |
|---|---|---|
| `common` | `paths.py` | 集中式路径解析（包括 `DOE_TASKS_DIR/AUTO_SINGLE_DIR/AUTO_MULTI_DIR/AUTOMATION_TEMPLATES_DIR`）+ 环境变量覆盖 |
| `common` | `tc18_control.py` | TC18 固定合模间距、初始参考点间距及标准模具几何边界 |
| `common` | `ring_control.py` | GH4169单梯形面积、严格停止阈值及历史输入兼容常量 |
| `common` | `logging.py` | `GlobalLogger` 单例；显式 stdout 重定向 |
| `common` | `task_store.py` | 任务状态持久化（默认 `data/tasks/<id>/state.json`，支持命名状态文件），三流程共用；`history` 完整记录阶段转移（只追加不覆盖），`resolve_req` 三路解析续跑参数（记录 > 传入 > 报错） |
| `surrogate` | `common.py` | 数据加载/划分/标准化、指标、`save_model`、`Time`、DNN 构建 |
| `surrogate` | `artifacts.py` | 训练时将各输出的模型和标准化器复制到指定快照目录，HTTP 推理、NSGA-II 与 PPO 按输出读取。优先读取 joblib 模型，读取 Keras 模型时才导入 Keras。旧模型包可按调用方指定的目标回退到同目录的标准化器。 |
| `surrogate` | `hyperparameters.py` | 五类模型的参数元数据、默认值合并、类型/范围及关联约束校验 |
| `surrogate` | `families.py` | 维护 DOE 协议编号、模型族名与历史训练入口下标的对应关系，供 HTTP、训练与默认交叉验证模型列表共用。 |
| `surrogate` | `dnn/polynomial/svr/random_forest/kriging.py` | 五种代理模型训练入口 |
| `surrogate` | `dnn_process.py` | DNN 输出目标独立子进程调度；单进程单计算线程，取消或失败时终止并回收子进程 |
| `surrogate` | `interface.py` | `Doe_surrogateModel` 统一训练接口 |
| `surrogate` | `evaluate.py` | `SurrogateModelEvaluator` K 折交叉验证与报告；模型族串行、输出目标线程池并行、单目标各折串行 |
| `surrogate` | `service.py` | `train_surrogate`/`query_model_status`：`model_id` 主键，req/resp 落盘 |
| `api` | `app.py` / `handler.py` / `service.py` / `readiness.py` | Flask 应用、运行依赖预加载、HTTP 路由、按字段取数及 DOE 聚合处理层 |
| `api` | `store.py` / `runtime.py` | DOE 独立目录持久化与后台任务中止控制；服务启动时将失去运行线程的优化瞬态记录收敛为已停止 |
| `api` | `optimization_validation.py` | 优化请求的模型、目标、约束、设计变量与算法参数校验。服务层负责选择训练轮次及启动任务。 |
| `optimization/ga` | `problem.py` | `SurrogateOptimizationProblem`（pymoo 批量问题；整代代理模型预测并缓存重复候选解）|
| `optimization/ga` | `operators.py` | `AdaptiveSBX` 自适应交叉、Pareto 结果读写 |
| `optimization/ga` | `run.py` | `NSGA2_run` 运行入口 |
| `optimization` | `objective_library.py` | 维护固定目标函数形式目录（`min/max/target/interval`）、分层变量表达式生成、按优化模式的标量加权/Pareto 向量方案编译与物理偏差计算，供 HTTP、桌面端、NSGA-II 与 PPO 共用。 |
| `optimization/rl` | `env.py` | `ForgingEnv`（Gymnasium 环境）|
| `optimization/rl` | `run.py` | `train_and_optimize`（PPO）|
| `optimization` | `service.py` | `run_optimization`/`query_optimization_status`：`opt_` 主键，参数化 NSGA-II 与结果落盘 |
| `optimization` | `convergence.py` | 任务局部过程观测上下文，记录最佳加权目标、固定尺度参考点的HV和PPO回合奖励，原子保存轮次单条曲线，不改变优化计算 |
| `optimization/ga` | `parameterized.py` | 由协议装配 NSGA-II，输出任务级 TSV 解集；历史 `NSGA2_run` 保持不变 |
| `extraction` | `base.py` / `registry.py` | 原子能力层类型与注册/分派 |
| `extraction` | `deform_targets.py` | DEFORM 目标提取原子函数（`_extract*`）|
| `extraction` | `ring_roundness.py` | 碾环截面圆度纯函数 + `extract_ring_roundness` 适配器 |
| `replacement` | `base.py` / `registry.py` | 工艺参数替换原子能力类型与按参数名注册/分派 |
| `replacement` | `deform_parameters.py` | DEFORM 普通关键字与 MOVCTL 控制点块替换原子函数 |
| `automation` | `config.py` | `DeformConfig` 关键字/对象/目标函数映射 |
| `automation` | `sampling.py` | LHS / 全因子采样（纯逻辑）|
| `automation` | `keyfile.py` | KEY 文件文本处理：格式化、路径派生、`generate_key_files`（纯逻辑）|
| `automation` | `template_store.py` | 单/多工步用户任务模板的校验、版本化 JSON 持久化、唯一性检查与增删改查 |
| `automation` | `solver_snapshot.py` | 建立用户级运行快照、锁定指定引擎、记录控制器子进程，目录由 `common.paths.forge_runtime_dir()` 提供 |
| `automation` | `solver.py` | DEFORM 子进程驱动（KEY↔DB）与 `DeformSolver` 求解调度；前处理器调用使用跨进程锁，文件占用时有限重试，默认环境非零退出码判失败。独立模式由 `solver_runtime.py` 校验并暂存 TC18 程序，V11 ARM 返回 0xFFFFFFFF 时仍须验证本轮 DB 更新及正常结束日志。进度文件分开记录求解、校验和提取状态，证据不足时暂停该工况的自动重算 |
| `automation` | `extract.py` | 结果 DB→KEY 逐步导出与数据集提取编排 |
| `automation` | `dataset_format.py` | 提取数据集无表头 TSV：固定20字符右对齐、向零截断保留6位小数；超宽拒绝写入，不截断整数位 |
| `automation` | `incremental.py` | 可选的边求解边提取检查点；按样本序号幂等保存数据行并原子重建数据集，支持并发乱序完成和宕机续跑 |
| `automation` | `pipeline.py` | `TaskStatus`（枚举）/ `ForgingTask` 三阶段状态机 / `generate_sample_file` |
| `automation` | `service.py` | 任务级服务函数：state.json 落盘 + 仅凭 task_id 从磁盘重建续跑 |
| `automation` | `multi_operation.py` / `task_collection.py` | 多工步换模、恢复、参数化 KEY 预生成与可导入任务集合 |
| `automation` | `ring_placement.py` | TC4 自适应辊位、接触重建、网格间隙和装配 DB 回读校验 |
| `utils` | `sample_recovery.py` | 按单工步任务参数定义，从参数化输入 KEY 反向恢复无表头 TSV 样本文件 |

## 数据流

```
参数范围 ──(采样 automation.sampling: LHS/Full)──► 样本 smp.txt
                                            │
                              (automation.ForgingTask: 生成 KEY → 转 DB → 求解)
                                            ▼
                                     DEFORM 结果 DB/KEY
                                            │
                    (extraction: 按 workpiece_type/target 选择提取器)
                                            ▼
                                   数据集（共享 X + 多个 Y 目标值）
                                            │
                (surrogate: 按输出独立选择候选模型/超参数并保存模型 + scalers)
                                            ▼
                    doe_tasks/<doe_id>/training/runs/<run_id>/models/*
                                            │
           (用户逐输出选择候选模型并保留各自 X/Y 标准化器)
                                            │
                    (optimization: GA / RL 加载该轮次按输出选定的模型与标准化器)
                                            ▼
                          Pareto 前沿 / RL 解集（data/*.txt, *.png）
```

## HTTP 聚合与结果协议

DNN 正式训练按输出目标启动独立 Python 子进程，默认并发数为输出数、可用逻辑 CPU 数一半和8的
最小值，至少为1。服务端环境变量 `MOBO_DNN_MAX_WORKERS` 可设置正整数并发上限；每个子进程
的 TensorFlow、OpenMP 和 BLAS 计算线程固定为1。完整数据划分、超参数和 `scaler_y_<index>`
索引保持一致，模型仍保存到调用方指定的轮次目录。HTTP 中止信号由父线程读取并终止所有当前
训练子进程；目标失败同样清理其他子进程并将训练标记为失败。K 折评价仍由现有评价器负责。

外部系统通过 `mobo.api` 访问 DOE 聚合服务，不直接读取 CLI 输出或底层任务目录。一个
`data/doe_tasks/<doe_id>/doe.json` 聚合样本、训练、模型、推理和优化状态；训练与优化在
后台线程执行，路由层保持轻量。

Flask/Gunicorn worker 在接受请求前通过 `api.readiness` 一次性加载采样、代理模型训练
与评价、推理、遗传优化和强化学习所需的运行模块；加载失败会阻止 worker 启动。
`GET /health` 按能力返回依赖就绪状态，Docker 健康检查仅在这些依赖全部可用时通过。
具体模型文件、数据集和 DEFORM 外部程序不在启动检查中加载或执行。

- 样本、演示训练数据集和参数化 NSGA-II 解集均以无表头 TSV 落盘。
- `sample.columns`、`training.dataset.all_var_list` 和
  `optimization.result.task_info.result_columns` 分别记录文件列顺序。
- 推理可通过 `training_run_id` 与 `model_id` 精确选择历史模型；响应按请求的 `fields` 返回预测值和
  服务端总耗时、模型加载耗时、纯预测耗时及单样本耗时，同时在 `inference.values` 保存最近一次完整目标结果。
- `GET /api/v1/hust/doe/data/get` 根据 `id`、`resource_id` 和重复的 `fields` 参数读取指定列，
  `resource_id` 是服务端维护的 `tos-xxxxx` 不透明索引，端上无需访问或解析服务端文件路径。
- HTTP 唯一协议入口是 [`DOE_HTTP_API.md`](api/DOE_HTTP_API.md)；Python 内部任务接口记录在
  [`interface_protocol.md`](api/interface_protocol.md)。
- `GET /api/v1/hust/doe/optimize/process` 按 DOE 的 `id` 与可选 `run_id` 查询
  所绑定训练轮次下 `optimizations/<run_id>/convergence.json` 中的一维数组 `x` 和 `y`，三种模式均为单条曲线；
  运行中原子更新，完成、中止或失败后保留，路径不暴露给客户端。单目标记录最佳可行
  加权目标，多目标记录当前可行前沿的HV，采用训练目标标准化尺度及第一代确定的固定参考点；
  PPO按已完成训练回合数记录最近100回合的平均累计奖励，方向由 `direction` 指明。

## 质量与安全流水线

- `tools/quality_score.py` 汇总 Radon、Ruff、Vulture、pytest-cov 与文档检查，生成本地
  100分制趋势报告；第三方包仍由开发依赖管理。
- `.github/workflows/quality.yml` 执行测试、覆盖率、复杂度门禁和评分。
- `.github/workflows/security.yml` 执行 Semgrep CE 与 pip-audit 扫描。
- `.github/workflows/scorecard.yml` 生成 OpenSSF Scorecard 并上传 SARIF。
- `.github/dependabot.yml` 定期检查 Python、Actions 与 Docker 依赖更新。

安全扫描和 OpenSSF 分数不并入本地工程质量总分，避免把不同风险维度压缩成不可解释的
单一指标。

## 原子能力层机制（extraction）

上游按 `(workpiece_type, target_name)` 请求提取能力，注册表返回一个
`ExtractorSpec`，调用方据 `spec.kind` 选择调用约定：

- **`key_lines`**：`fn(all_lines: list[list[str]], obj: str, in_progress: bool) -> str`
  —— 对应 DEFORM 目标提取（`_extractMaxStress/_extractMaxLoad/_extractGrainStdv`）。
- **`key_file`**：`fn(key_path, **kwargs) -> float`
  —— 对应碾环圆度 `extract_ring_roundness`。

关键设计：

- 键为 `(workpiece_type, target_name)`；`resolve()` 在工件专属提取器缺失时**回退到
  通用工件**（默认 `generic`），实现「根据上游传入的工件类型选择抽取函数」。
- 内置注册在 `extraction/__init__.py` 完成；新增能力用
  `registry.register_fn(...)` 或 `@registry.register(...)`，**无需改动底层提取函数体**。
- `DeformConfig.TAR_FUNC` 仍直接引用同一批提取函数，保证 `automation` 流水线零改动；
  registry 作为统一对外原子层与之并行存在。

## 工艺参数替换原子能力（replacement）

`automation.keyfile` 只负责 KEY 文件读写、样本参数组装和能力路由。具体文本修改位于
`replacement.deform_parameters`，注册表按参数名返回两类能力：

- **`line`**：匹配 KEY 关键字与对象 ID，替换普通参数行；
- **`document`**：处理跨多行或多个参数共同决定的结构，例如根据上下界缩放完整
  `MOVCTL` 控制点块。

新增参数类型时实现独立函数并在 `replacement/__init__.py` 注册，无需修改 KEY 生成流程。

TC4 三工步联合采样使用 `task_collection.TC4_THREE_STAGE`，按工步分别设置坯温、辊温和进给速度。
TC4 装配模式使用工作区内的恢复状态，校验模板与样本摘要。换模前后检查方法见
[TC4 换模](deform/DEFORM_KEY_KEYWORDS.md#tc4-三工步装配)。

原六列任务由 `task_collection.TC4_RING_MULTI_TASK_1` 定义。
工步1不含参数绑定，预生成时字节复制；工步2、3将一个模具温度样本值
展开到所有模具对象。`prepare_keys()` 只验证参数到 KEY 的映射，不调用 DEFORM。

7075 和 GH4169 碾环单工步任务分别由 `task_collection.RING_7075_SINGLE_TASK_1` 与
`task_collection.GH4169_RING_SINGLE_TASK_1` 定义，复用
`ForgingTask` 的 KEY 生成、求解与提取流水线。一个 `ring_die_temperature` 样本值通过
文档级替换原子能力同步修改对象 2～5 的 NDTMP 实际初温，REFTMP 保留模板值；GH4169 模板保留其自带的 GRNDAT 晶粒模型，
初始和平均晶粒尺寸均为 50 μm；`material_fill` 是尚未确定计算方法的目标占位符。
GH4169 使用总面积14.513 mm的四点单梯形，SMAX为14.5001 mm，取消末端补进；
DTMAX保持不变。求解结束及结果提取前重新导出终态，严格校验正向实际行程达到14.5001 mm，
TMAX设为梯形终点，NSTEP按时间缩放增加；拒绝旧运动曲线与耗尽时间/步数上限的结果。默认工作区使用trapezoid_v3后缀。
未达标工况不记为完成。默认六个输入的列顺序、范围及精确 KEY 修改规则见
[DEFORM_KEY_KEYWORDS.md](deform/DEFORM_KEY_KEYWORDS.md#gh4169-六参数任务2026-10-27)。
7075 任务 ID 为 `7075-ring-single-task-1`，模板位于
`data/keyfile/7075_ring_single_task_1/7075.KEY`，默认工作区为
`data/AUTO/single/7075_ring_single_task_1`。模板数据由各部署环境自行提供，不随 Git 同步；
部署时须确保目录名和 KEY 文件名与上述路径一致。材料命名统一不改变模板中的数值参数，
现有晶粒参数仍需经 7075 材料试验标定后才能用于真实材料预测。
结果提取不再要求调用方提供最大步数：终态目标用空步号导出 DB 最新结果集；全过程目标
先从 DEFORM 的 `Step Numbers` 查询 DB 实际保存步号，再逐帧导出。多工步全过程目标从
各工步 checkpoint DB 提取，因此启用这类目标时必须保留工步检查点。

桌面工作台把上述代码内定义作为只读预设，并通过 `automation.template_store` 管理用户模板。
用户模板与求解任务状态分离，保存到 `data/AUTO/templates/<task_id>.json`；保存与实际运行前都会
校验任务 ID/名称、KEY 文件、已注册参数能力、对象、上下界、工步引用和目标提取能力。模板服务
属于本机 DEFORM 自动化层，不通过 DOE HTTP API，也不把本机 KEY 路径发送到容器后端。

## 路径集中化

所有路径统一由 `mobo.common.paths` 提供，取代旧代码中的 `../../data/...` 相对路径与
`os.chdir`、以及 macOS/Windows 硬编码绝对路径：

- `PROJECT_DIR` 通过向上查找含 `pyproject.toml` 或 `data/` 的祖先目录推导（比硬数层数稳健）。
- 支持环境变量覆盖：`MOBO_PROJECT_DIR`、`MOBO_DATA_DIR`。
- 函数改造仅限「默认参数/路径来源」，算法体保持 byte-for-byte 不变。
- 运行时工作区分为 `data/AUTO/single/<task>` 和 `data/AUTO/mult/<task>`。
- 用户创建的单/多工步模板统一保存在 `data/AUTO/templates/`，任务 ID 和显示名称均不得与
  内置模板或其他用户模板重复；删除模板不删除已有样本、KEY、DB 和结果目录。
- 多工步样本按工步归档产物：`runs/<sample>/op<n>/` 内集中保存
  `<模板名>_parameterized.KEY`、`result.DB`、`terminal.KEY`、`checkpoint.DB`、
  DEFORM 日志及换模 KEY；下一工步从前一工步 DB 副本继续计算。
- 多工步可通过 `sample_start` 与 `sample_end` 只处理完整采样 TXT 的指定行范围；
  范围使用从 0 开始、结束下标不包含的全局样本编号，因此不同机器生成的
  `runs/<sample>/` 可以无冲突汇总。分片状态文件使用
  `state_<start>_<end>.json`、`multi_operation_state_<start>_<end>.json` 和
  `incremental_dataset_<start>_<end>.json`，分别隔离任务请求、逐工步恢复状态和增量提取状态；
  三者均记录或引用同一分片范围。默认完整范围仍使用历史无后缀文件名。
- 同一分片的 `run()` 使用 `<multi_operation_state>.run.lock` 跨进程互斥；重复启动会明确报错，
  防止两个进程同时求解相同 DB 或覆盖同一恢复状态。不同分片可以并行求解，但所有
  `DEF_PRE_64` 操作仍通过机器级文件锁串行，避免 DEFORM 前处理器争用内部资源。
- 任务状态集中在 `data/tasks/<task_id>/`：`state.json` 或多工步分片对应的
  `state_<start>_<end>.json` 记录任务阶段，多工步的 `multi_operation_state.json` 记录
  逐样本/逐工步恢复状态，单工步的
  `process_info.json` 记录逐 DB 求解进度；启用增量数据集后，
  `incremental_dataset.json` 记录逐样本提取状态与数据行。`AUTO` 只保存样本、DB、KEY
  和结果数据。
- HTTP 层以 `data/doe_tasks/<doe_id>/doe.json` 作为聚合状态入口。当前数据配置保存在
  `dataset/`；每次训练写入 `training/runs/<training_run_id>/`，其中包含本轮数据副本、模型、
  逐输出组合模型、标准化器、内部状态、完整训练结果和最佳模型索引；每次优化写入所绑定训练轮次的
  `optimizations/<optimization_run_id>/`，包含内部状态、结果表与结果元数据。不指定训练轮次时使用
  最近完成的训练轮次，显式指定时只读取该轮模型。
  HTTP 聚合流程通过任务局部工作区调用底层服务，不在顶层 `data/models` 或 `data/tasks`
  产生跨 DOE 的共享产物。桌面端选择 DOE 后还需选择具体训练轮次或优化轮次。

## 增量数据集与断点恢复

- 单工步调用 `init_execution_task(..., incremental=True)` 启用；每个 DB 求解完成后立即
  导出各步 KEY 并提取该样本。未显式指定时，结果固定写入
  `<res_txt_path>/<task_id>_incremental_result.txt`。
- 多工步调用 `init_multi_operation_task(..., incremental=True)` 启用；每个样本的最终
  工步完成后立即使用各工步终态 KEY 提取该样本，结果固定保存到任务工作区的
  `results` 目录。指定样本范围后，增量状态与结果文件同样附带 `<start>_<end>` 后缀，
  任务级状态也写入 `state_<start>_<end>.json`。运行、提取和查询接口必须传入初始化时的
  同一分片范围；各机器独立写入，数据行仍以完整采样 TXT 的全局样本序号排序。
- 检查点以样本序号为主键，重复恢复只覆盖同一行；数据集始终按样本序号排序，并通过
  临时文件加 `os.replace` 原子更新。求解已完成而提取未完成的样本会在续跑时补提取。

## 单工步样本反向恢复

已注册单工步任务的原始样本文件丢失时，可从参数化输入 KEY 恢复：

```bash
python -m mobo.utils.sample_recovery \
  gh4169-ring-single-task-1 /absolute/path/input_keys /absolute/path/recovered_sample.txt
```

工具从任务定义读取参数列、对象绑定、模板文件名前缀和参数范围；按 KEY 文件名中的连续
数字后缀排序，因此 `<模板名>0.KEY` 对应结果第一行。输出保持正常采样文件的无表头 TSV、
固定两位小数格式和任务参数列顺序。反向提取能力按参数名注册；遇到未知参数、序号缺口、共享参数值
不一致或越界值时中止，不静默猜测。

代码调用示例位于 `mobo.cli.sample_recovery_demo`。只传任务 ID 时，默认读取任务工作区的
`input_keys`，并写入 `samples/<task_id>-recovered.txt`：

```python
recover_sample_test("gh4169-ring-single-task-1")
```

## 日志设计取舍

旧 `GlobalLogger` 在构造（import）时即执行 `sys.stdout = self`，产生全局副作用并破坏
pytest 的输出捕获。现调整为：

- 构造时**只配置** file/console handler，不劫持 stdout，也不在 import 时创建 `logs/`
  目录（`FileHandler(delay=True)` + 惰性建目录）。
- 提供显式的 `install_stdout_redirect()` / `restore_stdout()`。
- 仅 **CLI 入口**在运行时调用 `install_stdout_redirect()`，库导入与测试默认不劫持。

## 平台边界

任务目录在已安装 `DEF_SIM_64.EXE` 时自动写入 DEFORM 原生 `64bit.DAT` 标记，使用64位引擎；
求解日志宣告结束但没有非空 `.MSG` 时判为失败，避免空跑被误判完成。

`mobo.automation` 通过子进程驱动 Windows 平台的 `DEF_PRE_64.exe` /
`DEF_ARM_CTL.COM`，**仅能在装有 DEFORM 的 Windows 环境真实运行**。在 Linux/macOS 上：

- 采样/格式化/路径等纯逻辑函数可正常使用与测试；
- `ForgingTask` 提供 `dry_run=True` 分支（只推进状态、不真正调用 DEFORM），可用于状态机测试；
- 真实子进程调用相关用例以 `@pytest.mark.deform` 标记并在非 Windows 跳过；
  `solver` 相关用例通过打桩 `subprocess.Popen` 验证命令串与调度逻辑。

路径拼接已从 Windows 反斜杠改为跨平台的 `os.path.join`，其余逻辑不变。

Docker 镜像包含整个 Python 包，包括 `automation` 批处理代码，但以 Linux 用户空间运行，
因此同样不能执行 Windows DEFORM 程序。容器默认由 Gunicorn 单 worker、多线程承载 API；
单 worker 是因为训练、优化及中止控制当前使用进程内运行时协调。运行数据和日志分别挂载到
`/app/data` 与 `/app/logs`，镜像更新不覆盖任务产物。构建和发布流程见
[DOCKER_DEPLOYMENT.md](deployment/DOCKER_DEPLOYMENT.md)。

## 文档一致性边界

`tools/check_docs.py` 使用 Python 标准库静态提取 Flask 路由、`pyproject.toml` CLI 入口、
源码包/模块、环境变量和 pytest marker，并检查文档知识库中的本地链接与对应协议覆盖。
`tools/docs_surface.json` 保存人工确认后的公共表面快照；代码公共表面变化但文档/快照未
同步时，检查会失败。`.github/workflows/docs-consistency.yml` 在相关提交、拉取请求以及
每周定时执行该检查。


## 单工步样本范围

`SingleOperationTaskDefinition.build()` / `prepare_keys()` 及 `ForgingTask` 支持
`sample_start=0`、`sample_end=None`，内部采用零基半开区间；例如 `[100, 200)` 表示文件中第101～200条非空数据行。
默认仍处理完整文件。抽样始终生成完整样本文件，范围只限制 KEY 生成、求解、提取和进度查询。

范围任务保留全局样本编号：`<模板名>100.KEY` 对应第101条样本，DB 位于 `db/100/`，导出 KEY
位于 `result_keys/100/`。增量状态也使用全局编号，参数行则按所选范围内的顺序匹配，避免错配。
指定范围时，进度与增量状态保存在 `task_dir(task_id)/ranges/<工作区标识>/`，文件名包含
`_<start>_<end>`；该工作区标识来自解析后工作区路径的哈希。各范围的结果位于
`results/range_<start>_<end>/`，跨工作区或跨范围不会共享增量状态。续跑须使用同一工作区、完整样本文件及相同范围。
未指定范围时保留既有状态与结果路径。KEY 文件内容不一致仍拒绝复用；不要同时启动有重叠样本范围的求解。

DEFORM 桌面批处理的取消由 `automation.execution_control` 管理：取消标记通过线程上下文传播，
只终止本工作台登记的子进程树。`automation.solver` 负责中断数据库副本验证、负步号恢复与原件归档；
`pipeline` 和 `multi_operation` 将用户停止与失败/完成区分。用户操作和恢复边界统一维护在
[桌面 UI 文档](ui/DESKTOP_UI.md#停止-deform-批处理与中断恢复)。
