# Forge-Opt 桌面端快速启动

Forge-Opt 是面向 Windows 的锻造工艺优化工作台。单工步和多工步仿真在本机运行，
代理模型训练、预测与优化通过 DOE HTTP 服务执行。已有训练数据时，可直接进入“代理模型”。
各工作区的操作说明统一见[桌面界面说明](../docs/ui/DESKTOP_UI.md)。

## 启动

在仓库根目录安装依赖。使用本机后端时，安装完成后启动 `mobo-api`。

```powershell
.\install_windows.cmd
.\.venv\Scripts\mobo-api.exe
```

一键入口自动准备兼容 Python、运行库、完整算法及 UI 依赖，不依赖 Bash。
对迁移或冲突环境可执行 `.\install_windows.cmd -Recreate`，旧 `.venv` 会备份保留。
安装、更新和可选参数统一见 [依赖安装说明](../requirements/README.md#推荐安装方式)。

在另一个 PowerShell 中启动界面：

```powershell
.\.venv\Scripts\python.exe .\work_platform\main.py
```

默认后端地址为 `http://127.0.0.1:5050`，也可在界面顶部修改。使用远程服务时可以预先设置
`MOBO_API_URL`。DEFORM 单/多工步功能始终在启动界面的本机执行；真实求解前需要配置
`MOBO_DEF_PRE_64` 和 `MOBO_DEF_ARM_CTL`，首次验证建议启用“演练模式”。

顶部“显示模式”可切换“工程深色”和“论文科研”。界面与图表同步切换并记住选择。
[界面说明](../docs/ui/DESKTOP_UI.md#交互约定)记录各模式的显示规则与任务操作流程。

## 测试

Qt 无关的协议与数据转换测试始终运行；未安装 GUI 可选依赖时，Qt 导入冒烟测试会自动跳过：

```powershell
pytest tests/unit/ui -q
python tools/check_docs.py
```
