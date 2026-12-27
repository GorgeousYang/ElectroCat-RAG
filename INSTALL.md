# 安装电子猫公开体验版

给安装 Agent 的任务是安装当前文件夹中的电子猫并做本地验收。保留使用者已有的知识库、配置和个人文件。安装时无需登录学校、下载新论文或导入用户文件。

1. 定位同时包含 `electrocat_kb/` 与 `serve_readonly.py` 的解压目录，确认 Windows 用户能长期读写。以下命令在此目录执行，推荐 Python 3.12 或 3.13。
2. 用 `python -m venv .venv` 创建独立环境，已有合适的环境也可复用。执行 `.\.venv\Scripts\python.exe -X utf8 electrocat_kb/install.py --client codex`。如用户正在使用 Antigravity，改用 `--client antigravity`。仅在明确要求时用 `--client all`。
3. 首次安装需要连接 PyPI 和 Hugging Face。固定版本与文件校验值见 [models.json](electrocat_kb/models.json)。下载中断可重复运行，校验合格的文件自动跳过。两个模型分别来自 [Qdrant](https://huggingface.co/Qdrant/bge-small-en-v1.5-onnx-Q) 和 [Xenova](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2)，请遵循相应的使用条款。
4. 若已注册另一套电子猫，先说明旧版路径和个人数据位置。只有用户明确要切换时才加 `--update`，切勿用公开样例覆盖完整库。
5. 核对安装器退出码、三道检索检查、有六个工具的 MCP 握手和对应客户端注册位置。运行 `.\.venv\Scripts\python.exe -X utf8 -m electrocat_kb.maintenance check`，原始样例应为 `[430,430]`。如当前会话未刷新，提示用户新开会话。不要把注册成功说成已在客户端完成真实对话。

## 独立模式

无需注册客户端。在解压目录执行以下命令。已完成完整安装的用户可从第四行开始。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r electrocat_kb/requirements.txt
.\.venv\Scripts\python.exe -X utf8 electrocat_kb/prepare_models.py
.\.venv\Scripts\python.exe -X utf8 -m electrocat_kb.cli search "Cu(100) alkali metal cations CO2 electroreduction activation" --top-k 3
.\.venv\Scripts\python.exe -X utf8 tests/integration.py
.\.venv\Scripts\python.exe -X utf8 serve_readonly.py
```

最后一行启动[本机只读页](http://127.0.0.1:8765/)，按 Ctrl+C 停止。网页只检索主库。CLI 和 MCP 默认联合检索个人库。网页和 CLI 展示证据，组织自然语言回答需要另接 Agent。

## 数据与隐私

个人导入只在明确要求时执行，原始副本和索引位于 `electrocat_kb/personal/`。主库首次查新回看 30 天，后续按来源完成时间回看。新版本保存在 `library/`，任务状态和未完成清单在 `updates/`，均位于包目录内。学校订阅需使用本人的 PaperSearch 授权。仅需开放渠道时可运行 `python -m electrocat_kb.maintenance update --public-only`，请用同一虚拟环境的 Python。不要上传个人库、更新目录或客户端凭据。
