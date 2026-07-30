# 迷雾孤岛：本地多 Agent 生存游戏

本项目是一个本地运行的多 Agent 文字生存游戏。世界规则、NPC 决策、记忆系统、LLM 调用和整合服务统一在 `game/` 目录下。

## 当前 LLM 方案

项目固定使用：

```text
GGUF 模型文件
→ llama.cpp runtime
→ 游戏内 LLMManager
```

不使用：

- Ollama
- localhost API
- OpenAI-compatible API
- `llama-cpp-python` 作为玩家依赖

游戏逻辑只应该调用 `game.llm.LLMManager.chat()` / `generate()`，不要直接调用模型运行代码。

## 启动流程

推荐双击根目录的 [启动游戏.bat](</C:/Users/Miaoz/Desktop/muti-agent/启动游戏.bat>)。

或在 PowerShell 执行：

```powershell
.\scripts\start_local_game.ps1
```

启动脚本会执行：

```text
1. 检查 llama.cpp runtime
2. 检查 config/model.json 指定的 GGUF 模型文件
3. 如果模型不存在，自动下载
4. 下载完成后校验文件大小 / sha256（如果配置了 sha256）
5. 启动常驻 llama-server，并加载 GGUF 模型
6. 启动游戏后端和网页
```

第一次模型加载可能需要较久；加载完成后，后续对话会复用同一个 llama-server，不会每次重新加载模型。

停止游戏：

```powershell
.\scripts\stop_local_game.ps1
```

或双击 [停止游戏.bat](</C:/Users/Miaoz/Desktop/muti-agent/停止游戏.bat>)。

## 当前配置指定的模型

模型配置文件：[config/model.json](</C:/Users/Miaoz/Desktop/muti-agent/config/model.json>)

当前指定：

```text
repo_id: Qwen/Qwen2.5-1.5B-Instruct-GGUF
filename: qwen2.5-1.5b-instruct-q4_k_m.gguf
model_path: models/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

也就是说，默认会使用 Qwen2.5 1.5B Instruct 的 Q4_K_M GGUF 量化模型。

## 目录结构

```text
game/llm/
├── manager.py       LLMManager，游戏统一调用入口
├── downloader.py    ModelLoader，检查 / 下载 / 校验 GGUF 模型
├── runtime.py       llama.cpp 可执行文件封装
└── llama_engine.py  桥接 ModelLoader 和 llama.cpp runtime

models/              GGUF 模型目录，不提交
runtime/llama.cpp/   llama.cpp 运行时目录，不提交
config/model.json    模型来源配置
```

## `.env` 关键配置

```text
LLM_MODEL_CONFIG=config/model.json
LLM_MODEL_PATH=models/qwen2.5-1.5b-instruct-q4_k_m.gguf
LLM_MODEL_SEARCH_DIRS=models;C:\Users\Miaoz\Downloads;C:\Users\Miaoz\Desktop
LLM_RUNTIME_DIR=runtime/llama.cpp
LLM_EXECUTABLE_PATH=
LLM_RUNTIME_URL=
LLM_SERVER_HOST=127.0.0.1
LLM_SERVER_PORT=18080
LLM_SERVER_LOAD_TIMEOUT_SECONDS=180
LLM_TIMEOUT_SECONDS=30
```

如果你已经有本地 GGUF 模型，可以改：

```text
LLM_MODEL_PATH=D:\path\to\your-model.gguf
```

注意：现在强制要求模型文件是 `.gguf`。

## 手动预检

只检查状态：

```powershell
python -m game.llm.preflight
```

自动准备 llama.cpp runtime 和 GGUF 模型：

```powershell
python -m game.llm.preflight --prepare
```

## 打包说明

源码开发阶段仍然通过 Python 启动本地后端。面向普通玩家发布时，运行：

```powershell
.\scripts\build_player_release.ps1
```

打包后的玩家版应包含：

- 游戏后端
- 前端网页
- llama.cpp runtime
- 自动下载或预置的 GGUF 模型

玩家不需要手动安装 Python、Ollama 或其他 AI 环境。

## GitHub + Render 部署

Render 不能使用 `.bat` 或 `.ps1` 作为线上启动命令；线上是 Linux Web Service。项目已经提供：

```text
scripts/start_render.sh
render.yaml
```

Render 启动流程：

```text
1. 使用 $PORT 绑定 0.0.0.0
2. 在 /var/data 持久磁盘中准备 llama.cpp runtime
3. 在 /var/data/models 中准备 GGUF 模型
4. 启动常驻 llama-server
5. 启动 Python 游戏服务，同时托管前端页面
```

推荐 Render 设置：

- Service type：Web Service
- Start Command：`bash scripts/start_render.sh`
- Disk：挂载到 `/var/data`，至少 10GB
- Plan：不要用内存太小的免费规格；1.5B GGUF + llama.cpp 至少建议 2GB 内存，更稳建议 4GB。

部署后访问 Render 给出的公网 URL 即可进入游戏页面。
