# Offer 陪跑 Agent

面向软件工程学生找实习场景的求职陪跑 Agent，支持**日常问答、简历诊断、模拟面试、岗位匹配**四类意图，一个仓库同时包含后端、原生单页前端、RAG 检索层与评测脚本。

- **多意图路由与工具自主调用**：LangGraph `classify` 结合最近对话上下文做结构化输出路由（LLM 失败降级关键词）；岗位匹配节点通过 `bind_tools` 自主决定是否调用 `search_jobs`、查几次（上限 3 轮，支持并行工具调用）。
- **混合检索 RAG**：Markdown 结构切块 + bge-m3 稠密向量（Milvus Lite）+ BM25 稀疏检索 → RRF 融合 → Cross-encoder 重排（向量接口超时/异常自动降级 BM25 关键词检索，重排异常自动降级 RRF）。
- **全链路持久化与流式体验**：PostgreSQL 同时存业务表（`conversations` / `messages`）和 LangGraph checkpointer 状态；SSE 推送意图、工具调用、正文 token、用量统计，支持停止生成、会话增删改查。
- **可量化评测闭环**：20 题检索消融评测 + 42 会话 / 50 轮端到端评测（路由准确率、工具触发/成功率、TTFT/P50/P95 时延、token 成本、落库一致性、内部标记泄漏率）。

## 系统架构

```mermaid
flowchart LR
    U[浏览器单页<br/>fetch 流式读取 SSE / 停止生成] -->|POST /chat/stream| API[FastAPI 路由层<br/>Pydantic 契约 / 标题生成 / 落库]
    API -->|thread_id| G[LangGraph 状态图<br/>AsyncPostgresSaver]
    G --> C{classify<br/>上下文感知意图路由}
    C -->|chat| CH[chat 节点]
    C -->|resume_review| RR[resume_review 节点]
    C -->|mock_interview| MI[mock_interview 节点]
    C -->|job_match| JM[job_match 节点<br/>bind_tools]
    JM -->|tool_calls, ≤3 轮| RT[run_tools<br/>截断与去内部标记]
    RT --> T[search_jobs 工具]
    T --> R[HybridRetriever<br/>Milvus dense + BM25 → RRF → rerank]
    R --> M[(Milvus Lite<br/>向量索引)]
    API --> PG[(PostgreSQL<br/>conversations / messages<br/>+ checkpoint 表)]
    G -.读写状态.-> PG
    CH & RR & MI & JM --> LLM[DeepSeek API<br/>deepseek-flash 关思考]
    R --> SF[硅基流动 API<br/>bge-m3 / bge-reranker-v2-m3]
    API -->|SSE: start/intent/tool/token/done| U
```

## 技术栈

FastAPI + SQLAlchemy(async) + PostgreSQL 16 + LangGraph(AsyncPostgresSaver) + Milvus Lite + BM25(RRF) + bge-reranker + 原生 HTML/JS(SSE)

## 目录结构

```text
job-agent/
├── app/
│   ├── main.py                 # FastAPI 入口，lifespan 里建表 + 挂 AsyncPostgresSaver
│   ├── config.py               # PydanticSettings 读 .env（与 BaseModel 接口契约分离）
│   ├── db.py / models.py       # 异步引擎 + conversations / messages（CheckConstraint/复合索引/级联删）
│   ├── api/chat.py             # 会话 CRUD + SSE 流式对话（过滤 classify/run_tools，统计 token 与延迟）
│   ├── schemas.py              # Pydantic 请求/响应模型（接口契约）
│   ├── eval/
│   │   ├── golden.jsonl        # 20 题检索 golden set
│   │   ├── retrieval_eval.py   # 检索消融评测（dense / BM25 / RRF / RRF+rerank）
│   │   ├── agent_golden.jsonl  # 42 个多轮会话 / 50 轮端到端 golden set
│   │   ├── agent_eval.py       # 端到端 HTTP 评测（不抢 Milvus 锁，输出报告与 badcase 清单）
│   │   └── reports/            # 评测报告（latest.json / baseline.json / badcases.md）
│   ├── agent/
│   │   ├── state.py            # AgentState（messages + intent + tool_steps）
│   │   ├── graph.py            # 上下文感知意图路由 + 工具循环（步数/窗口/结果长度控制）
│   │   └── tools/search_jobs.py# search_jobs 工具（调检索层，单向依赖）
│   ├── retrieval/
│   │   ├── store.py            # Milvus Lite 封装（load_collection 处理 released 状态）
│   │   ├── indexer.py          # Markdown 标题结构切块 + embedding + 入库 + chunks.jsonl 缓存
│   │   └── retriever.py        # dense + BM25 -> RRF -> Cross-encoder 重排（含降级）
│   └── llm/                    # OpenAI 兼容 embedding + 硅基流动 rerank 客户端
├── deploy/nginx.conf.example   # 云服务器 Nginx 反代示例（含 SSE proxy_buffering off）
├── scripts/build_index.py      # 离线建索引 CLI
├── run.py                      # Windows 本地启动入口（SelectorEventLoop 兼容 psycopg）
├── frontend/index.html         # 会话侧栏 + 工具过程提示 + 停止生成的单页
├── data/jds/                   # JD 语料（14 篇脱敏模拟 JD，可直接替换成真实 JD）
├── docker-compose.yml          # db + 可选 profile "full" 一键起全栈
├── Dockerfile                  # 分层构建缓存，支持 PIP_INDEX_URL 构建加速参数
└── requirements.txt
```

## 快速开始（本地开发，Windows 也可）

```powershell
cd job-agent
# 1. 依赖（推荐虚拟环境）
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 配置：复制 .env.example 为 .env，填入 DeepSeek Key 和硅基流动 Key
copy .env.example .env

# 3. 起数据库（Docker Desktop 需已启动）
docker compose up -d db

# 4. 启动服务（Windows 用 run.py 避免 psycopg 与默认 ProactorEventLoop 冲突）
python run.py
# 对话页 http://127.0.0.1:8000    接口文档 http://127.0.0.1:8000/docs

# 5. 建岗位索引（先停掉服务或确保另一个终端未持有 Milvus 锁，见下方注意事项）
python -m scripts.build_index
```

> **Milvus Lite 三个实战坑（本项目都踩过）**
> 1. Windows 下必须同时安装 `pymilvus[milvus-lite]` 和 `milvus-lite` 且版本对齐；本地库路径 `data/milvus.db` 在 3.x 里其实是个目录。
> 2. 环境变量名不要叫 `MILVUS_URI`：`pymilvus` import 时会 `load_dotenv()` 并把它当 http 服务端地址解析。本项目用 `MILVUS_DB_PATH`。
> 3. Milvus Lite 是**单进程文件锁**：服务运行时不要再在另一个进程里跑建索引或直连检索脚本（报 `DataDirLockedError`）。端到端评测请走 HTTP（`agent_eval.py` 就是这么做的）。

## Docker 全栈与云服务器部署

### 本地一键全栈

`docker-compose.yml` 中 `db` 与 GUI 手动创建的 `job-agent-db` **共用 `./data/pgdata` 数据目录**，两者二选一启动（不要同时运行）。compose 里的 `db` 不固定 `container_name`，避免和手动容器撞名。

```powershell
# 若本地已用 python run.py 起了 8000 端口或手动 job-agent-db，请先停掉再跑本地全栈
docker compose --profile full up -d --build
docker compose logs -f app
# 首次启动后建向量索引（索引落在 app_data 命名卷里，重建容器不丢）
docker compose exec app python -m scripts.build_index
# 验证 http://127.0.0.1:8000/healthz 与对话页
```

已完成的本地容器冒烟验证：镜像 `job-agent-app` 构建通过；在全新空库上容器启动自动建好全部业务表和 checkpoint 表；容器内 `build_index` 成功（14 文件 / 55 chunks）；`POST /chat/stream` 正常发出 `intent`、`tool`、`token`、`done` 事件并落库。

**常见构建/运行问题**
- `.dockerignore` 必须排除 `data/pgdata`，否则 `COPY . .` 会把数据库目录拷进镜像（又大又可能权限报错）。
- BuildKit 拉 `python:3.12-slim` 直连 Docker Hub 卡慢时，可显式走加速器拉好后打标签再 build（实测 23 秒拉完）：
  ```powershell
  docker pull docker.1ms.run/library/python:3.12-slim
  docker tag docker.1ms.run/library/python:3.12-slim python:3.12-slim
  docker compose build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple app
  ```
- 更新了 `data/jds/` 下的 JD 文件不用重新 build 镜像（目录已只读挂载进容器），直接执行 `docker compose exec app python -m scripts.build_index` 重建索引。

### 部署到云服务器（Ubuntu + Docker）

1. 准备服务器（2C2G 起步即可，2C4G 更宽裕；Ubuntu 22.04/24.04）：轻量服务器控制台「防火墙」只放行 TCP 22 和 TCP 80，**不要放行 5432**。2C2G 建议先加 2G swap 防内存吃紧：
   ```bash
   fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
   echo '/swapfile none swap sw 0 0' >> /etc/fstab
   ```
2. 安装 Docker 并配置镜像加速（国内服务器直连 Docker Hub 拉基础镜像容易卡死）：
   - 安装：`curl -fsSL https://get.docker.com | sh -s -- --mirror Aliyun`
   - 在 `/etc/docker/daemon.json` 配好 `registry-mirrors`（与本地 `.docker/daemon.json` 相同），`systemctl restart docker`。
3. 上传代码与 `.env`（在**本地** Git Bash 执行，避免把 `.venv` / `pgdata` 传上去，也不用服务器连 GitHub）：
   ```bash
   ssh root@服务器公网IP "mkdir -p /opt/job-agent"
   git archive --format=tar HEAD | ssh root@服务器公网IP "tar -x -C /opt/job-agent"
   scp .env root@服务器公网IP:/opt/job-agent/.env
   ```
4. 构建镜像 → **先建向量索引** → 再启动全栈（注意顺序！`app` 一旦承接过检索请求会持有 Milvus 文件锁，先建索引可避免锁冲突）：
   ```bash
   cd /opt/job-agent
   docker compose build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple app
   docker compose run --rm --no-deps app python -m scripts.build_index
   docker compose --profile full up -d
   curl http://127.0.0.1:8000/healthz
   ```
   - compose 中 `app.environment.PG_DSN` 和 `MILVUS_DB_PATH` 会覆盖 `.env` 里的本地值，让容器走内部网络连 `db:5432` 和命名卷，**不需要手改 `.env`**。
   - 以后往 `data/jds/` 加新 JD 要重建索引时，先 `docker compose stop app` 释放文件锁，再跑上面 `run --rm --no-deps` 那条命令，最后 `docker compose --profile full start app`。
5. 宿主机装 Nginx 反代到 8000：
   ```bash
   apt-get update && apt-get install -y nginx
   cp deploy/nginx.conf.example /etc/nginx/conf.d/job-agent.conf
   rm -f /etc/nginx/sites-enabled/default   # 删掉 Ubuntu 默认站点，否则访问 IP 会显示 nginx 欢迎页
   nginx -t && systemctl reload nginx
   ```
   - 浏览器访问 `http://服务器IP` 即可。**SSE 经过 Nginx 的关键配置**：`proxy_buffering off; proxy_cache off; proxy_read_timeout 300s;`（后端也已返回 `X-Accel-Buffering: no`）。
   - 公网长期挂着务必加访问口令（Basic Auth），防止陌生人消耗你的大模型 API 额度：
     ```bash
     apt-get install -y apache2-utils
     htpasswd -c /etc/nginx/.htpasswd visitor   # 设置访客专用密码（别用 root 密码）
     sed -i -E 's/^[[:space:]]*#[[:space:]]*auth_basic/    auth_basic/' /etc/nginx/conf.d/job-agent.conf
     nginx -t && systemctl reload nginx
     curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1   # 预期 401，带 -u visitor:密码 则 200
     ```
   - 服务器拉取基础镜像若 `1ms.run` 的层 CDN 超时，可把 `https://docker.m.daocloud.io` 放在 `daemon.json` 的 `registry-mirrors` 第一位（实测阿里云广州机房秒拉）。
   - 日常运维：`docker compose logs -f app` 看日志；改代码后上传新代码并在服务器执行 `docker compose build app && docker compose --profile full up -d` 滚动更新（无需重建索引）。
6. 有域名后用 `sudo certbot --nginx` 一键配 HTTPS（绑定国内域名需完成 ICP 备案）。

## 评测与实验结果

### 1. 检索层消融（20 题 golden set）

```powershell
# 先确保本地服务未占用 Milvus 锁（或临时停服执行）
python -m scripts.build_index
python -m app.eval.retrieval_eval
```

14 篇脱敏模拟 JD、55 个 chunk 的结果（Hit@K 按 JD 文件判定）：

| 方法 | Hit@1 | Hit@3 | Hit@5 | 平均耗时 |
|---|---|---|---|---|
| 稠密检索 | 0.900 | 0.950 | 1.000 | 1.286s |
| BM25 | 0.950 | 1.000 | 1.000 | 1.286s |
| RRF 融合 | 0.900 | 1.000 | 1.000 | 1.286s |
| RRF + rerank | 1.000 | 1.000 | 1.000 | 2.609s |

结论：rerank 把 Hit@1 从 0.900 提到 1.000，代价是检索阶段耗时约翻倍；对延迟敏感场景可通过 `ENABLE_RERANK=false` 关闭。

### 2. 端到端 Agent 评测（42 会话 / 50 轮）

`app/eval/agent_golden.jsonl` 覆盖四类意图各 10~14 轮，包含多轮简历修改、多轮模拟面试作答、岗位追问、自带 JD 分析和概念/岗位边界题。

```powershell
# 通过 HTTP 调用正在运行的 8000 服务，无需停服（不占 Milvus 锁）
python -m app.eval.agent_eval --limit 2          # 冒烟
python -m app.eval.agent_eval                   # 全量，自动清理测试会话与 checkpoint
```

产出：`app/eval/reports/latest.json`（完整指标与逐轮明细）与 `app/eval/reports/badcases.md`（badcase 原因、回答摘录、时延和 token）。

#### 最终指标（deepseek-flash，关闭思考模式，本地 8000 服务实测）

| 指标 | 结果 |
|---|---|
| Case 全通过率 / Turn 路由准确率 | **100% / 100%**（42/42 会话、50/50 轮） |
| 混淆矩阵（chat / resume_review / mock_interview / job_match） | 对角线 10 / 12 / 14 / 14，非对角全 0 |
| 工具触发率（应调时）/ 误调率（不应调时）/ 调用成功率 | **100% / 0% / 100%** |
| 执行成功率 / 消息落库一致率 / job_match 内部标记泄漏率 | **100% / 100% / 0%** |
| 首 token 延迟 TTFT（avg / p50 / p95） | **1437 / 992 / 4366 ms** |
| 总时延（avg / p50 / p95） | **4577 / 3463 / 9056 ms** |
| 平均 token / 输入缓存命中率 | 输入 1101、输出 583；缓存命中占输入 **50.0%** |
| 估算 LLM 成本（仅 DeepSeek，空闲 / 高峰） | **¥0.0029 / ¥0.0058 每轮**（1000 轮约 ¥2.9 / ¥5.8） |

分类延迟拆解（可以清楚看到工具检索带来的开销）：

| 分支 | 轮数 | TTFT 均值 | 总时延均值 |
|---|---|---|---|
| chat | 10 | 1096 ms | 4731 ms |
| resume_review | 12 | 900 ms | 3059 ms |
| mock_interview | 14 | 889 ms | 2012 ms |
| job_match（含检索工具调用） | 14 | 2690 ms | 8334 ms |

> 成本按 DeepSeek 官方 `deepseek-flash` 价格估算（空闲：输入未命中 ¥1/M、命中 ¥0.02/M、输出 ¥4/M；高峰翻倍），其中缓存命中按返回的 `cache_read` 抵扣。岗位匹配 TTFT 偏高是因为模型先决定调工具 → 混合检索+rerank → 再次请求 LLM 后才开始吐字；非工具对话 TTFT 稳定在 0.9~1.1s。

#### Badcase 闭环复盘（本项目最有价值的迭代过程）

1. **Badcase 1：岗位匹配回答里出现大段 `[jd_03_...#编号]` 原文**
   - 初判以为是模型不听话整段复述，改提示词只能缓解；用端到端评测的“内部标记泄漏率”一测抓到现行——**根因在 SSE 层**：`stream_mode="messages"` 把 `run_tools` 节点输出的 `ToolMessage`（检索原文）也当成 `token` 推给了前端并拼进了落库文本。
   - 修复：只放行业务回答节点的 `AIMessageChunk`，剔除 `run_tools` 和工具调用中间消息的前言，落库只存最终回答。修复后内部标记泄漏率降为 **0%**，数据库记录也干净了。
2. **Badcase 2：模拟面试第 2 轮用户正常作答被路由回 `chat`（基线路由准确率 94.0%，mock_interview 仅 78.6%）**
   - 表现：用户答“B+ 树非叶子节点存索引键……”这类纯技术陈述时，分类器把它当成普通概念陈述，面试中途退出面试官角色。根因是 `classify` 只看最后一条消息，完全没看上一轮在干什么。
   - 修复：分类提示词带上最近 4 条非工具对话摘要 + 上一轮分支，明确“面试作答/补充条件延续原分支”；同时写清“什么时候开始准备实习”属时间规划归 `chat`。全量重测 mock_interview 路由准确率从 **78.6% → 100%**，整体从 **94.0% → 100%**。
   - 代价与观察：路由上下文变长后，`classify` 占每轮总 token 的比例从 14.2% 升至 **21.4%**，但 DeepSeek 前缀缓存使命中率升到约 **50%**，整体单轮成本仍仅约 ¥0.0029（空闲），后续可用规则前置进一步压分类开销。
3. **Badcase 3：删会话后数据库膨胀**
   - 发现 `DELETE /api/conversations/{id}` 只删了业务表，LangGraph 的 `checkpoints / checkpoint_writes / checkpoint_blobs` 表没有外键关联、全部残留（清理出了 478 条孤儿记录）。
   - 修复：删除会话事务里按 `thread_id` 依外键顺序先删 `checkpoint_writes` 再删 `checkpoint_blobs`、`checkpoints`。

## 模块进度

- [x] 模块 1：数据层约束 + Pydantic 请求/响应模型 + 404
- [x] 模块 2：结构切块 + 混合检索 + RRF + rerank + 20 题消融评测
- [x] 模块 3：LLM 上下文感知意图路由（含关键词降级）+ `bind_tools` 工具循环 + 步数/上下文/结果长度控制
- [x] 模块 4：前端 SSE 展示工具调用过程、会话管理（新建/切换/删除/自动标题）、停止生成
- [x] 模块 5：端到端评测集与 badcase 闭环修复 + Docker 全栈构建与隔离冒烟验证 + Nginx/云服务器部署配置

## 后续可选增强（面试聊扩展方向可用）

- 把 `data/jds/` 的 14 篇模拟语料扩充替换为真实校招 JD（如 200 篇），重跑检索与端到端评测观察指标变化。
- 简历 PDF 上传与解析（pypdf 抽文本 → 存入用户档案 → 简历诊断/模拟面试自动引用）。
- 意图路由成本优化：目前 `classify` 额外占约 20% 输入 token，可对明显问候/规则强特征走前置规则，或换更便宜的小模型做分类。
- 用 ScreenToGif 录一段 20 秒演示（简历诊断 → 模拟面试 → 岗位匹配工具调用条），放到本节顶部作为 demo GIF。

## 简历表述参考（按真实做过的事写，别虚报）

> **Offer 陪跑 Agent（求职场景多意图智能体）｜Python / FastAPI / LangGraph / Milvus Lite / PostgreSQL**
> - 基于 LangGraph 实现支持上下文记忆的意图路由与条件工具调用图，覆盖简历诊断、模拟面试、岗位匹配与闲聊四分支；工具循环加入步数上限、上下文窗口裁剪与结果长度控制，保障多轮对话稳定。
> - 搭建稠密向量（Milvus Lite + bge-m3）与 BM25 混合检索，使用 RRF 融合与 Cross-encoder 重排；通过 20 题消融实验将 Hit@1 由 0.90 提升至 1.00（含重排开关与降级策略）。
> - 使用 FastAPI SSE 实现 token 级流式输出与工具过程展示，接入 PostgreSQL 业务表与 AsyncPostgresSaver 双持久化；定位并修复 `stream_mode="messages"` 误推 `ToolMessage` 导致检索原文泄漏的问题。
> - 构建 42 会话 / 50 轮端到端评测集，覆盖路由准确率、工具触发率、TTFT/成本与落库一致性；通过上下文感知路由修复面试多轮跳分支 badcase，路由准确率由 94.0% 提升至 100%，单轮 LLM 成本约 ¥0.003。
> - 编写 Dockerfile 与 docker-compose 编排（含健康检查、数据卷隔离），配置支持 SSE 的 Nginx 反代完成部署。
