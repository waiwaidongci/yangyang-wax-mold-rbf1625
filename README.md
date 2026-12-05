# 工艺摆件蜡模红外点检

合岫工艺摆件蜡模制样间的四人质检台的纯后端工作流。脱蜡前对摆件模具肩线、底托、内角和基准片做四点红外读数。只看最高温度分不清内角残余热、肩底不均与全局偏移，实物复测还需按红外相机镜头和校准板分组。交接各参照工况相似度、未知工况记录和按镜头校准块预算生成的模具温区确认单。

## 本机启动

```bash
cp .env.example .env
python3 -c 'import pathlib,secrets; p=pathlib.Path(".env"); s=p.read_text(); p.write_text(s.replace("replace-with-a-random-string-of-32-or-more-characters",secrets.token_hex(32))); p.chmod(0o600)'
docker compose up -d --build --wait
curl --fail http://127.0.0.1:18321/healthz
curl --fail http://127.0.0.1:18321/api/workflow
```

直接访问 API 使用端口 19321，通过网关使用 18321，PostgreSQL 映射至 17821。所有对外端口绑定到回环地址。`/openapi.json` 提供请求与响应结构。Redis、PostgreSQL、API、后台作业和 Nginx 网关各自带健康检查。

首次启动会按 `SEED_DEMO=true` 准备 `hexiu-wax-pattern-surface-t07.json` 的合成观测及三种角色。可在容器里执行 `docker compose exec -T backend python -m scripts.seed_demo` 重跑装载。密码 `Local-wax-2026!` 仅供本地演示。非演示部署应设置独立的 `JWT_SECRET` 和 `POSTGRES_PASSWORD`，禁用 `SEED_DEMO`，并按部署环境配置 TLS。手工清理使用 `docker compose down`。只有明确要清除本地数据时才加 `-v`。

| 用户 | 角色权限 |
|---|---|
| analyst | 导入观测、提交计算、浏览并下载已发布产物 |
| reviewer | 审核门槛、记录最终结论、读取审计、下载已发布产物 |
| reader | 查看观测、运行摘要和已发布产物 |

## 按班次交接

1. 分析员在 08:30 从 `POST /api/auth/login` 获得令牌。
2. 值班员通过 `GET /api/wax-pattern-thermal-spots` 定位 `hexiu-wax-pattern-surface-t07.json`。自有批次通过 `POST /api/wax-pattern-thermal-spots` 以名称和 JSON 行导入。
3. 通过 `POST /api/runs` 提交 `dataset_id` 及可选 `parameters`。重复请求复用 `Idempotency-Key`。
4. 运行从 `queued` 进入 `running`，最终保存 `succeeded` 或 `failed`。使用 `GET /api/runs/{id}` 获取结果。该结果的 `handoff.review_ids` 列出待复核项。
5. 审核员检查 基于参照工况的高斯 RBF 映射 指标 `holdout_reference_accuracy`。门槛为 ≥ 0.85，低质量输出只能拒绝。
6. 审核员向 `PUT /api/runs/{id}/review` 写入 `approve` 或 `reject` 及说明。
7. 下游从 `GET /api/runs/{id}/release` 取带输入 SHA-256 的发布清单，并从同前缀的 `release.csv` 获取观测级或特征级交付。

登录请求样例

```bash
curl --fail http://127.0.0.1:18321/api/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"username":"analyst","password":"Local-wax-2026!"}'
```

后续请求需提供 `Authorization: Bearer <access_token>`。读接口使用 `limit`、`offset` 分页。数据名称在同一工程内唯一，重复上传相同内容返回同一批次 ID。

## 容量约束交接

审批通过后，`GET /api/runs/{id}/release/wax-mold-camera-blocks?capacity=5` 生成本班次计划。
容量接受 0–500 的整数。容量为 0 时交接项为空，同时保留本批的需求摘要。下游可用返回的输入 SHA-256 定位源批次。

四点红外读数先换算为肩线减底托、内角减底托、表面均值减基准三项温差。每种参照工况由非留出值班的实测平均差得到中心，按夹具温差容许尺度计算显式高斯 RBF 向量 exp(−平方距离 / (2σ²))。每第四个参考值班全留出作验证，检查用最大响应辨回已知工况的准确率。保持三类夹具参照、能够拆分训练和留出、对比度足以区分参照片。生产件无参照标签，只使用可审阅的相似度、两强相似度的间距和异常分量。

10:00 四名质检员录入小摆件模具与参照板读数，10:30 复核胶片式点温标和曲线图。容量单位为一套镜头的基准板重置。镜头块先给未知工况或难分候选，按镜头一次复测至多三件。每件模具只分到一块，即使录过两种镜头也不重复，计划指定点位、未安排模具和可复用校准动作。

模拟样本含 12 个班次、三种参照片工况和未标记摆件。确认同加一个全局温度偏移时三个对比稳定，人工将生产温差拉远则主要相似度下降，容量不足可查看等待名单。

## 观测与算法

每行均需提供批次内唯一的 `id`。范围、参数默认值和错误由 `/api/workflow` 与 API 共同约束。

| 字段 | 输入范围 |
|---|---|
| `shift_name` | 类别字符串 |
| `mold` | 类别字符串 |
| `lens` | 类别字符串 |
| `phase` | 类别字符串 |
| `lip_c` | 10–85 |
| `base_c` | 10–85 |
| `pocket_c` | 10–85 |
| `reference_c` | 10–85 |

调优字段为 `sigma`。可查阅 `backend/src/domain/algorithm.py` 中的拟合、指标和导出字段。`fixture.py` 固定模拟数据随机种子，作业保存输入哈希及算法参数。演示数据用于验证代码和交接流程，门槛为该模拟团队的验收设置。

## 整盘蜡模掉签找回与重贴

整盘蜡模标签全部脱落、各号各一件时，新增的 `src/domain/relabel/` 子包把交接口令实现为一套可独立运行的工作流引擎（进程内、线程安全、只依赖 numpy；HTTP 层挂在同一 FastAPI 应用的 `/api/relabel` 下，无需 JWT/PostgreSQL/Redis 即可单独启动）。

**规则到实现的对应**

1. **同一获批模型比向量**：掉签前每个原号有一条工况相似度向量，掉签后每件实物有一条复测向量；两侧向量必须由同一个 `ApprovedModel`（默认即 `src/domain/signatures.py` 的显式高斯 RBF：三温差按 `(3,3,2)` 容差归一、对三个名义参照中心取 `exp(-d²/(2σ²))`，σ 默认 1.35）生成。`POST /api/relabel/similarity-vectors` 可直接把四点读数换成向量；也可在建盘时直接提交向量。
2. **全盘平方距离最小的一对一找回**：代价矩阵 `C[i,j]=‖a_i-b_j‖²`，用纯 Python O(n³) 匈牙利算法求最小权完美匹配（`matching.hungarian` / `recover`，与暴力枚举在随机小矩阵上一致）。
3. **最优配法都认同的号才贴**：对所选最优边逐条求“禁止该边后的最优值”，凡禁止后代价仍等于全局最优（容差 `1e-9` 相对尺度）说明存在另一个最优配法不含此边；只有属于**全部**最优匹配交集的边进入 `consensus`/`released`。精确对称（如两件向量完全相同）时该子组整体挂起。
4. **晚到原签记录锁定后再配余件**：`POST /trays/{id}/records` 提交 `{item_id,number}` 记录；冲突（一物两号/一号两物）返回 409；锁定对从矩阵中摘除，剩余件号重新求解，响应给出新的 `revision`。
5. **认签与贴签确认并发、过时确认拒收**：每次 `recognize`/`records` 提交都使单调 `revision` 加一并换 `recognition_id`。贴签确认带 `expected_revision`（或 `expected_recognition_id`）；与当前版本不符即 `409 stale_label_confirmation`，且不写台账、不动实物当前标签。服务内同一把可重入锁保证检查与提交原子。
6. **贴错留原回执、串错链全揭才补贴、其余照贴**：所有贴签（含建盘时 `initial_applications` 导入的历史错签回执）只追加进不可变台账，回执号可幂等重放。认签后按“当前标签 vs 目标号”的跟随关系检测置换环，得到串错链（如 `P2 贴 03、P3 贴 06、P6 贴 02` → 链 `P2→P3→P6`），并快照每条链必须揭下的错号。对链内任一件调用 `subsidize` 时，若链上尚有错签未产生对应 `peeled` 事件，返回 `409 wrong_label_chain_open` 并附 `pending_peels`；`POST /labeling` 批量贴放时链成员记为 `blocked`，其余共识/锁定号正常贴出。逐件 `POST /peels`（可带号校验）揭签，全链 cleared 后补贴放行。
7. **回读**：`GET /trays/{id}/readback` 与 `GET /trays/{id}/items/{item_id}/history` 返回每件按时间排列的 `applied`/`peeled` 事件、`applied_numbers`/`peeled_numbers`、回执号与当前标签；`include_ledger=true` 可导出全量台账。

**独立启动与验证**

```bash
# 不需要 PostgreSQL/Redis/JWT 的纯工作流服务（端口 19322）
cd backend
/opt/solo2611/python/bin/python -m uvicorn src.domain.relabel.app:app --host 127.0.0.1 --port 19322

# 完整编排演示（含断言，打印整条口令的处理轨迹）
/opt/solo2611/python/bin/python scripts/relabel_demo.py

# 25 条 pytest：匈牙利/共识数学、锁定重配、并发 fencing、链闸门、回读、HTTP 端到端
/opt/solo2611/python/bin/python -m pytest tests/test_relabel.py -q
```

经 Compose 全栈时，同一组路由随 `backend` 镜像发布，网关 `http://127.0.0.1:18321/api/relabel/...` 与直连 `http://127.0.0.1:19321/api/relabel/...` 均可访问；`GET /api/workflow` 的 `relabel` 字段列出全部端点。

**最小库用法**

```python
from src.domain.relabel import RelabelService, TrayInput

svc = RelabelService()
svc.create_tray(TrayInput(tray_id="t07", item_vectors={...}, number_vectors={...},
                          initial_applications=[...]))
plan = svc.recognize("t07")                 # 认签 + 共识 + 串错链
svc.submit_records("t07", [{"item_id": "P4", "number": "04"}])  # 晚到记录
svc.confirm_application("t07", "P2", "03", expected_revision=0)  # 过时 -> StaleConfirmation
svc.peel_label("t07", "P2", "03")           # 揭下链上错签
svc.subsidize("t07", "P2", expected_revision=2)                # 全链揭净后补贴
svc.item_history("t07", "P2")               # 回读贴过/揭下的号
```

新增文件：`backend/src/domain/relabel/`（`matching.py`、`vectors.py`、`chains.py`、`session.py`、`app.py`、`__init__.py`）、`backend/src/schemas/relabel.py`、`backend/src/routes/relabel.py`、`backend/src/services/relabel.py`、`backend/scripts/relabel_demo.py`、`backend/tests/test_relabel.py`；`src/app.py` 已挂载路由与错误处理。

## 源码

- `backend/src/domain/` 定义观测、算法、复核门槛和样本。
- `backend/src/routes/`、`schemas/`、`services/`、`models/` 分别处理 HTTP、数据结构、业务和查询。
- `backend/src/worker.py` 执行后台任务。PostgreSQL 保存队列和领取租约，Redis 加速唤醒并执行请求配额。
- `backend/migrations/` 保存数据库约束。角色、作业状态及审核枚举同时见 `backend/src/enums.py`。

本地开发使用 Python 3.11.2，容器构建时验证补丁版本。安装 `backend/requirements.txt` 并设置 `DATABASE_URL`、`REDIS_URL`、`JWT_SECRET` 后，在 `backend/` 执行 `uvicorn src.app:app` 及 `python -m src.worker`。也可以直接通过 Compose 验证完整工作流。

License: MIT
