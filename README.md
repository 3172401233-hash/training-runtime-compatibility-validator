# training-runtime-compatibility-validator

训练镜像更新框架版本后，`import` 成功并不代表运行时 ABI 一致：CUDA、NCCL、
驱动、自定义算子可能来自不同构建，问题往往在启动几分钟后的 collective 或
自定义 kernel 处才爆发。本仓库用 Python 3.8.2（纯标准库）实现两个协作组件，
在任务启动前基于**证据**计算每个训练任务的可运行节点与不可回退条件，并把
每次预检结果持久化，支持节点恢复轨迹审计。

- `preflight/graph.py` —— **兼容性图构建器** `CompatibilityGraphBuilder`：读取
  镜像 SBOM、动态库清单、框架版本、CUDA/NCCL ABI 目录、驱动能力、算子构建
  摘要和节点清单，构建类型化兼容性图，解析每个节点的 ABI 事实并产出冲突发现。
- `preflight/auditor.py` —— **运行前审计器** `PreflightAuditor` + `PreflightStore`：
  按任务要求逐节点执行闸门判定，选出一致的可运行舰队，输出不可回退条件，
  并把每次结果以 append-only 方式写入持久化 JSON 状态文件。
- `preflight/cli.py` —— 命令行入口（`python -m preflight.cli`）。

本工具只读取证据 JSON、写入审计状态，**不加载训练库、不启动 NCCL collective、
不执行任何训练或 kernel**。

## 快速开始

要求 Python 3.8.2+（仅使用标准库；已在精确的 CPython 3.8.2 与 Python 3.14
下运行全部测试）。

```bash
# 在仓库根目录运行全部测试（要求的验证命令）
python -m unittest

# 混合组合矩阵 + 10 秒规模预算验收（输出 JSON 报告）
python tools/acceptance_check.py

# 对内置混合集群夹具做预检（人类可读）
python -m preflight.cli --evidence tests/fixtures/cluster \
    --state /tmp/preflight-state.json

# 机器可读结果；只审计某个任务
python -m preflight.cli --evidence tests/fixtures/cluster \
    --state /tmp/preflight-state.json --json --task train-llm-h100

# 全舰队 NCCL 插件冲突的夹具，退出码为 2（blocked）
python -m preflight.cli --evidence tests/fixtures/conflict \
    --state /tmp/conflict-state.json
```

CLI 退出码：`0` 全部任务可运行；`2` 存在 blocked 任务；`1` 证据缺失/格式错误或
任务不存在。

## 证据输入

`--evidence` 可以是一个目录（按下表文件名读取）或一个打包的 JSON 文件。
`tests/fixtures/` 下提供三套可直接运行的夹具：`cluster/`（6 个混合节点 +
2 个任务）、`recovery/`（3 节点恢复演练）、`conflict/`（2 节点插件冲突舰队）。

| 文件 | 来源对应物 | 关键内容 |
| --- | --- | --- |
| `sbom.json` | 镜像 SBOM | 镜像 digest、组件清单（框架/CUDA/NCCL/算子）、声明版本与 ABI |
| `libraries.json` | 动态库（`ldconfig -p`/`ldd`/插件目录） | 每节点 `soname`、版本、`kind`、显式 `abi_id`/`family`、NCCL 插件接口与 `built_against_abi` |
| `frameworks.json` | 框架构建清单 | 框架名+版本+构建摘要，及其 `requires`（CUDA/NCCL/C++ ABI、驱动最低版本） |
| `abi_catalog.json` | CUDA/NCCL ABI 策略 | ABI 身份与家族、minor 回退策略、显式兼容边、NCCL 版本→插件接口支持表 |
| `operators.json` | 自定义算子构建摘要登记 | `build_summary`（内容哈希）、源码 commit、工具链、CUDA/NCCL ABI、`cxx11_abi`、`archs` |
| `nodes.json` | 节点清单 | 节点 id/标签/镜像 digest、驱动版本与 `max_cuda_version`、`capabilities`、GPU 计算能力、已装算子及构建摘要、健康状态 |
| `tasks.json` | 训练任务声明 | 所需节点数、引用框架、驱动下限与必需 capability、CUDA/NCCL 回退策略、必需算子摘要、集合通信一致性要求、不可回退条件列表 |

目录证据在进入判定前还会做结构校验：`abi_catalog.json`、`nodes.json`、
`tasks.json` 必须存在；`task_id`/`node_id` 不能为空或重复；`required_nodes`
必须是正整数；库清单引用的节点必须存在。结构错误由 CLI 以退出码 `1` 报告，
不会退化成“没有任务所以全部通过”。
任务引用的框架构建必须能在 `frameworks.json` 中按名称和版本解析；任务声明的
算子必须包含逻辑名和 `build_summary`；节点 driver/GPU/operators 字段类型也
会检查。

所有证据在进入判定前做规范化并计算 `sha256` 内容指纹（`EvidenceBundle.fingerprint`），
审计记录绑定该指纹；任一输入变化都会改变指纹，恢复演练测试据此区分轮次。

## 判定规则

### 1. 相同版本号不等于 ABI 兼容

ABI 匹配只认显式身份：`AbiRef(kind, abi_id, family, tags)`。版本字符串仅作为
证据展示，不参与 ABI 身份判定。`AbiCatalog.decide()` 返回四种决策：

- `exact`：`abi_id` 完全一致（`ABI_EXACT`）；
- `fallback`：命中目录声明的兼容边，或同一家族且策略允许 minor 回退
  （如 `cuda-12.4 -> cuda-12.1` 记录 `CUDA_MINOR_FALLBACK`），且任务策略
  允许回退；
- `mismatch`：跨 ABI 家族、精确身份策略、决定性 tag 不同（如
  `GLIBCXX_USE_CXX11_ABI` 1 vs 0）、回退被策略拒绝；
- `unknown`：ABI 身份未在目录登记、必需的决定性 tag 在提供证据中缺失，
  或同家族回退涉及未登记身份，均 **fail-closed** 拒绝。

典型反例在夹具中可见：`node-bad-plugin` 的过期插件版本号也是 `2.21.5`，
但接口是 `ncclNet_v10`、构建于 `nccl-2.18`，与宿主 `nccl-2.21` 冲突。

### 2. 驱动：版本下限与 capability 是两道独立闸门

- `driver.version >= driver.min_version` 只做数值比较（`DRIVER_VERSION_OK`
  / `DRIVER_VERSION_TOO_OLD`）；
- 每个 `required_capabilities` 单独校验：普通能力（如 `nccl_p2p`、`nvlink`）
  要求出现在 `driver.capabilities`；`sm_90` 类能力先查驱动声明，再用 GPU
  计算能力做数值佐证（`sm_80` 节点上的 A100 为 8.0，不满足 `sm_90`）。

因此 `node-a100-1` 驱动 `550.54.14` 远超下限 `525.60.13`，仍因缺少 `sm_90`
被拒绝（`DRIVER_CAPABILITY_MISSING`）。此外还校验驱动上报的
`max_cuda_version` 是否覆盖框架构建的 CUDA 版本。

### 3. CUDA 回退是显式、留痕、可被任务关闭的路径

`node-h100-2` 观察到 `libcudart.so.12.1.4`（`cuda-12.1`），框架构建于
`cuda-12.4`。目录中同属 `cuda12` 家族且有声明兼容边，任务 `cuda.fallback`
为 `allow`，于是该节点判定为 `fallback` 但仍 eligible，结果中记录
`CUDA_MINOR_FALLBACK` 事件与完整证据；若任务设 `cuda.fallback: "deny"` 或
提供的是 `cuda-11.8`（跨大版本家族），则硬拒绝。

### 4. NCCL 与插件冲突属于不可回退闸门

- 集合通信任务默认 `nccl.fallback: "deny"`：参与节点的宿主 NCCL 必须与
  框架要求的 `abi_id` 精确一致（`nccl-2.21`）；
- 构建器对每个 NCCL 插件产出静态发现：
  - `NCCL_PLUGIN_INTERFACE_MISMATCH`：插件接口不在宿主 NCCL 支持表内；
  - `NCCL_PLUGIN_ABI_MISMATCH`：插件 `built_against_abi` 与宿主 NCCL 不兼容；
  - `NCCL_PLUGIN_DUPLICATE_TRANSPORT`：同一 transport（如 `ib`）存在多个
    不同插件（符号/加载冲突）；
  - `NCCL_HOST_LIBRARY_MISSING`。
- 审计器还要求至少一个插件提供任务指定接口（如 `ncclNet_v12`）且构建 ABI
  兼容；即使存在“看起来可用”的新插件，只要插件集合有冲突发现，节点仍被
  `NCCL_PLUGIN_CONFLICT` 拒绝。

### 5. 自定义算子按构建摘要匹配，不看包名

任务要求 `(name, build_summary)`；节点安装算子必须同时满足逻辑名与构建摘要
精确相等（`OPERATOR_BUILD_MATCH`）。包名/版本只作为证据展示：

- 同名算子完全缺失 → `OPERATOR_PACKAGE_MISSING`（证据含已装算子名/包列表）；
- 包 `custom_ops_attn` 版本 `1.2.0` 存在，但摘要为旧构建
  `sha256:bbb…`（CUDA 11.8、`cxx11_abi=0`、仅 `sm_80`）而任务要求
  `sha256:aaa…` → `OPERATOR_BUILD_MISMATCH`；
- 摘要命中 `operators.json` 登记时，进一步带出 commit/工具链/arch/C++ ABI
  作为证据；未登记摘要只产生 `OPERATOR_BUILD_UNREGISTERED` 警告，不影响
  按摘要本身的精确匹配。
- 精确命中的算子还要通过关联校验：`build.archs` 必须与节点 GPU 计算能力
  或驱动上报的 `sm_*` 架构对应，否则记 `OPERATOR_ARCH_UNSUPPORTED`；算子
  构建登记的 CUDA ABI 按任务 CUDA 策略与节点运行时兼容；算子构建登记的
  NCCL ABI 必须与宿主 NCCL 精确兼容。
- 任务声明了 C++11 ABI 而精确命中的算子缺少 `cxx11_abi` 元数据时，不再
  按“无法验证但放行”处理，而是记录 `CXX11_ABI_UNVERIFIED` 并阻止节点，
  避免不可回退条件因采集字段缺失被绕过。

### 6. 任务级舰队选择与不可回退条件

逐节点闸门通过后，审计器按宿主 NCCL ABI 对 eligible 节点分组，取最大一致组
（平局按节点清单顺序），再按节点 id 排序选取前 `required_nodes` 个作为
`runnable_nodes`；不足则 `decision=blocked` 并给出 `shortfall` 与
`INSUFFICIENT_RUNNABLE_NODES` / `COLLECTIVE_NCCL_INCOHERENT`。

每个任务输出 `non_fallback_conditions`（默认
`driver_capability`、`operator_build_summary`、`nccl_abi_exact`、
`nccl_plugin_abi`、`cxx11_abi`），逐项给出 `satisfied/violated` 与按节点
的检查证据；这些条件不允许用“版本接近/包名相同/能力可近似”来回退。CUDA minor
回退因为是策略显式允许的路径，不属于不可回退条件。

## 持久化预检结果

`PreflightStore` 指定的状态文件结构为：

```json
{
  "schema_version": 1,
  "tasks": {
    "train-recov-3": {
      "records": [
        {"sequence": 1, "task_id": "train-recov-3", "recorded_at": "...",
         "input_fingerprint": "sha256:...", "result": {"decision": "blocked", "...": "..."}},
        {"sequence": 2, "recorded_at": "...", "result": {"decision": "blocked"}},
        {"sequence": 3, "recorded_at": "...", "result": {"decision": "runnable"}}
      ]
    }
  }
}
```

- 每次 `auditor.audit()` 追加一条带递增 `sequence`、UTC 时间戳、输入指纹和
  完整 `AuditResult` 的记录；写入采用临时文件 + `os.replace` 原子替换。
- 状态写入还使用 `fcntl.flock` 进程级锁，避免调度器多进程并发审计同一
  状态文件时发生读-改-写覆盖。
- 新进程/新 `PreflightStore` 实例读取同一文件即可获得完整历史；
  `store.latest(task_id)` 取最近一次结果。
- `tests/test_persistence_recovery.py` 复制 `recovery/` 夹具到临时目录，
  分三轮改写 `nodes.json`（先补装算子、再刷新节点能力），每轮用全新
  auditor/store 实例审计，断言决策轨迹 `blocked -> blocked -> runnable`、
  候选节点 `1 -> 2 -> 3`、指纹变化以及磁盘上 3 条历史记录。

## 作为库使用

```python
from preflight import (
    load_evidence,
    CompatibilityGraphBuilder,
    PreflightAuditor,
    PreflightStore,
)

bundle = load_evidence("tests/fixtures/cluster")
graph = CompatibilityGraphBuilder().build(bundle)
auditor = PreflightAuditor(PreflightStore("/tmp/preflight-state.json"))
for task in bundle.tasks:
    result = auditor.audit(task, graph)
    print(result.task_id, result.decision, result.runnable_nodes)
```

`graph.to_dict()` 输出实体、类型化边和每节点画像，可用于接入调度平台或
生成审计报告；`AuditResult.to_dict()` 可直接 JSON 序列化。

## 测试覆盖

运行 `python -m unittest` 收集 `tests/test_*.py`，共 39 个用例：

| 要求场景 | 测试位置 |
| --- | --- |
| 混合节点（6 节点不同状态逐节点判定） | `tests/test_cluster_audit.py` 的 `test_decision_selects_exactly_two_runnable_nodes`、`test_mixed_nodes_capability_trap` |
| 驱动版本达标但缺 capability 仍拒绝 | `test_mixed_nodes_capability_trap` 与 `tests/test_abi_rules.py` |
| CUDA 回退（允许留痕 / 策略拒绝 / 跨大版本） | `test_cuda_minor_fallback_recorded_as_evidence`、`tests/test_abi_rules.py` |
| NCCL 插件冲突（接口/构建 ABI/重复 transport，全冲突舰队 blocked） | `test_nccl_plugin_conflict_rejects_node`、`ConflictFleetTest`、`tests/test_graph_builder.py` |
| 算子缺包 | `test_operator_package_missing` |
| 算子按构建摘要匹配（同名同版本包但摘要不同） | `test_operator_build_summary_mismatch_ignores_package_name` |
| 部分节点恢复 + 持久化轨迹 | `tests/test_persistence_recovery.py` |
| 版本号≠ABI、tag 决定性、fail-closed | `tests/test_abi_rules.py` |
| 图构建/跨源对账/指纹稳定性 | `tests/test_graph_builder.py` |
| CLI 退出码与 JSON 输出 | `tests/test_cli.py` |
| 混合矩阵零错放、合法组合零误拒、10 秒规模预算 | `tests/test_acceptance_matrix.py`、`tools/acceptance_check.py` |
| 缺失决定性 tag、未登记同家族身份 fail-closed | `tests/test_abi_rules.py`、`tests/test_acceptance_matrix.py` |
| 算子架构/关联 ABI、C++ 元数据缺失硬失败 | `tests/test_acceptance_matrix.py` |
| 空证据、重复 ID、非法节点数、未解析框架 | `tests/test_evidence_validation.py` |

## 预检证据与实际运行时的边界

本工具是**运行前的静态证据审计器**，它的结论边界需要明确：

- 它消费的是采集到的声明性/清单性证据（SBOM、库清单、驱动上报能力、算子
  构建摘要、节点清单），**不会** `dlopen` 任何 `.so`、不会调用 CUDA/NCCL
  运行时、不会查询实时 GPU/驱动状态、不会建立集合通信、不会运行自定义
  kernel 或训练步骤。测试全部基于 `tests/fixtures/` 下的 JSON 与合成证据，
  不执行真实训练。
- `runnable` 的含义是：“在输入证据自洽且 ABI/能力/构建摘要策略被正确编码
  的前提下，存在满足全部硬闸门的一致节点集合”。它不是对任务运行时必然
  成功的保证：硬件故障、NVLink/IB 链路问题、运行时环境变量（如
  `NCCL_NET_PLUGIN`）、实际符号协商、PTX/JIT、显存/拓扑、框架内部 bug 等
  仍可能在几分钟后导致 collective/kernel 崩溃。
- ABI 兼容规则来自 `abi_catalog.json` 这一**项目维护的策略数据**（含声明
  兼容边与家族回退策略），不是对上游 CUDA/NCCL ABI 保证的实时验证；接入
  真实环境时应由平台维护者依据官方兼容性说明更新目录，并让采集端保证
  `abi_id`/`build_summary` 来自构建系统的真实元数据。
- 证据的新鲜度取决于采集链路：节点清单与库清单应在调度前由 agent 重新
  采集；状态文件记录的是历次预检决策，可作为准入审计轨迹，但不能替代
  编排器的实时健康检查、设备检查或运行时看门狗。
- `fallback` 表示“策略允许且证据匹配的回退路径已被记录”，不代表回退在
  所有运行条件下都安全；不可回退条件（算子摘要、NCCL ABI/插件、驱动
  能力、C++ ABI）在任何策略配置下都不会被版本号或包名近似绕过。

接入真实集群时，只需把现有采集结果转换为上述七个 JSON（SBOM 可由镜像构建
工具生成，库清单可由 `ldconfig -p`/`ldd`/插件目录扫描生成，驱动能力来自
`nvidia-smi`/驱动查询，算子摘要来自构建系统的哈希清单），再调用
`CompatibilityGraphBuilder` 与 `PreflightAuditor` 即可。

## 量化验收矩阵

`preflight/acceptance.py` 使用同一套 ABI 目录确定性生成混合证据，不依赖 GPU、
训练库或网络。默认命令 `python tools/acceptance_check.py` 当前覆盖 198 个
用例：172 个合法组合（驱动版本/能力来源、A100/H100、CUDA exact/minor
fallback、NCCL patch 版本、插件版本重标签、未登记但摘要精确的算子、镜像
digest 等）和 26 个不兼容组合（旧驱动、缺 capability、CUDA 跨大版本/策略
拒绝/缺失、NCCL ABI 漂移、插件接口/构建 ABI/重复 transport、算子缺包/摘要
错配、C++ ABI 不一致或元数据缺失、算子架构不支持等）。

本机 Python 3.14 下一次默认运行的结果是：错误放行 `0`、合法任务误拒 `0`、
误拒率 `0.0`；矩阵约 `0.10s`。规模探针为 256 个节点、4 个任务并序列化
完整 JSON，总耗时约 `0.49s`、输出约 5.5 MB，低于 10 秒预算。可用
`--legal-samples`、`--scale-nodes`、`--scale-tasks` 扩大规模；例如
`--legal-samples 320 --scale-nodes 2048 --scale-tasks 8` 的完整序列化
场景约 `7.45s`，仍在预算内。该矩阵证明规则在合成证据上的判定和性能表现，
不能替代真实集群的采集新鲜度、硬件健康和运行时看门狗。

## 目录结构

```
preflight/
  versions.py    # 版本字符串数值比较（仅用于版本下限）
  models.py      # AbiRef / Finding / NodeInfo / LibraryRecord / OperatorBuild 等
  abi.py         # AbiCatalog：ABI 身份、家族策略、兼容边、插件接口
  evidence.py    # 七类证据加载与内容指纹
  graph.py       # CompatibilityGraphBuilder / CompatibilityGraph / NodeProfile
  auditor.py     # 闸门判定、舰队选择、AuditResult、PreflightStore、PreflightAuditor
  cli.py         # 命令行
  acceptance.py  # 混合组合矩阵、错放/误拒统计、规模性能探针
  __main__.py    # python -m preflight
tests/
  fixtures/      # cluster / recovery / conflict 三套 JSON 证据
  support.py     # 测试辅助
  test_*.py      # 39 个 unittest 用例
tools/
  acceptance_check.py  # 验收矩阵命令行入口
```
