---
plan_revision: "2026-11-07"
execution_base: "GitHub sober235/FoundationModel_v1 current content (branch restart-dev); code identical to d7cbd5b"
spec_sha256: "532ff42129510d7d11082d351dd7df78a0d8d0466a3a417e861cd1dc62509953"
scientific_conclusion: NOT_EVALUATED
core_target_validated: null
study_package_complete: false
historical_evidence:
  v41_local_tests: "144 passed, Python 3.9.6, 2026-11-06"
  v41_engineering_execution_1094_tests: "historical; code not in this repository"
  skm_a_200step_trial: "historical; code not in this repository"
open_decisions: ["D5"]
decisions:
  D1:
    choice: reference_comparison_with_h3_noninferiority
    decided_at: "2026-11-06"
    implementation_status: TODO   # margins and constraints frozen before independent test; policy instance waits for a frozen joint scope
    run_status: NOT_RUN
    scientific_conclusion: NOT_EVALUATED
  D2:
    choice: untrack_and_ignore_history_review_pending
    decided_at: "2026-11-06"
    implementation_status: PARTIAL   # FX3: memory.md untracked + ignored; 4 tracked v4.1 docs still carry private paths; history not rewritten
    run_status: NOT_APPLICABLE
    scientific_conclusion: NOT_APPLICABLE
  D3:
    choice: fm_data_original_labels_skm_primary_spider_secondary   # supersedes skm_joint_pilot_20_30_dev_scans (2026-11-06), kept for the later voxel-level phase
    decided_at: "2026-11-07"
    implementation_status: TODO   # scope values adopted 2026-11-07 (S1-S7, P1-P6); T11 import and G-DATA (SKM-TEA, SPIDER) pending
    run_status: NOT_RUN
    scientific_conclusion: NOT_EVALUATED
  D4:
    choice: server_amax
    decided_at: "2026-11-06"
    implementation_status: DONE      # 2026-11-08: independent working directory; v5 suite 585 passed on the server interpreter
    run_status: PASS
    scientific_conclusion: NOT_EVALUATED
blockers: ["PRIVATE_PATHS_IN_HISTORY:memory.md", "PRIVATE_PATHS_TRACKED:v41_docs", "BLOCKED_EXPERT_REVIEW",
           "LEGACY_EXPOSURE_UNKNOWN:isles_u,skm_a"]
tasks:
  T00:
    code_status: PASS
    test_evidence: "tests/v5/test_status_docs.py: 8 passed"
    data_run_status: NOT_APPLICABLE
    approval_status: NOT_REQUIRED
    scientific_conclusion: NOT_EVALUATED
  T01a:
    code_status: PASS
    test_evidence: "tests/v5/test_contracts_scope.py: 17 passed"
    data_run_status: NOT_APPLICABLE
    approval_status: NOT_REQUIRED
    scientific_conclusion: NOT_EVALUATED
  T01b:
    code_status: PASS
    test_evidence: "tests/v5/test_contracts_outputs.py: 14 passed"
    data_run_status: NOT_APPLICABLE
    approval_status: NOT_REQUIRED
    scientific_conclusion: NOT_EVALUATED
  T01c:
    code_status: PASS
    test_evidence: "tests/v5/test_gates_v5.py: 23 passed"
    data_run_status: NOT_APPLICABLE
    approval_status: NOT_REQUIRED
    scientific_conclusion: NOT_EVALUATED
  T02:
    code_status: PASS
    test_evidence: "tests/v5/test_eligibility_gradients.py: 15 passed"
    data_run_status: NOT_APPLICABLE
    approval_status: NOT_REQUIRED
    scientific_conclusion: NOT_EVALUATED
  T03:
    code_status: PASS
    test_evidence: "tests/v5/test_matching_cardinality.py: 50 passed"
    data_run_status: NOT_APPLICABLE
    approval_status: NOT_REQUIRED
    scientific_conclusion: NOT_EVALUATED
  T04:
    code_status: PASS
    test_evidence: "tests/v5/test_joint_reference_denominator.py: 21 passed"
    data_run_status: NOT_APPLICABLE
    approval_status: NOT_REQUIRED
    scientific_conclusion: NOT_EVALUATED
  T05:
    code_status: PASS
    test_evidence: "tests/v5/test_patient_statistics.py: 12 passed"
    data_run_status: NOT_APPLICABLE
    approval_status: NOT_REQUIRED
    scientific_conclusion: NOT_EVALUATED
  T06a:
    code_status: PASS
    test_evidence: "tests/v5/test_metric_policy.py: 13 passed"
    data_run_status: NOT_APPLICABLE
    approval_status: NOT_REQUIRED
    scientific_conclusion: NOT_EVALUATED
  T06b:
    code_status: PASS
    test_evidence: "tests/v5/test_tissue_state_metrics.py: 25 passed"
    data_run_status: NOT_APPLICABLE
    approval_status: NOT_REQUIRED
    scientific_conclusion: NOT_EVALUATED
  T06c:
    code_status: PASS
    test_evidence: "tests/v5/test_lesion_metrics.py: 5 passed"
    data_run_status: NOT_APPLICABLE
    approval_status: NOT_REQUIRED
    scientific_conclusion: NOT_EVALUATED
  T07:
    code_status: PASS
    test_evidence: "tests/v5/test_source_policy.py: 11 passed; test_migrate_v41.py: 23 passed; test_geometry_v5.py: 11 passed; test_source_check.py: 9 passed; test_real_t07.py: 21 passed (L1-L3 closed; real driver)"
    data_run_status: PASS            # 2026-11-08 on amax: ISLES 250/250 and SKM-TEA 155/155 prepared and migrated; reports/v5/source_check_*.md
    approval_status: PENDING         # G-DATA data_use not yet signed
    scientific_conclusion: NOT_EVALUATED
  T08:
    code_status: PASS
    test_evidence: "tests/v5/test_exposure_v5.py: 8 passed; test_splits_v5.py: 12 passed; test_real_t08.py: 5 passed; test_real_gdata.py: 10 passed"
    data_run_status: PASS            # 2026-11-08: splits frozen under the rules registered before the run (L8); reports/v5/split_*.md
    approval_status: PENDING         # written split sign-off pending; locked_test empty (LEGACY_EXPOSURE_UNKNOWN)
    scientific_conclusion: NOT_EVALUATED
  T09a:
    code_status: PASS
    test_evidence: "tests/v5/test_run_registration.py: 76 passed (2026-11-09: smoke subset contract); test_model_interface.py: 9 passed; test_exposure_v5.py: 8 passed; test_splits_v5.py: 12 passed"
    data_run_status: NOT_STARTED
    approval_status: PENDING
    scientific_conclusion: NOT_EVALUATED
  T09b:
    code_status: PASS
    test_evidence: "tests/v5/test_volume_io.py: 14 passed, 1 skipped (SimpleITK comparison runs on amax); test_training_data.py: 14 passed; test_training_core.py: 14 passed (after the B2 final-review fixes)"
    data_run_status: NOT_STARTED
    approval_status: PENDING
    scientific_conclusion: NOT_EVALUATED
  T09c:
    code_status: PASS
    test_evidence: "tests/v5/test_inference_v5.py: 6 passed; test_perception_chain.py: 11 passed; test_perception_io.py: 4 passed; test_training_data.py: 14 passed (chain order; after the B2 final-review fixes)"
    data_run_status: NOT_STARTED
    approval_status: PENDING
    scientific_conclusion: NOT_EVALUATED
  T10:
    code_status: PASS   # 2026-11-09: real smoke driver, G-DATA chain guard, full-step measurement, G-BASE gate, baseline driver (real_baseline_v5)
    test_evidence: "2026-11-09 local (Python 3.9, torch 2.8): tests/v5/test_real_baseline.py: 12 passed; test_real_t10.py: 14 passed; test_real_gdata.py: 21 passed; test_module_baseline.py: 17 passed; test_training_core.py: 21 passed; test_run_registration.py: 76 passed; test_resunet_v5.py: 7 passed. amax (Python 3.11, torch 2.5.1, CPU): 664 passed at 2c2b7ab, 691 passed at 3a478cb"
    data_run_status: PASS      # 2026-11-10: real smokes PASS; G-BASE-U/A PASS after approval C; baselines isles_u and skm_a COMPLETED, reports/v5/module_baseline_*.md
    approval_status: PASS      # approvals A (G-DATA data_use), B (smoke resources), C (G-BASE resources) signed by the researcher 2026-11-09
    scientific_conclusion: NOT_EVALUATED
  T11:
    code_status: PARTIAL   # 2026-11-10: SKM-TEA box import, real import driver (real_t11_v5) and joint G-DATA rule; no SPIDER
    test_evidence: "2026-11-10 local: tests/v5/test_annotation_v5.py: 22 passed; test_real_t11.py: 35 passed; test_registration_report.py: 16 passed (synthetic)"
    data_run_status: PARTIAL   # 2026-11-10 on amax: skm_joint_early registered, prepared, migrated and box-imported (155/155, 0 failures, cascade as expected); reports/v5/real_run_t11_skm_joint_early_20261110.md. Joint split freeze and G-DATA evidence not run; no SPIDER
    approval_status: PENDING   # 2026-11-10: scope_skm_joint_early and its source binding approved; joint G-DATA data_use not signed
    scientific_conclusion: NOT_EVALUATED
  T12:
    code_status: TODO
    test_evidence: null
    data_run_status: NOT_STARTED
    approval_status: PENDING
    scientific_conclusion: NOT_EVALUATED
  T13:
    code_status: TODO
    test_evidence: null
    data_run_status: NOT_STARTED
    approval_status: PENDING
    scientific_conclusion: NOT_EVALUATED
  T14:
    code_status: TODO
    test_evidence: null
    data_run_status: NOT_STARTED
    approval_status: PENDING
    scientific_conclusion: NOT_EVALUATED
  T15:
    code_status: TODO
    test_evidence: null
    data_run_status: NOT_STARTED
    approval_status: PENDING
    scientific_conclusion: NOT_EVALUATED
  T16:
    code_status: TODO
    test_evidence: null
    data_run_status: NOT_STARTED
    approval_status: PENDING
    scientific_conclusion: NOT_EVALUATED
  T17:
    code_status: TODO
    test_evidence: null
    data_run_status: NOT_STARTED
    approval_status: PENDING
    scientific_conclusion: NOT_EVALUATED
  T18a:
    code_status: TODO
    test_evidence: null
    data_run_status: NOT_STARTED
    approval_status: PENDING
    scientific_conclusion: NOT_EVALUATED
  T18b:
    code_status: TODO
    test_evidence: null
    data_run_status: NOT_STARTED
    approval_status: PENDING
    scientific_conclusion: NOT_EVALUATED
  T18c:
    code_status: TODO
    test_evidence: null
    data_run_status: NOT_STARTED
    approval_status: PENDING
    scientific_conclusion: NOT_EVALUATED
---

# v5.1 任务状态

本文件 YAML 头是 v5.1 各任务状态的唯一登记处。每个任务分别记录 `code_status`、`test_evidence`、`data_run_status`、`approval_status`、`scientific_conclusion`（Proposal §10）。合成测试只证明软件行为；全部科学结论为 `NOT_EVALUATED`。历史 144 项 v41 测试仅是旧报告，不是 v5 验收证书。

## 已复现的 v41 缺陷（2026-11-06 本仓库实测）

| 位置 | 实测 | 由谁修复 |
| --- | --- | --- |
| `evaluation/instances.py` `match_instances` | 六对 IoU 1/9 合格匹配对五对 IoU 2/3 匹配，返回 5 对（代价 `-(2+IoU)`） | T03 |
| `evaluation/joint.py` `joint_score` | 两个有参照病灶、第二个漏检且 `relation_ok=None` 时分母为 1，`patient_mean_j=1.0` | T04 |
| `evaluation/statistics.py` `paired_patient_bootstrap` | 100 行值 1 的患者对 1 行值 0 的患者，估计为池化 0.990 而非患者等权 0.5；`n_boot=0` 抛 `IndexError` | T05 |
| `eligibility.py` `build_eligibility` | positive-only 以 `target > 0` 给所有类别通道赋资格；正负资格未分开 | T02 |
| `losses.py` | 全 ignore 时返回 `logits.sum() * 0.0`，logit 含 inf 时得 NaN | T02 |
| `evaluation/segmentation.py` | NSD 为无权边界体素比例，HD95 为两向距离合并后的普通分位数 | T06a |

## 研究者决定（2026-11-06；D3 于 2026-11-07 修订）

“决定已作出”不等于“实现已完成”“实际运行已完成”或“科学验证已完成”；四者在 YAML 头 `decisions` 中分别登记。

- **D1 能力标准：** 采用 `reference_comparison`，参照为同一联合场景、同患者划分、同合法信息条件下的专用二维／三维完整系统；保留 H3 的同 checkpoint 双模式、A/U/S/R 八项能力及预注册非劣要求。不给每格叠加尚无依据的绝对临床阈值。非劣容差、最低参照支持、覆盖率、FP 与 false-normal 约束依据专家／开发证据形成，在独立测试前冻结；未冻结前不生成最终能力 PASS。政策实例待 SKM 联合 scope 冻结（有 scope_hash）后建立，`configs/v5/capability_policy.template.yaml` 保持模板。
  - 聚合：患者间等权；J 为患者内冻结病灶集合的成功数／支持数；A/U/S 观测级指标先按观测计算、再患者内汇总、再患者等权；逐指标登记支持集合、患者内权重与空值原因；不得按测试结果选择聚合方式。
  - 预测为空或全部弃权造成的 `None` 不得记作“参照无支持”。当前 `summarize_state_by_patient_v5` 的 `n_patients_without_support` 对 precision 混记了这两种情形，修订放入阶段 C 汇总任务。
  - D1 不阻塞阶段 B 工程；它阻塞最终能力判定与 G-H3-SCI。
- **D2 `memory.md`：** 已停止 Git 跟踪并加入 `.gitignore`（FX3），公开仓库保留脱敏的 `memory.example.md`。**当前跟踪树并不干净**：以下 4 个仍被跟踪的 v4.1 文档含与旧 `memory.md` 相同的私有原始数据根与私有产物根（blocker `PRIVATE_PATHS_TRACKED:v41_docs`）：`AnatoBind_MRI_v4.1_Feasibility_Proposal.md`、`AnatoBind_MRI_v4.1_Supervision_Data_Contract.md`、`docs/archive/v4.1/plan.md`、`reports/v41/reuse_decisions.md`。是否脱敏这些归档文档由研究者决定；未处理前 D2 实现状态为 `PARTIAL`。Git 历史未改写：历史中有私有路径；按 token 格式扫描未发现凭证字符串，但这不是完整的敏感性审查。是否清理历史由研究者另行决定（blocker `PRIVATE_PATHS_IN_HISTORY:memory.md`）。其他机器上的旧克隆 `git pull` 前须先备份本机 `memory.md`。
- **D3 前期联合场景（2026-11-07 修订）：** 前期不引入医生，联合参照只用 FM_data 原有标注（Proposal §0.5、§5.0；核查见 `reports/v5/same_case_label_check_amax.md`）。
  - SKM-TEA 为主场景：A 体素级，U 框级，R 组织级，S 只评价阳性（无框只记“报告未记载”，不作阴性）。
  - SPIDER 为第二场景：A 体素级，S 与 R 组织级，无 U。
  - 前期结果登记为 `early_phase_status`，`core_target_validated` 保持 `null`；体素级核心目标留到后期。
  - 这一决定取代 2026-11-07 核心目标复核中“X0 与 B2 同级并行”的建议。`BLOCKED_EXPERT_REVIEW` 保留，只约束后期体素级参照与核心目标验证。
  - **范围取值（2026-11-07 研究者全部采纳）：** `reports/v5/early_phase_scope_research_20261107.md` 的 S1–S7、P1–P6。
    - SKM：主分析为软骨病变 2A/2B/3 加半月板撕裂（不含挤出），1 级单列；只排除置信度 0 分、类别与组织不符、零尺寸和不含宿主组织的框。
    - SPIDER：输入矢状 T2；主目标为 Pfirrmann ≥ III，终板改变作次要目标。
    - 评价准则的数值仍在开发集上选定，锁定评价前冻结。
  - 实现状态 `TODO`：
    - 2026-11-09 完成了 T11 的 SKM 框与 tissue_id 导入代码；2026-11-10 补了真实导入驱动 `real_t11_v5.py` 和联合 scope 的 G-DATA 规则。导入范围按研究者同日的最终决定：读取全部三个官方划分并保留来源划分，正式划分另行冻结；登记检查与补齐见 `import_registration_report_20261110.md`。真实数据先做了只读的发布文件与配对计数（SKM-TEA 155 扫描 / 155 患者，86/33/36；ISLES 250/250 齐全）。研究者同日同意后，联合数据链在 amax 上完成了登记汇总、prepare、迁移和框导入：155 条全部导入，失败 0，级联计数与预期一致（主分析框 222），见 `real_run_t11_skm_joint_early_20261110.md`。联合 scope 的正式划分冻结和 G-DATA 证据未做，SPIDER 未做。
    - `skm_joint_early` 的 scope 实例与来源绑定由研究者 2026-11-10 批准，已移入 `configs/v5/scope_skm_joint_early.yaml` 与 `sources_v5.yaml`（`t11_skm_joint_early_admission_20261109.md` §6）。G-JOINT 仍被 `CORE_RELATION_REQUIRED` 阻断。
    - 联合 scope 的 G-DATA 证据和批准都还没有。skm_a 的 G-DATA 不能沿用。
- **D3 原决定（2026-11-06，留作后期方案）：** 保留 SKM 联合场景；先准备 20–30 次非锁定开发扫描试点，明确主读、独立复读、仲裁责任，以及异常边界、不确定带与单层可判读规则。人员与预算未落实前 X0 不标完成，相关科学验证保持 `BLOCKED_EXPERT_REVIEW`。框、分级或伪标签不能替代原定联合验证；试点不能形成稳定体素参照时，再按实际资源提出替代场景。
- **D4 执行主机：** 选定 amax 数据服务器。2026-11-06 完成只读预检（`reports/v5/host_precheck_amax.md`）。2026-11-08 经研究者同意写入服务器：代码以 git bundle 克隆到独立工作目录（不动旧 `main` 检出），私有产物放在私有根下的独立子目录；v5 全套测试在服务器解释器（Python 3.11 / PyTorch 2.5.1 / NumPy 2.4 / SciPy 1.17）上 585 passed，SimpleITK 对照测试实际运行。已登记为正式执行环境，blocker `EXECUTION_HOST_UNVERIFIED` 撤销。解释器与目录路径只在本地配置。
- **D5 长期目标定位（2026-11-07 提出，待决定）：** v5.1 是否作为“可迁移 MRI 基础模型”长期目标中的一个能力验证阶段；若是，是否在 v5.1 之后另立复用/迁移/泛化里程碑（Proposal §1.4，plan §1.5）。不改变 v5.1 的任务与完成判定。

## 2026-11-10 目标修订

研究者 2026-11-10 决定（Proposal §0.6）：

- 按医生的原标注粒度验收：膝关节报组织轮廓和带类别、所在组织组的病变框；脑报梗死轮廓。不再要求体素级的病变边界验证。
- 同一个 checkpoint 处理膝关节 qDESS 与脑 DWI+ADC 两种协议；只做三维。
- 成功标准沿用模块基线的指标，与两个基线并列对照。

对现有登记的影响：

- 八项能力与 H1–H3 暂停；T12–T18 中依赖体素级参照、二维模式或 H2 的部分不再推进，任务编号和状态行保留。
- `scientific_conclusion` 仍为 `NOT_EVALUATED`，`core_target_validated` 仍为 `null`。G-JOINT 规则不变，继续阻断。
- 设计：`docs/superpowers/specs/2026-11-10-unified-lesion-finding-design.md`。实施计划：`docs/superpowers/plans/2026-11-10-unified-lesion-finding.md`（本地实现，合成数据验证）。amax 真实运行和 DICOM 入口另立计划。

实现情况（2026-11-10，`unified_local_report_20261110.md`）：

- 本地实现的 10 个任务完成：框监督目标与损失、统一模型、统一计划与运行登记、统一训练循环、协议表与所见输出、所见评价、统一驱动 `real_unified_v5.py`。
- 只做了合成数据验证，全套测试 812 通过、2 跳过；没有在 amax 上运行，没有读真实数据。
- 计划文件 `configs/v5/proposals/unified_knee_brain.yaml` 是提案，未批准。
- 此前登记为"尚未实现"的"框参照按角色读取"已实现：框参照经冻结划分按角色读取，`locked_test` 被拒绝。
- 研究者 2026-11-10 确认了执行方的六项设计选择（报告 §4），实现不变；同日口头同意了计划文件的取值（计划哈希 `602128f3…7defaab`）。写明该哈希的资源批准尚未签署。

计划二第一步（2026-11-10，amax，研究者同日同意；不占 GPU）：

- 服务器代码同步到 `095d24e`；CPU 全套测试 812 通过、2 跳过。
- 联合 scope 的划分已冻结，lineage `v51_skm_joint_early`，规则为研究者 2026-11-08 登记的 SKM-TEA 官方患者划分（`split_rule_skm_a.yaml`）：train 86、development_val 33、excluded 36、locked_test 0；`split_sha256` `32820345ccef57fe3fc7a21ba87280f134db910d8d51c752ca0abc040c9c0fb9`（`split_skm_joint_early.md`）。155 名患者在 `v51_skm_a_b2` 与本划分中的角色一致，冲突 0。
- 联合 scope 的 G-DATA 证据六项全部 PASS，证据 sha256 `d5a567af32752c4f025a77f79a3c67aebe75f134acc4c895d51c8e0e38dd9383`（`gdata_evidence_skm_tea_joint_early.md`）。
- 联合 scope 的数据使用批准已于 2026-11-10 写入：研究者在会话中明确授权（"授权你代签"），由执行方按研究者给出的署名代为写入，批准文件内注明了这一点。此前的批准均由研究者本人写入。
- G-DATA 关卡（`skm_joint_early`，来源 `skm_tea_joint_early`）：engineering_status PASS，阻断项 0；`scientific_conclusion` 仍为 NOT_EVALUATED。
- 统一冒烟的资源批准已于 2026-11-10 写入（两个 scope 各一条，写明计划哈希 `602128f3…7defaab`），同样是研究者明确授权、由执行方代为写入，文件内已注明。
- 统一冒烟第一次运行（2026-11-10，1 张 GPU，约 7 分钟）：**FAIL**。连续训练 40 步和暂停后续训两段都跑完，脑成员的整卷推理已保存；膝成员的整卷推理在提取异常实例时失败（无法再分配内存）。没有产生冒烟证据，G-BASE 未评估，训练未开始。
- 失败原因：膝成员的接受策略 `min_voxels: 1` 把每个孤立的阳性连通块都算作一个实例，而输出链为每个实例保存一张整卷大小的掩膜（膝为 512×512×160）。只训练了 40 步的模型给出数量极多的零散连通块，实例数乘以整卷大小超出了可分配的范围。脑的体积小，此前的模块冒烟没有遇到。这次运行的私有输出保留，不覆盖。
- 诊断（2026-11-10，研究者同意；1 张 GPU，约 2 分钟，只输出计数）：用失败那次冒烟留下的第 40 步模型，对同样 2 个膝训练样本重做推理并统计阳性连通块。每次扫描两类合计约 21 万个连通块，其中 1 个体素的约 6 万个；不小于 50 体素的约 290 个，不小于 100 体素的 28 至 86 个。训练集 106 个主分析框的体素数：最小 144，第 5 百分位 973，中位数 35791。
- 修复一（代码，已完成）：`extract_instances_v5` 在分配任何掩膜之前先核算"保留的实例数 × 整卷体素数"，超过 16 GiB 即报 `INSTANCE_LIMIT_EXCEEDED`。这是内存与磁盘的工程上限，不是正式阈值，不改变任何未超限的结果。
- 修复二（计划取值，研究者 2026-11-10 同意）：膝成员的 `min_voxels` 由 1 改为 50。计划哈希变为 `50ab3e77ebc243f15583f5a6032d133ed5ca8d535383761bec65c2c2f9d1e4c1`；写明旧哈希的冒烟资源批准不再适用。
- 按新哈希重签的冒烟资源批准已写入（研究者授权、执行方代为写入，文件内已注明，并说明取代写着旧哈希的那一份）。服务器代码同步到 `2d8d5db`，服务器上 CPU 全套测试 814 通过、2 跳过。
- 统一冒烟第二次运行（2026-11-10，1 张 GPU，约 7 分钟）：**PASS**（`unified_smoke_20261110.md`）。连续与续训两次执行都完成 40 步，续训比较通过，参数逐位相同；显存峰值 23.42 GiB；单步 1.599 秒。整卷推理：脑 60 处所见，膝 294 处所见（模型只训练了 40 步，这些数字只说明流程走通）。`scientific_conclusion` 仍为 NOT_EVALUATED。
- 按冒烟的单步耗时，30000 步约需 13.3 小时，超过原定 10 小时的训练预算。研究者 2026-11-10 决定加预算：训练 16 小时、整体 20 小时，步数不变。计划哈希变为 `2f43a97185292644b2ab2f1c91a8a9eeb7dba4dbec274200758bac910d3aa71c`；冒烟不重跑（与通过冒烟的计划只差这两个预算值）。G-BASE 资源批准尚未签署，训练未开始。
- 统一模型的 G-BASE 预评估（2026-11-10，不占 GPU，服务器代码 `fd3bc53`）：两个成员的五项证据（g_data、supervision_policy、input_policy、frozen_dev_split、training_smoke）全部 PASS。三个关卡（`skm_joint_early` 的 G-BASE-A 与 G-BASE-U、`isles_u` 的 G-BASE-U）目前都是 BLOCKED，唯一的阻断项是 `APPROVAL_MISSING:resources`。
- 长期授权（2026-11-10）：研究者在会话中给出长期授权，本项目的批准文件由执行方以署名 "Congcong" 代签；授权原话没有写明范围，执行方按此前向研究者提出的有限范围执行（2 张 GPU 以内且不超过计划文件预算的资源批准、已批准数据范围内的数据使用批准、因已同意的改动导致计划哈希变化后的重签），范围以外仍逐项询问。每份代签文件内都注明这一点。
- G-BASE 资源批准已按长期授权写入（三条：`skm_joint_early` 的 G-BASE-A 与 G-BASE-U、`isles_u` 的 G-BASE-U，都写明计划哈希 `2f43a971…3aa71c`）。三个 G-BASE 关卡随后评估：engineering_status 全部 PASS，阻断项 0。
- 续训入口（2026-11-10，本地实现，合成数据验证）：`real_unified_v5 train --resume` 接着同一个已登记的运行继续。进程在训练中途被杀时，从最近一个检查点（每 2000 步一个，原子写入并带哈希）接着训练；在开发集评价阶段被杀时，不再多训练一步，评价在新的 `inference_r<n>` 目录里重新做，不覆盖也不复用被杀那次的输出。续训前核对当前输入登记出的运行与已登记的运行完全相同；已写出总结或已记录失败的运行不续训。
- 统一训练已启动（本机约 2026-11-10 17:56 PST 发出启动命令，研究者明确指示；1 张 GPU，运行号 `unified_train_v1`，服务器代码 `17b4656`，计划哈希 `2f43a971…3aa71c`）。启动前服务器上 CPU 全套测试 818 通过、2 跳过。运行与曝光已在读取数据前登记。尚无结果。
- 第一次启动随后由执行方停止，当时仍在加载训练数据，一步都没有训练。原因：服务器当时空闲内存很少（约 860 GB 被文件缓存占用），numpy 对大数组默认申请透明大页，内核为此反复做内存规整，加载进程约 86% 的时间耗在内核里。在服务器上实测，同样的大数组分配默认设置下约 11 秒，设 `NUMPY_MADVISE_HUGEPAGE=0` 后约 1.4 秒。按当时的速度，仅加载就要约 3 小时，整体预算会被突破。该运行（`unified_train_v1`）的登记与曝光记录保留，没有检查点，没有结果。
- 第二次启动（本机约 2026-11-10 18:23 PST 发出启动命令，运行号 `unified_train_v2`，新输出目录）：其余设置完全相同，只多设了环境变量 `NUMPY_MADVISE_HUGEPAGE=0`。这个变量只影响内存分页方式，不影响数值结果。数据加载与校验完成后开始迭代；前 140 步平均每步 1.07 秒，总损失由 5.47 降到 1.79（脑 1.60→0.49，膝 3.86→1.30），显存约 30 GB。按这个步速 30000 步约需 9 小时。这些只说明训练在正常进行，不是性能结果；开发集结果要等训练与评价结束。

## 统一训练结果（2026-11-11）

时间只用撰写本节的机器（Mac）的时钟与时区（PST）；不取、不记服务器端的时间。

**登记的是"运行完成，不是性能验证通过"。** 下面的数值是 development_val 上的描述，不计算区间，不形成阈值或临床判定；`scientific_conclusion` 仍为 NOT_EVALUATED，`core_target_validated` 仍为 `null`。

### 运行与哈希

| 项 | 取值 |
| --- | --- |
| 运行号 | `unified_train_v2`（run_kind `unified_baseline`，非 fixture） |
| 结束 | 退出码 0，状态 COMPLETED；本机于 2026-11-11（PST）核对到运行已结束 |
| 代码版本 | `17b4656736d9e0ad2ecf0022a6e7abaf0e2370e4`，工作区干净 |
| 计划 | `unified_knee_brain_v1`，sha256 `2f43a97185292644b2ab2f1c91a8a9eeb7dba4dbec274200758bac910d3aa71c` |
| run_sha256 | `9019fb4f9d2f1450e85d455acfd2d144f50a3924f723a623cc40cd5d47b3e2e9` |
| 最终检查点 sha256 | `5b1e8c6d14ca32f2a538bf43d04b61cdece62262fb2c34fadaa3b12466c72e35`（第 30000 步，选择规则 last） |
| 原始报告 | `unified_training_20261111.md`，sha256 `3a3d312ffbd98fc2992967ce7b79fa1489eeeeffbc5dc8d0e34ea3e1c3b536fe` |
| 设备与用时 | A800 80GB × 1；原始报告记录的用时 10.140 h（运行自身的计时，只用于预算核算；整体预算 20 h） |
| 环境 | Python 3.11.15，torch 2.5.1+cu121，numpy 2.4.4 |

- 原始报告是 amax 上驱动写出的脱敏报告，逐字节原样入库（上表的 sha256 就是服务器上那份文件的）。以后的更正和补充统计都另写文件，不改这份报告。
- 训练：随机初始化，每步两个协议各一个批次，30000 步跑满；train 样本脑 175、膝 86。日志里没有报错或警告。
- 读 train（`training` 曝光）与 development_val（`model_selection` 曝光）；`locked_test` 未读。无失败，无重试，计划未改。

### 与模块基线的对照（原始报告的数值，development_val，患者等权）

| 协议 | 指标 | 统一模型 | 基线 | 差值 |
| --- | --- | --- | --- | --- |
| 脑 | 梗死 Dice | 0.756 | 0.752 | +0.004 |
| 脑 | 梗死 HD95（mm） | 13.753 | 15.795 | -2.042 |
| 脑 | 梗死 NSD | 0.882 | 0.881 | +0.001 |
| 脑 | 病灶检出率 | 0.638 | 0.641 | -0.002 |
| 脑 | 每例误报数 | 2.632 | 2.342 | +0.289 |
| 膝 | 髌软骨 Dice | 0.874 | 0.887 | -0.012 |
| 膝 | 股骨软骨 Dice | 0.862 | 0.869 | -0.006 |
| 膝 | 胫骨软骨（内侧）Dice | 0.852 | 0.855 | -0.003 |
| 膝 | 胫骨软骨（外侧）Dice | 0.852 | 0.861 | -0.009 |
| 膝 | 半月板（内侧）Dice | 0.825 | 0.831 | -0.006 |
| 膝 | 半月板（外侧）Dice | 0.815 | 0.831 | -0.016 |

脑 38 名患者，膝 33 名患者。差值只作并列对照，不设通过界限；是否算"明显变差"由研究者判断。

### 膝关节病变所见（原始报告的数值；新能力，没有基线）

33 次扫描，23 名患者有主分析框，共 53 个框。分母固定为医生的全部主分析框，未命中的框计入分母。

| 范围 | 框数 | 命中的框 | 命中率（合并） | 命中且所在组织正确 | 归属正确率（合并） |
| --- | --- | --- | --- | --- | --- |
| 合计 | 53 | 11 | 0.208 | 9 | 0.170 |
| 软骨病变 | 30 | 4 | 0.133 | 2 | 0.067 |
| 半月板撕裂 | 23 | 7 | 0.304 | 7 | 0.304 |

- 患者等权：命中率 0.166，归属正确率 0.139。IoBB 达标的框：≥ 0.1 为 0.170，≥ 0.25 为 0.132，≥ 0.5 为 0.075。组织级阳性召回 0.881。
- 所见共 1148 条：原始报告分为"同类主分析框内 11、忽略区内 103、在所有框外 1034"。
- 句式：能说出所在结构的 296 条，"所在结构未能确定"的 852 条。脑部共 328 条"疑似缺血性梗死"。
- 这些数值说明膝关节病变的定位、分类和组织归属目前很弱，原因尚未查明；诊断另见后续报告。

### 对"在所有框外 1034"的更正

原始报告的这一行文字与代码的实际口径不一致，**不能读作** 1034 条所见在几何上都位于医生的所有框之外。

- 代码（`anatobind/v41/evaluation/findings_v5.py` 的 `score_findings_v5`）按定位点依次判断：
  1. 落在同类别的主分析框内，计入 `in_reference`；
  2. 否则，落在任何非主分析框（忽略区）内，计入 `in_ignored`；
  3. 其余全部计入 `outside`。
- 因此 `outside` 还包含定位点落在**异类主分析框**内、且不在忽略区内的所见。1034 是这个口径下的计数，数值本身保留不改。
- 拆分后的四类计数（同类主分析框内、异类主分析框内、忽略区内、几何上在所有参照框之外）由诊断评价给出，重叠区域的归类顺序在诊断报告里写明。未匹配的所见不称为误报：医生没有标注不等于正常。
- `context_summary_20261111.md` §4.2 沿用了原始报告的说法，已在该文件开头加更正说明。

## 统一模型诊断（2026-11-12）

时间只用撰写本节的机器（Mac）的时钟与时区（PST）；不取、不记服务器端的时间。

**登记的是对固定检查点的诊断，不是性能验证。** 检查点是 `unified_train_v2` 的最终检查点（sha256 `5b1e8c6d14ca32f2a538bf43d04b61cdece62262fb2c34fadaa3b12466c72e35`），全程没有训练。train 上的数值只用于诊断，不能代替泛化评价。`scientific_conclusion` 仍为 NOT_EVALUATED，`core_target_validated` 仍为 `null`。

### 运行与文件

| 项 | 取值 |
| --- | --- |
| 运行 | `real_unified_v5 evaluate`（train 与 development_val）与 `real_unified_v5 replay`，各一次；amax，A800 80GB × 1，两个进程共用一张卡 |
| 代码 | `cfd88c6b378693337592b2e9d9318418b04e11c6`，工作区干净；服务器上 CPU 全套测试 850 通过、2 跳过 |
| 本机计时 | 2026-11-12 02:01 PST 发出启动命令；04:29 看到回放结束，05:04 看到只评价结束；退出码都是 0。上限 4.0 h 与 4.5 h 都没有触发 |
| 权重 | 两次运行前后的权重哈希相同，权重未被修改 |
| 读取 | train 86 次扫描、development_val 33 次扫描；locked_test 未读 |
| 只评价报告 | `unified_evaluation_20261112.md`；服务器原文件 sha256 `a14d21f814b985aa2abca2b6a374a2afcf36ea26a1421260c3b74b6c9096c49d`，入库副本 `338045de5fcdc53355d0848c9485e3cce1f7882236c41489c3b577d56288c5ae` |
| 回放报告 | `unified_replay_20261112.md`；服务器原文件 sha256 `75cf09da0fbc4bd7ab17501d3f78a797746abafffc12b72c55a2c79a5298aa2d`，入库副本 `4a5ab680e0b9577131f54fc7de2e5dc2b09cf4b3e5d5046bf34c17d6cb4016ea` |
| 诊断报告 | `unified_diagnostics_20261112.md`；补充汇总与脚本在 `unified_diagnostics_20261112/` |

- 两份报告的入库副本与服务器原文件只差一处：服务器端程序计的"用时"数字在取回前已在服务器端替换。
- dev 的 33 次扫描重新推理后与原运行保存的输出逐数组相同；重算的所见评价、组织 Dice 与句式计数与原始总结完全一致。
- 回放重抽了 30000 步的批次，与训练日志比较 60000 项，不一致 0 项。
- 按本机计时，两个作业合计约 5.5 h（并行，占用同一张卡约 3.0 h）。两份报告记着计划整体预算在这次之前剩余 9.860 h；保守按相加计，还剩约 4.4 h。

### train / dev 对照与失败点（膝关节，诊断）

| 项 | train | development_val |
| --- | --- | --- |
| 主分析框 | 106 | 53 |
| 命中的框 | 24 | 11 |
| 框命中率（合并） | 0.226 | 0.208 |
| 命中且所在组织正确的框 | 14 | 9 |
| 框内没有达到阈值的响应 | 0 | 0 |
| 有响应，但连通块都小于体素数下限 | 0 | 0 |
| 有保留的连通块触及框，但定位点在框外 | 82 | 42 |
| 命中且所在组织正确（参照解剖，仅诊断） | 14 | 9 |

- 失败出现在定位点一步：触及框的连通块体素数中位数为 35774（train）与 31812（dev），落在框内的只占约 5%。
- 每一次扫描（train 86/86，dev 33/33）都有不少于 10000 体素的"软骨病变"所见和不少于 1000 体素的"半月板撕裂"所见。train 里 18 次没有任何框的扫描（训练时全部为负样本）同样如此。
- 训练中 106 个袋都出现过，每个 62–353 次。正项与负项的逐步历史缺失，只恢复了 15 个时刻。
- 按条数约 74% 的所见在预测解剖和参照解剖下都不能确定所在组织。

### 所见的位置（四类互斥）

按定位点归类，顺序固定：同类主分析框 → 忽略区 → 异类主分析框 → 所有参照框之外。

| 项 | train | development_val |
| --- | --- | --- |
| 定位点在同类主分析框内 | 33 | 11 |
| 定位点在忽略区内 | 227 | 103 |
| 定位点在异类主分析框内 | 36 | 13 |
| 定位点在所有参照框之外 | 2551 | 1021 |

原始报告的"其余 1034"（dev）= 异类主分析框内 13 + 所有参照框之外 1021。未匹配的所见不是误报：医生没有标注不等于正常。

### 结论的状态

- 已确定的事实、证据支持的解释、仍待检验的假设分列在诊断报告 §10。
- 诊断报告 §11 提出的最小改动（只改训练目标里的负项，先做短的对照试验）是提案，未执行，等研究者审查。
- 这一轮没有重训；计划取值没有改动；没有签署新的批准；没有推送，只有本地提交。
- 后续：研究者 2026-11-12 批准了其中的做法 B（方案 B），执行记录见下一节"负项短程试验（2026-11-12 至 11-13）"。

## 负项短程试验（2026-11-12 至 11-13）

时间只用撰写本节的机器（Mac）的时钟与时区（PST）；不取、不记服务器端的时间。完整记录见 `negtopk_pilot_20261112.md`。

**登记的是"短程试验已完成"，不是性能验证。** `scientific_conclusion` 仍为 NOT_EVALUATED，`core_target_validated` 仍为 `null`。train 上的数值只用于诊断；development_val 上的数值是描述。只读 train 与 development_val，locked_test 未读。

### 代码核对（不是实验结果）

- 本地提交 `ab2cb1a`（负项的可选比例、计划的停止步、每步记录损失各项、按步数与哈希选检查点的只评价）、`58a3c0e`（固定批次探针、停止运行的回放、两次运行的比较）、`048b3bb`（只评价可以指定实例掩膜的内存上限）。本地与 amax（CPU）全套测试 920 通过、2 跳过。
- 合成数据验证：负项只取整个批次里最高的 ceil(比例·N) 个可用负体素；比例为 1 时与原目标函数逐位相同；训练、回放与探针用同一个损失分解函数。
- 第一次对原运行第 6000 步的只评价因 `INSTANCE_LIMIT_EXCEEDED` 停止（一次扫描 668–681 条所见，超过默认内存上限能容纳的约 409 个实例）；修正后用显式的 256 GiB 上限重跑。这是实现上的内存保护，评价规则没有改。

### 实验完成情况

| 项 | 取值 |
| --- | --- |
| 计划 | `unified_knee_brain_negtopk_pilot_v1`，sha256 `b7e9524156d61e8df3ab58c0f4e91ed429cd181ca5d914c0eb1ad3a2cc105c69`；与原计划只差研究者批准的四项（plan_id、`shared.stop_at_step` 6000、`negative_topk_fraction` 0.01、整体预算 16 h） |
| 批准（执行方按长期授权代签） | 冒烟资源 `92ee8558a91f420067448af9fe7b97eb18419ce5ffda17e079215a326861735e`；G-BASE 资源 `7b676a8e590c5d038e67c7c8dc180c50def24412b15b25bb2895ea46fe3f7bab` |
| 冒烟与关卡 | 冒烟 PASS（续训逐位相同）；G-BASE 三个决定 PASS |
| 训练 | 退出码 0，COMPLETED，在第 6000 步受控停止；学习率仍按 30000 步的期限；最终检查点 `972cfcbde182bfdfb806f5b2dee403f0d7bbce6ffee5ede0480dc4d4a8e406a3`；本机计时 2026-11-12 21:45 至 11-13 00:38（PST） |
| 可比性 | 初始化相同；每步监督体素计数 18000 项、学习率 6000 步全部一致；全局随机数状态不同但训练没有用到 |
| 探针 | 原运行第 2000/4000/6000/30000 步、试验运行第 2000/4000/6000 步，权重都未被修改 |
| 第 6000 步只评价 | 原运行与试验运行各一次，退出码 0，重新推理；本机看到结束分别在 11-13 03:52 与 03:06（PST） |
| 回放 | 退出码 0：监督体素计数 12000 项、框目标各项的计数 36000 项与训练日志全部一致；日志记下的损失各项与重算的最大绝对差 0。第一次回放为保住只评价的时限被执行方停止，没有输出，时长计入预算 |
| 设备与预算 | 全部 GPU 作业在 amax 的同一张 A800 上；按本机计时相加合计 13.004 h（上限 16 h） |

### 性能结论

`scientific_conclusion` 仍为 NOT_EVALUATED。下面是描述，不是结论：

| 项（development_val） | 原运行第 6000 步 | 试验运行第 6000 步 |
| --- | --- | --- |
| 膝关节所见 | 20391 | 0 |
| 命中的框 / 主分析框 | 28 / 53 | 0 / 53 |
| 框内最大概率 ≥ 0.5 的框 | 53 | 49 |
| 脑梗死 Dice | 0.698 | 0.681 |
| 脑每例误报数 | 1.579 | 4.026 |

- 大片阳性区消失了；袋内响应减弱但没有消失；剩下的阳性都是小于 50 体素的零碎小团，所以没有任何所见。原运行第 6000 步每次扫描约 600 条所见，它的命中率不能读作定位能力。
- 按研究者给的读法，两条都不完全适用（报告 §9.4）。不说明病变不可学，也不排除负项稀释。
- 建议（未执行）：只把负项比例调大（例如 0.05）再做一次同样设计的短程试验；另两种选择见报告 §10。需要研究者决定与新的预算。
- 没有接着跑 30000 步；没有改评价规则；没有推送，只有本地提交。

## 第二次负项短程试验：5%（2026-11-13 至 11-14）

时间只用撰写本节的机器（Mac）的时钟与时区（PST）；不取、不记服务器端的时间。完整记录见 `negtopk05_pilot_20261113.md`；冻结的方案与判读规则见 `negtopk05_pilot_prereg_20261113.md`（在任何真实数据作业启动之前提交）。

**登记的是"第二次短程试验已完成"，不是性能验证。** `scientific_conclusion` 仍为 NOT_EVALUATED，`core_target_validated` 仍为 `null`。train 上的数值只用于诊断；development_val 上的数值是描述。只读 train 与 development_val，locked_test 未读。

### 实验完成情况

| 项 | 取值 |
| --- | --- |
| 研究者的批准（2026-11-13） | 只改 `negative_topk_fraction` 0.01 → 0.05；6000 步；从同一个初始化重新训练；总预算 16 h（并行作业相加）；不自动接着跑 30000 步；允许本地提交，不推送、不合并 PR |
| 计划 | `unified_knee_brain_negtopk05_pilot_v1`，sha256 `b4c3813a56bedd1548c0d4c8dd839cabf38cca30e694f195e0bcd2e86c6f627e`；与第一次试验的计划只差 `plan_id` 与这一个比例 |
| 批准（执行方按长期授权代签，文件内注明） | 冒烟资源 `3ee65a9b16905b729a22ff2edfd761f2e5a7cea066a64cffa2ba648204563bcf`；G-BASE 资源 `0b91e09be38879c8afea14048cef68dcf0f51af10460be667d1048e1f594bc37` |
| 冒烟与关卡 | 冒烟 PASS（续训逐位相同）；G-BASE 三个决定 PASS |
| 训练 | 退出码 0，COMPLETED，在第 6000 步受控停止；最终检查点 `d0ea7813227d300f9b038e281a26c84dada72811beb39fa323f9b629a8d2b0b3`；本机计时 2026-11-13 19:58 至 23:05（PST） |
| 只评价（都重新推理，规则不变） | 5% 运行第 6000 步；原运行第 6000 步；原运行第 30000 步。退出码都是 0 |
| 回放 | 退出码 0：监督体素计数 12000 项、框目标各项的计数 36000 项与训练日志全部一致 |
| 设备与预算 | amax 的 A800；按本机计时相加合计 13.750 h（上限 16 h），没有追加 |

### 工程核对（不是实验结果）

- 本地提交 `1853a1b`（两种偶然水平对照、5% 计划、冻结的方案）与 `010b681`（训练驱动自己的开发集描述在实例掩膜内存上限处停止时记为 `INSTANCE_LIMIT_EXCEEDED`、训练仍算完成；本次没有触发）。
- 三次运行可比：初始化权重哈希相同；每步监督体素计数 18000 项、学习率 6000 步全部一致。
- 原运行第 6000 步与第 30000 步重新推理，框级结果与按框分组的汇总都与已入库的那一次完全相同。
- 偶然水平对照：研究者要求先评估跨患者置换是否是有效的零假设。评估为不成立（没有配准，没有左右膝统一，偶然水平偏低），只作探索性。改用同一次扫描内沿宿主组织换位的对照；真实数据上 159 个主分析框全部计入，每个框至少有 1012 个可比位置。

### 性能结论

`scientific_conclusion` 仍为 NOT_EVALUATED。下面是描述，不是结论：

| 项（development_val，第 6000 步） | 原运行 | 1% | 5% |
| --- | --- | --- | --- |
| 命中的框 / 主分析框 | 28 / 53 | 0 / 53 | 14 / 53 |
| 换位对照：期望的命中率（p） | 0.554（0.784） | 无所见 | 0.316（0.910） |
| 膝关节所见 | 20391 | 0 | 2427 |
| 有不少于 1 万体素的软骨病变所见的扫描 | 32 / 33 | 0 / 33 | 33 / 33 |
| 脑梗死 Dice | 0.698 | 0.681 | 0.700 |
| 脑每例误报数 | 1.579 | 4.026 | 1.474 |

- 5% 下框内响应恢复成了所见，达到阈值的体素是原运行同一步的约 14%；但大片阳性区重新出现，包括全部没有任何框的扫描。
- 5% 运行、原运行第 6000 步、原运行第 30000 步（dev 11/53，期望 0.206，p = 0.558）的框命中都不高于组织内换位对照。所以到目前为止，没有一个检查点的框命中率可以读作病变定位能力。
- 跨患者配对在同一批数据上给出 p ≈ 0.001–0.013；它不是有效的零假设，这些数值不用来主张定位。
- 膝组织 dev Dice 六类都低于原运行同一步（0.007–0.087）；脑与原运行同一步持平。各只有一次运行，分不清是改动还是波动。
- 按冻结的读法，执行方读作阴性（大片阳性区重新出现；命中不高于对照）；最终归类由研究者判断。
- 下一步停在研究规划（报告 §10）：不加步数，不再搜索负项比例；先在已有检查点上测框内对框外体素的概率排序，再决定监督目标的方向。都未执行，需要研究者的决定与预算。
- 没有接着跑 30000 步；没有改监督目标与评价规则；没有推送，只有本地提交。

## 5% 试验的归类与排序审计的准备（2026-11-14）

时间只用撰写本节的机器（Mac）的时钟与时区（PST）；不取、不记服务器端的时间。

**登记的是"一次试验的归类"与"下一步诊断的准备"，不是性能验证。** `scientific_conclusion` 仍为 NOT_EVALUATED，`core_target_validated` 仍为 `null`；这两个字段没有改动。上面各节已入库的结果、数值与读法都没有改动。

### 研究者的决定（2026-11-14）

| 项 | 内容 |
| --- | --- |
| 5% 试验的归类 | **阴性**，按它预注册的读法（`negtopk05_pilot_prereg_20261113.md` §5）。只针对这一次试验；不是对框级 MIL 或项目目标的结论，也不写进 `scientific_conclusion` |
| 不做的 | 不把训练延长到 12000 或 30000 步；不再搜索负项比例；暂不实现新的训练策略 |
| 下一步 | 在已有的四个检查点上做不用阈值的病变区分审计；审计监督资格与 MIL 目标；之后比较三个候选方向 |
| 本阶段的授权范围 | 代码审阅、诊断实现、文档、CPU 与合成数据测试。新的 GPU 推理要先给出执行计划与资源估计，批准后再启动 |
| 保持不动的 | 不训练；不改历史结果；不改现有评价阈值；不读 locked_test；不合并 PR #2 |

### 这一轮做了什么

| 项 | 取值 |
| --- | --- |
| 历史核对 | 动手之前核对：本地分支与远端分支在同一个提交 `3f02e2b`，没有领先或落后；PR #2 未合并 |
| 冻结的方案、判读规则与执行计划 | `ranking_audit_prereg_20261114.md` |
| 监督资格与 MIL 目标的审计 | `supervision_audit_20261114.md` |
| 三个候选方向的比较 | `modeling_options_20261114.md` |
| 诊断的实现 | `findings_ranking_v5`（逐框的可比摆放百分位、按监督分区的直方图、扫描一级的统计）；入口 `rank`（只推理，不用阈值）与 `census`（不建模型，统计训练批次里负监督的构成） |
| 合成数据上的验证 | 新增 24 个测试；全套 978 passed、2 skipped（本机，CPU） |
| 真实数据 | **没有运行。** 没有启动任何 GPU 或真实数据作业 |

### 排序审计的状态

- 四个检查点：原运行第 6000 步与第 30000 步、1% 试验第 6000 步、5% 试验第 6000 步。
- 没有现成的概率图可以复用（推理代码不保存概率；在 amax 上按文件名核对过）。所以需要重新推理。
- 执行计划（预注册 §8）：四个 `rank` 作业各占一张空闲的 A800、上限各 3.0 h，一个 `census` 作业只用 CPU、上限 1.5 h；申请单独的预算，总上限 14 h（并行相加），预计实际 7–11 h。不从三份计划各自的预算里出，不产生新的计划哈希。
- **等研究者批准。** 批准之前不启动。

### 监督审计的结论（代码审阅，没有新的数值）

- 实现缺陷：没有发现。`box_mil_terms_v5` 与 `box_bags_v5` 同它们的书面规定一致；回放与训练日志逐步一致。
- 监督假设（规定里含有的）：正项只要求袋内最高 10% 的体素有响应，不约束空间形态；框外一律为负，没有框的扫描整个为负（2026-11-10 有记录的设计决定，偏离 Proposal 的写法）；负体素不分组织；逐体素的目标与框级输出之间没有任何一项相连。
- 证据支持的解释：负项的取法决定输出的形态；原运行与 5% 的大片响应跟着解剖走。
- 待检验的假设：概率里有没有与框相关的排序（排序审计）；负项是否被非宿主体素摊薄（`census` 给出构成）；框外有没有未标注的病变（现有数据答不了）。

### 候选方向（研究规划，未实现）

- 按现有证据的暂定排序：按解剖分区的负样本 → 空间约束的 MIL → 框级定位头。最终推荐取决于排序审计的结果，对应关系见 `modeling_options_20261114.md` §4.3。
- 现在最小的下一步是排序审计本身：不训练。

### 没有做的事

没有训练；没有启动 GPU 推理；没有在真实数据上运行新的诊断；没有改阈值、体素数下限、定位点与匹配规则；没有改任何已入库的结果；locked_test 未读；没有推送，没有合并 PR，只有本地提交。

## 排序审计：批准、方案修订与执行（2026-11-15）

时间只用撰写本节的机器（Mac）的时钟与时区（PST）；不取、不记服务器端的时间。

**登记的是一次探索性诊断的批准、方案修订与执行情况，不是性能验证。** `scientific_conclusion` 仍为 NOT_EVALUATED，`core_target_validated` 仍为 `null`；这两个字段没有改动。上面各节已入库的结果、数值与读法都没有改动；原方案 `ranking_audit_prereg_20261114.md` 的文件没有改动。

### 研究者的决定（2026-11-15）

| 项 | 内容 |
| --- | --- |
| 这一阶段回答的问题 | 现有的膝关节病变概率图里有没有与标注的病变位置相关的有用信息；要把它变成更好的定位，最小的、有依据的改动是什么 |
| GPU 推理 | 批准：四个 `rank` 作业与一个 `census` 作业。单独的预算，累计 14 个作业小时（本机墙钟，同时运行的相加，失败的尝试计入）；一次只用一张空闲的 A800 |
| 判读规则 | 执行之前修订并冻结一次：development_val 上 8 个比较（四个检查点 × 两个病变类别），患者等权，效应量，逐个比较的患者区间，原始 p 与 Holm p；读作"检出排序证据 / 未检出排序证据 / 不可判读" |
| 推送 | 批准推送 `d201655`、`f575d11` 与含修订的提交；不强推；**不合并 PR #2** |
| 不做的 | 不训练；不延长 1% 或 5% 的运行；不再搜索负项比例；这一阶段不实现新的训练目标；B → A → C 不作为既定的建模顺序 |
| 收尾 | 结果报告给出唯一一个最小的下一步实验（假设、唯一的改动、对照、资源、端到端指标）；不自动启动 |

### 方案修订（真实数据作业启动之前）

| 项 | 取值 |
| --- | --- |
| 修订文件 | `ranking_audit_prereg_amendment_20261115.md`（写明替换原方案的哪些部分；其余不变） |
| 比较族 | 原方案的 16 组（含 train，Bonferroni 界 0.003）改为 development_val 的 8 个比较，Holm 校正，族错误率 0.05；train 只作诊断，两类合计只作描述 |
| 检验的统计量 | 患者等权的平均百分位（先在患者内对框取平均）；效应量 = 它 − 0.5。0.5 是排序百分位在零假设下的期望，不是病变概率的阈值 |
| "不可判读"的条件 | 可用患者少于 10；没有袋的框超过 20%；摆放池小于 20 的框超过一半；作业或预检未通过；各检查点读到的框不一致。看到数据之前定下 |
| 预检 | 每个检查点一次：train 里有主分析框的扫描按样本标识排序后的前 2 个；查检查点身份、输入归一化、网格恢复、概率取值、解剖与框的对位、资源；不报告任何排序结果 |
| `census` | 增加策略核对（忽略区与本类主分析框内的可用负体素应为 0）；被选中的难负样本的构成与梯度的贡献记为"未测量" |
| 留存 | 私有目录保留逐框的统计量与可比摆放池的取值、种子键、网格、检查点哈希；不保存完整的概率图；患者级的记录不进 Git |
| 实现 | `findings_ranking_v5`（患者等权的 p、Holm、比较族）、`ranking_family_v5`（合并入口）、`rank --preflight`、`negative_policy_check_v5` |
| 合成数据上的验证 | 新增 16 个测试（含 3 个文档测试）；全套 994 passed、2 skipped（本机，CPU） |

### 执行情况

- 修订写定并提交时：**真实数据作业尚未启动**，没有读到过任何真实的排序结果。
- 执行的次序、上限与记账见修订文件 §6。结果出来后在本节之后另记，不改写本节。

### 没有做的事

没有训练；没有改阈值、体素数下限、定位点与匹配规则；没有改任何已入库的结果；locked_test 未读；没有合并 PR。

## 排序审计的结果（2026-11-15 执行，2026-11-20 记录）

时间只用撰写本节的机器（Mac）的时钟与时区（PST）；不取、不记服务器端的时间。完整记录见 `ranking_audit_20261115.md`；归档的报告副本与并列表在 `ranking_audit_20261115/`。

**登记的是"一次探索性诊断已完成"，不是性能验证。** `scientific_conclusion` 仍为 NOT_EVALUATED，`core_target_validated` 仍为 `null`；这两个字段没有改动。上面各节已入库的结果、数值与读法都没有改动；两份方案文件没有改动。train 上的数值只用于诊断；development_val 上的数值是描述。locked_test 未读。

### 执行完成情况

| 项 | 取值 |
| --- | --- |
| 作业 | `census`（CPU）、四次预检、四个 `rank` 作业（原运行第 6000 步与第 30000 步、1% 试验第 6000 步、5% 试验第 6000 步，依次在一张空闲的 A800 上）、一次合并。退出码都是 0 |
| 代码 | 提交 `f1120e2`，服务器上单独的干净工作树；训练用的检出没有动 |
| 支持 | 159 个主分析框全部计入（train 106，development_val 53）；四个检查点读到的框与可比摆放池一致；"不可判读"的条件一条也没有成立 |
| 预算 | 按本机计时相加合计 9.530 h（上限 14 h），没有追加；四个 `rank` 作业各 2.150 – 2.224 h（上限各 3.0 h） |
| 记录 | 四个 `rank` 作业在 2026-11-15 14:45 PST 全部结束，合并在 21:33 PST 运行；结果报告在 2026-11-20 写成，重新取回的十份报告与 11-15 取回的逐字节相同 |

### 结果（按冻结的规则）

| 检查点 | 软骨病变：效应量（95% 患者区间），Holm p | 半月板撕裂：效应量（95% 患者区间），Holm p | 判读 |
| --- | --- | --- | --- |
| 原运行第 6000 步 | −0.101（0.320 – 0.475），1 | −0.034（0.355 – 0.580），1 | 两类都未检出排序证据 |
| 原运行第 30000 步 | +0.087（0.500 – 0.680），0.415 | +0.139（0.520 – 0.749），0.100 | 两类都未检出排序证据 |
| 1% 试验第 6000 步 | +0.046（0.446 – 0.645），1 | +0.155（0.554 – 0.752），0.058 | 两类都未检出排序证据 |
| 5% 试验第 6000 步 | +0.019（0.415 – 0.624），1 | +0.023（0.413 – 0.633），1 | 两类都未检出排序证据 |

- **development_val 上的 8 个比较都读作"未检出排序证据"。这不等于证明了概率图里没有病变信息。** 这块开发集（17 与 18 名有该类框的患者）能检出的效应量约在 +0.15 以上。
- train（诊断，不校正、不判读）：四个检查点、两类的效应量都是正的（+0.070 到 +0.226）；development_val 的点估计在全部 8 组里都小于 train 的。这个差别没有检验。
- 响应跟着解剖走：宿主组织对非宿主体素的排序 0.79 – 0.93；同一块组织上袋对框外体素的排序在 development_val 上只有 0.515 – 0.586。原运行的两个检查点在每次扫描的宿主组织上都有接近 1 的响应，包括没有任何框的扫描。
- `census`：可用负体素的 97% 以上不在任何已分割的组织上；该类别宿主组织上的占 2.19%（软骨病变）与 0.51%（半月板撕裂）。被选中的难负样本的构成与梯度的贡献：未测量。
- 执行方的读法只针对这一次审计；最终怎样归类由研究者判断。

### 建议的下一步（未执行）

- 唯一的一个：只把负项按"该类别的宿主组织 / 其余"两个分区各占一半地平均，其余全部不变，6000 步，与原运行第 6000 步并列；端到端的评价规则不改，并列给出同一套不用阈值的排序。详见报告 §9。
- 它检验的是一个假设（宿主组织上的负体素在负项里的份额太小），不是既定的解释；不是采用"B → A → C"的既定顺序。
- **等研究者决定**：是否做；"各占一半"这个计划取值；预算（建议单独的上限 14 h，预计 9 – 11 h）。决定之前不实现、不启动。

### 没有做的事

没有训练；没有在冻结的方案之外增加检验；没有保存完整的概率图；没有改阈值、体素数下限、定位点与匹配规则；没有改任何已入库的结果；locked_test 未读；没有推送，没有合并 PR，只有本地提交。

## 按解剖分区平衡负项的对照实验：批准与冻结的方案（2026-11-20）

时间只用撰写本节的机器（Mac）的时钟与时区（PST）；不取、不记服务器端的时间。冻结的方案与判读规则见 `negzone_pilot_prereg_20261120.md`。上一节没有改写：它记的是决定之前的状态。

**登记的是"一个对照实验得到批准、方案已冻结"，不是结果。** 撰写本节时，新的负项只在合成数据上运行过，没有在真实数据上运行过。`scientific_conclusion` 仍为 NOT_EVALUATED，`core_target_validated` 仍为 `null`；这两个字段没有改动。已入库的结果、数值与读法都没有改动。

### 研究者的决定

- 执行方 2026-11-20 提出三件事：是否做上一节建议的实验与"两个区各占一半"这个取值；单独的预算，上限 14 h；是否推送 `cb9b23d` 与 `ad13e36`。
- 研究者 2026-11-20 的答复（原文）："As long as it doesn't deviate from the overall goal, it's fine."
- 执行方的读法：三件事都同意，条件是不偏离 2026-11-10 修订的总目标。这个实验只改膝关节框监督的负项，评价规则与数据不变，在总目标之内。读法有出入时由研究者更正。
- 已做的：`cb9b23d` 与 `ad13e36` 在 2026-11-20 21:22 PST 推送到分支 `docs/v51-stage-b1-report-20261107`。**没有合并 PR #2**，没有强制推送。本节对应的提交在本地，推送另行请示。

### 冻结的内容

| 项 | 取值 |
| --- | --- |
| 假设 | 大片的宿主组织响应之所以保持，是因为同一块宿主组织上框外的体素在负项里的份额太小。待检验，不是既定的解释 |
| 唯一的改动 | 膝关节框目标的负项：每个类别的可用负体素分成"该类别宿主组织上的 / 其余的"两个区，各自平均，各占一半（`negative_zones: host_and_rest`）。负资格、正项、两个权重、数据、划分、采样、种子、初始化、学习率都不变 |
| 计划 | `configs/v5/proposals/unified_knee_brain_negzone_pilot.yaml`，sha256 `c5a0ba7dcbc58cef4a3abd166be9511523728784b1ee9fd59f41e95ed7e81efb` |
| 训练长度 | 6000 步受控停止，学习率按 30000 步的期限 |
| 主要对照 | 原运行第 6000 步；1% 与 5% 试验的第 6000 步并列参考 |
| 评价 | 端到端规则不变（阈值 0.5、`min_voxels` 50、定位点、匹配规则、分母），含同一次扫描内的换位对照；并列给出同一套不用阈值的排序（development_val 上 2 个比较，Holm） |
| 读法 | 阳性 / 阴性 / 不确定三种，条件与各自的含义在方案 §5 事先写明；最终归类由研究者判断 |
| 预算 | 各作业的本机墙钟时长相加，上限 14 h（各作业的上限合计 13.6 h）；失败的尝试计入；一次只用一张空闲的 A800；不追加 |
| 批准文件 | 冒烟与 G-BASE 的资源批准由执行方按 2026-11-10 的长期授权代签，范围限于这个计划哈希与 14 h；签出后逐个登记 |

### 实现

`negative_zones` 在目标函数、计划校验、训练步、驱动与回放里实现；新增 23 个代码测试，另有 3 个文档测试，全套 1026 passed、2 skipped（本机，CPU）。没有这个键的计划，目标函数与日志同以前逐项相同；原运行与两次试验的计划哈希不变。

### 保持不变的

不延长 1% 或 5% 的运行，不搜索负项比例或分区权重；不改阈值、体素数下限、定位点、匹配规则与历史结果；locked_test 未读；不加数据集；实验结束后不自动启动下一次训练。结果出来后在本节之后另记，不改写本节。

## 分区负项实验：冒烟未通过与一处工程改动（2026-11-21）

时间只用撰写本节的机器（Mac）的时钟与时区（PST）；不取、不记服务器端的时间。上一节与冻结的方案 `negzone_pilot_prereg_20261120.md` 都没有改写。`scientific_conclusion` 仍为 NOT_EVALUATED，`core_target_validated` 仍为 `null`；这两个字段没有改动。

### 事实

| 项 | 本机计时 | 结果 |
| --- | --- | --- |
| 服务器端测试（CPU，提交 `3f89357`，单独的干净工作树） | 134 s | 1026 passed、2 skipped |
| 冒烟第 1 次 | 95 s | 启动脚本没有先建输出目录的上一级，读数据之前退出 |
| 冒烟第 2 次（一张空闲的 A800） | 303 s | 连续与续训两个 40 步执行都完成并写出检查点；脑的整卷推理写出；膝的整卷推理报 `INSTANCE_LIMIT_EXCEEDED`，没有写出冒烟汇总与冒烟证据 |

- 冒烟的资源批准由执行方按 2026-11-10 的长期授权代签（署名 "Congcong"，文件内注明），范围是计划 sha256 `c5a0ba7d…1efb` 与 14 h 的预算。G-BASE 的批准没有签。
- `INSTANCE_LIMIT_EXCEEDED`：一次膝扫描上不少于 50 体素的连通块数乘以体积超过了感知模块 16 GiB 的掩膜内存保护（约 409 块）。
- 冒烟训练日志（合计值）：第 1 步的各项与 5% 试验的冒烟逐项相同；第 40 步全部可用负体素的平均 softplus 是 0.508，5% 试验的冒烟同一步是 0.460。
- 没有测量：实际的连通块数；续训比较的结果（程序在写出之前退出）。
- 仍是假设：背景上的负体素在新的负项里只占一半，40 步时被压得更慢。这是 2 个样本上 40 步的模型，不是这次实验的结果。
- 到此已用 532 s（0.148 h，上限 14 h）。按方案 §6.1 停下来报告。

### 研究者的决定与改动

- 执行方提出两个做法：A，只做工程改动后重跑冒烟；B，保持停止。研究者 2026-11-21 选 A。
- 改动：冒烟入口可以显式给出实例掩膜的内存上限（`--instance-mask-limit-gib`），与只评价入口已有的选项相同；冒烟报告写明用的上限。计划文件与计划哈希、阈值、体素数下限、负项、冒烟的通过条件都没有动；内存保护的默认值没有动。新增 2 个代码测试与 1 个文档测试，全套 1029 passed、2 skipped（本机，CPU）。
- 失败的冒烟目录原样保留；重跑写到新的目录，用时照常计入 14 h。
- 这是冒烟失败之后对冒烟工具的改动，所以单独登记在这里。

## 分区负项实验：训练完成，评价在时限处停止，按预算规则停下（2026-11-21）

时间只用撰写本节的机器（Mac）的时钟与时区（PST）；不取、不记服务器端的时间。前两节与冻结的方案都没有改写。`scientific_conclusion` 仍为 NOT_EVALUATED，`core_target_validated` 仍为 `null`；这两个字段没有改动。读 train 与 development_val；locked_test 未读。

### 做了什么（事实）

| 次序 | 作业 | 本机计时 | 结果 |
| --- | --- | --- | --- |
| 1 | 服务器端测试（提交 `e7f02b8`，新的干净工作树） | 143 s | 1029 passed、2 skipped |
| 1 | 冒烟第 3 次（实例掩膜上限显式 256 GiB，新目录） | 18789 s | PASS：续训逐位相同；40 步模型的膝整卷推理 3316 个所见，脑 3 个 |
| 2 | G-BASE 关卡 | 8 s | 批准在冒烟通过后按长期授权代签（署名 "Congcong"，文件内注明）；三个决定都是 PASS |
| 3 | 训练 6000 步 | 8299 s | 训练 COMPLETED，第 6000 步受控停止，检查点 sha256 `6517022b…7e00`；训练驱动自己的开发集描述在 16 GiB 的掩膜内存保护处停止（`INSTANCE_LIMIT_EXCEEDED`），没有写出，作业退出码 1 |
| 4 | 与原运行前 6000 步的可比性核对 | 25 s | 一致：初始化权重哈希相同；监督体素计数 18000 项、学习率 6000 步没有不一致；三个检查点的采样器、调度器、训练数据摘要相同；全局随机数状态不同（与前两次试验相同，原因见 `negtopk_pilot_20261112.md` §5.2） |
| 5 | 第 6000 步的只评价（256 GiB 上限，程序自身时限 4.9 h） | 17891 s | `EVAL_BUDGET_EXCEEDED`，停在 train 阶段：膝 train 写出 77 / 86 次扫描的行，脑 development_val 写出 38 行；膝 development_val 没有开始；没有写出汇总指标，评价前后的权重哈希没有完成核对 |
| 6、7 | `rank`、回放 | — | 没有启动 |

- 第 3 项按提交 `010b681` 登记的规则处理：训练本身完成，只评价直接读检查点，不复用训练作业保存的输出。执行方据此继续；这一处理是否等同于方案 §6.1 的"训练以失败结束"，留给研究者确认。
- 冒烟第 3 次的 18789 s 是按规则记的（本机轮询看到结束的时刻减去发出启动命令的时刻）。这段时间里本机的轮询没有按 45 s 的间隔运行，原因没有查明；实际用时未知，没有取服务器端的时间。执行方已请研究者裁定这一项怎么记，尚无答复，这里没有打折。
- 已用：532 + 143 + 18789 + 8 + 8299 + 25 + 17891 = 45687 s = 12.691 h（上限 14 h）。`rank` 的上限是 3.0 h，加上去超过 14 h，按方案 §6.1 不启动并停下来报告；排序与回放没有启动。

### 训练日志（合计值，200 步窗口的平均）

| 步 | 膝 A | 脑 U | 膝 U（本次的框目标） | 软骨：宿主区 / 其余区的负项平均 | 半月板：宿主区 / 其余区的负项平均 |
| --- | --- | --- | --- | --- | --- |
| 1–200 | 1.160（原运行 1.162） | 0.813（0.752） | 0.429 | 0.329 / 0.217 | 0.233 / 0.138 |
| 1801–2000 | 0.737（0.740） | 0.349（0.352） | 0.201 | 0.259 / 0.033 | 0.187 / 0.036 |
| 3801–4000 | 0.659（0.653） | 0.286（0.291） | 0.209 | 0.252 / 0.031 | 0.219 / 0.059 |
| 5801–6000 | 0.611（0.601） | 0.273（0.262） | 0.153 | 0.199 / 0.020 | 0.144 / 0.023 |

- 括号里是原运行同一窗口的值。膝 U 的目标函数不同，两次运行的数值不能直接比；原运行的日志没有分项。
- 最后一个窗口的 200 步里，宿主区没有可用负体素的步数：软骨 12，半月板 33（这时负项全部由其余区给出）。

### 评价已写出的部分（膝 train 的 77 次扫描；不是方案里的读出）

方案 §5 的读出需要 train 与 development_val 的完整评价和 `rank`，这些没有完成。下面只是已写出的行的合计，train 上的数值只用于诊断：

- 每次扫描的所见数：最少 1243，中位 1514，最多 1965；没有一次扫描为 0。
- 主框命中与扫描内换位对照的期望命中数：软骨 53 / 61（期望 52.78），半月板 10 / 28（期望 8.90）。
- 主框与忽略区之外，宿主组织上判为阳性的体素比例：软骨 0.116，半月板 0.074；宿主组织之外：软骨 0.0102，半月板 0.0072。

### 证据与假设

- 有证据支持：训练与原运行在初始化、采样、学习率上可比；这 77 次 train 扫描上框命中数与换位对照的期望没有可见的差别。
- 没有测量：development_val 上膝的任何指标；脑与膝组织的汇总指标；带大片所见的扫描数（方案第 2 组）；`rank` 的排序证据（第 4 组）；回放的逐步核对；原运行第 6000 步在同样 77 次扫描上的并列数值。
- 仍是假设：评价变慢是因为每次扫描的所见数多（每个所见写一个整卷掩膜）；没有分项计时，不能确认。
- 按方案 §5，现有的部分不足以归为阳性、阴性或不确定。最终归类由研究者判断。不自动启动下一次训练，不自行追加预算。

## 分区负项实验：同一批 77 次 train 扫描上与原运行并列（2026-11-22）

时间只用撰写本节的机器（Mac）的时钟与时区（PST）；不取、不记服务器端的时间。上一节没有改写。`scientific_conclusion` 仍为 NOT_EVALUATED，`core_target_validated` 仍为 `null`；这两个字段没有改动。locked_test 未读。

研究者 2026-11-22 回复"continue"。执行方据此只做冻结规则之内、不需要新决定的部分：回放（上限 1.2 h，12.691 + 1.2 ≤ 14 h），以及在服务器 CPU 上读已有的评价行做并列。`rank` 与重做评价仍需要追加预算，没有启动。

### 并列（事实，train 上只用于诊断）

把本次评价已写出的 77 次膝 train 扫描，与已入库的原运行第 6000 步评价（检查点 `f992c12d…649f`，同样的 256 GiB 掩膜上限）、5% 试验第 6000 步评价中的同一批扫描逐次配对。三者用同一套评价规则（阈值 0.5、`min_voxels` 50、定位点、所在组织与匹配规则）。只给合计。

| 组 | 项 | 本次（分区） | 原运行第 6000 步 | 5% 试验第 6000 步 |
| --- | --- | --- | --- | --- |
| 2 | 每次扫描的所见数，中位（范围） | 1514（1243–1965） | 624（439–1237） | 66（35–176） |
| 2 | 有不少于 1 万体素软骨病变所见的扫描：有框 / 无框 | 0 / 40、0 / 37 | 37 / 40、34 / 37 | 40 / 40、36 / 37 |
| 2 | 有不少于 1000 体素半月板撕裂所见的扫描：有框 / 无框 | 40 / 40、37 / 37 | 40 / 40、37 / 37 | 40 / 40、36 / 37 |
| 2 | 每次扫描最大的软骨病变所见，中位体素数 | 812 | 24075 | — |
| 2 | 每次扫描最大的半月板撕裂所见，中位体素数 | 43401 | 21912 | — |
| 1 | 软骨主框命中（所在组织正确）/ 换位对照的期望 | 53 / 61（44）/ 52.78 | 41 / 61（32）/ 43.59 | 19 / 61（13）/ 17.14 |
| 1 | 半月板主框命中（所在组织正确）/ 换位对照的期望 | 10 / 28（8）/ 8.90 | 11 / 28（5）/ 9.52 | 9 / 28（8）/ 8.45 |
| 3 | 软骨宿主组织上达到阈值的比例：同类主框内 / 忽略区内 / 框外 | 0.131 / 0.131 / 0.116 | 0.260 / 0.258 / 0.234 | 0.144 / 0.142 / 0.113 |
| 3 | 半月板宿主组织上达到阈值的比例：同类主框内 / 忽略区内 / 框外 | 0.131 / 0.085 / 0.074 | 0.251 / 0.241 / 0.221 | 0.130 / 0.098 / 0.098 |

训练日志（第 6 组，按 500 步一段的平均）：软骨的宿主区负项从 0.295（1–500 步）到 0.220（5501–6000 步），其余区从 0.127 到 0.023；半月板宿主区从 0.203 到 0.148，其余区从 0.092 到 0.024。每段每步宿主区的可用负体素平均：软骨约 6.1 万–6.9 万，半月板约 1.4 万–1.7 万；其余区约 290 万。

### 证据与假设

- 有证据支持（这 77 次 train 扫描）：分区的负项下，软骨病变上不少于 1 万体素的大片所见消失（0 / 77，原运行 71 / 77），宿主组织上达到阈值的比例约减半；所见变成很多小块（每次扫描约 1500 个，原运行约 600 个）。半月板撕裂的大片所见仍在每一次扫描上，而且更大。
- 有证据支持：三个检查点的框命中数都与换位对照的期望接近；主框内与框外的宿主组织阳性比例相近（本次软骨 0.131 对 0.116）。也就是说，这里看不到响应集中到框内。
- 没有测量：development_val 上膝的任何指标（方案的主要读出）；`rank` 的排序证据（第 4 组）；脑与膝组织的汇总指标（第 5 组）；最后 9 次 train 扫描。
- 仍是假设：软骨上的大片所见被拆成小块，而不是被压住；半月板上没有压住，可能与宿主区可用负体素少（每步约 1.5 万，且约六分之一的步没有）有关。都没有检验。
- 这不是方案里的读出：方案 §5 以 development_val 与第 4 组为准，二者都没有完成。若只看 train 的这一部分，最接近"不确定"一栏的"有一部分改善……但框命中不高于换位对照"，但这只是执行方的描述。最终归类由研究者判断。

### 回放

- 回放（一张空闲的 A800，程序自身时限 1.1 h）本机计时 3082 s，COMPLETED。
- 逐步核对：监督体素计数 12000 项，不一致 0 项；框目标各项的计数（含两个分区的可用负体素数）60000 项，不一致 0 项；采样器状态相同；回放前后的检查点权重不变。在随机初始化与第 2000、4000 步的权重上重算的框目标与日志的绝对差都是 0。
- 固定批次上最终权重的框目标两项（新算的诊断值）：正项平均 train 0.108、development_val 0.245（中位数 0.082 与 0.131）；负项平均 train 0.107、development_val 0.110。正项越小表示袋内的响应越高；train 与 development_val 的正项差距只说明这个检查点在两组批次上的值，不是泛化评价。
- 已用：45687 + 3082 = 48769 s = 13.547 h（上限 14 h）。剩下的 0.453 h 不够任何一个未完成的作业（重做评价上限 5.0 h，`rank` 上限 3.0 h）；按方案 §6.1 停止。

## 分区负项实验：追加预算后完成的读出（2026-11-23）

时间只用撰写本节的机器（Mac）的时钟与时区（PST）；不取、不记服务器端的时间。前几节与冻结的方案都没有改写。`scientific_conclusion` 仍为 NOT_EVALUATED，`core_target_validated` 仍为 `null`；这两个字段没有改动。locked_test 未读。完整的结果与出处在 `reports/v5/negzone_pilot_20261123.md`。

### 研究者的决定与执行

- 研究者 2026-11-23 答复"Addition. push"。执行方推送了到 `519d979` 的提交（PR #2 没有合并），并按自己提出的数追加 8.0 h：整个实验的上限 22 h。冒烟那一项照规则记账，没有打折。
- 重做的评价只读 development_val（7652 s，COMPLETED）；`rank`（8150 s，COMPLETED）。两者都核对了权重不变。
- 第 4 组的比较族按方案只有 2 个比较；比较族命令为此增加 `--family-size` 选项（本地提交 `9463480`，先写测试，默认值 8 不变）。
- 合计已用 64571 s = 17.936 h（上限 22 h）。方案 §6.1 的作业全部完成。

### 读出（development_val，33 次膝扫描；事实）

- 第 2 组：有不少于 1 万体素软骨病变所见的扫描 0 / 33（原运行第 6000 步 32 / 33）；不少于 1000 体素的半月板撕裂所见仍在 33 / 33 次扫描上。每次扫描约 1525 个所见（原运行约 629）。
- 第 1 组：框命中 31 / 53，同扫描内换位对照的偶然命中率 0.630，p = 0.90。
- 第 4 组（2 个比较，Holm）：半月板撕裂检出排序证据（患者平均百分位 0.669，区间 0.568–0.767，Holm p = 0.008）；软骨病变未检出排序证据（0.476，0.357–0.591）。原运行同一步分别是 0.466 与 0.399。
- 第 5 组：脑梗死 Dice 0.688（原 0.698）；髌骨软骨 Dice 0.573（原 0.772），其余五块膝组织在 ±0.03 之内。
- 回放与可比性核对见前几节，全部一致。

### 按冻结的读法（方案 §5）

- 阳性需要框命中高于换位对照，不满足；阴性的两种情形都不完全成立（软骨的大片阳性区消失；半月板检出排序证据）。
- 执行方的描述：最接近"不确定"（有一部分改善，但框命中不高于换位对照；另一项任务明显变差）。最终归类由研究者判断。
- 仍是假设、没有检验：软骨上的大片所见被拆成小块；半月板上没有压住与宿主区可用负体素少有关；髌骨软骨 Dice 的下降与框目标的变化有关；半月板的排序证据在别的种子或检查点上是否仍在。
- 按方案，不自动启动下一次训练；可能的下一步列在结果报告第 8 节，每一项都需另行请示。

## 分区负项实验：研究者的最终归类与追加的探索性检查（2026-11-29）

时间只用撰写本节的机器（Mac）的时钟与时区（PST）；不取、不记服务器端的时间。前几节、冻结的方案与结果报告已有的内容都没有改写。`scientific_conclusion` 仍为 NOT_EVALUATED，`core_target_validated` 仍为 `null`；这两个字段没有改动。locked_test 未读。

### 研究者的决定（2026-11-29）

| 项 | 内容 |
| --- | --- |
| 经过 | 研究者输入 "continue"。执行方没有把它读作归类或批准，用两道选择题请示；下面两项是研究者在选择题里选定的 |
| 分区负项实验的归类 | **不确定**，按它预注册的读法（`negzone_pilot_prereg_20261120.md` §5）。只针对这一次试验：第 6000 步的一个检查点、一个种子、开发集。不是对项目目标的结论，也不写进 `scientific_conclusion` |
| 追加的检查 | 研究者选了"只读 2000、4000 步"：对本次运行第 2000、4000 步各做一次 `rank`。只推理、不训练；探索性读出；不并入原来 2 个比较的 Holm 族；不改变归类 |
| 预算 | 追加 2 h，整个实验的上限由 22 h 到 24 h；此前已用 17.936 h。两个作业各上限 3.0 h |
| 没有选的 | 逐次扫描的组织 Dice；原运行在同样步数上的并列读出。不做 |
| 保持不动的 | 不训练；不改历史结果与评价阈值；不读 locked_test；不合并 PR #2；不自动启动下一次训练；推送另行请示 |

归类同时补记在结果报告 `negzone_pilot_20261123.md` 第 12 节与 `negzone_classification_decision_20261125.md` 第 5 节；两份文件原有的各节没有改写。

### 冻结的读法与执行

- 读法与执行计划在启动任何作业之前写定并提交：`negzone_followup_prereg_20261129.md`（sha256 `aab4f9f2520c5062c548d85b930cf61d8f2472254f8496e69e8acbf3a68d8101`）。
- 读取的检查点（服务器上算出的文件 sha256）：第 4000 步 `0d2b1624…ab39`，第 2000 步 `28c09f46…738e`。先读第 4000 步。入口、取值、种子与代码（`e7f02b8`）同第 6000 步的 `rank`。
- 对这两个检查点不用"检出 / 未检出排序证据"的说法，只陈述效应量的符号、区间下限是否高于 0.5 与原始 p。把三个检查点的 6 个比较当作一个族的 Holm 只作敏感性参考。
- 它不能说明的：三个检查点来自同一次运行、同一个种子，不能代替换种子重复；原运行在这两步没有读出，没有对照。
- 追加预算的记录文件 `unified_negzone_pilot_budget_addendum_20261129.yaml` 在服务器的私有目录里，没有程序读它；计划文件、计划哈希与已签的批准都不变。
- 本节写成时两个作业都还没有启动；结果另写一节。

## 分区负项实验：追加检查的读出——第 2000、4000 步（2026-11-29）

时间只用撰写本节的机器（Mac）的时钟与时区（PST）；不取、不记服务器端的时间。前几节与冻结的读法文件都没有改写。`scientific_conclusion` 仍为 NOT_EVALUATED，`core_target_validated` 仍为 `null`；这两个字段没有改动。locked_test 未读。完整的结果与出处在 `reports/v5/negzone_followup_20261129.md`。

### 执行

- 两个 `rank` 作业依次在一张空闲的 A800 上进行：第 4000 步本机计时 8857 s，第 2000 步 10295 s；都是 COMPLETED，结束时权重核对为未改动。
- 三个检查点读到的框与可比摆放池一致，没有"不可判读"的情形。
- 合计已用 83723 s = 23.256 h（上限 24 h）。
- 追加预算的记录文件 `unified_negzone_pilot_budget_addendum_20261129.yaml` 由执行方按 2026-11-10 的长期授权写下（署名 "Congcong"，文件内注明；sha256 `0bb40e69…978d`）。
- 冻结文件里的三种说法与 6 个比较的 Holm 敏感性是执行方在冻结时定的；研究者选定的是检查的内容、它的探索性质与预算。

### 读出（development_val；事实）

| 类别 | 第 2000 步 | 第 4000 步 | 第 6000 步（已有） |
| --- | --- | --- | --- |
| 半月板撕裂：患者等权的平均百分位（95% 患者区间），原始 p | 0.583（0.476–0.698），0.0945 | 0.596（0.466–0.727），0.0650 | 0.669（0.568–0.767），0.0040 |
| 软骨病变：同上 | 0.452（0.338–0.567），0.794 | 0.446（0.326–0.567），0.819 | 0.476（0.357–0.591），0.656 |

### 按冻结的读法

- 第 2000、4000 步的 4 个比较不进入预注册的比较族；预注册的读出（第 6000 步半月板检出，Holm p = 0.008）与研究者的归类"不确定"都不变。
- 半月板撕裂：第 2000、4000 步的效应量为正，区间下限都不高于 0.5。按冻结的说法："只在第 6000 步出现"。这是事先定下的用语，只描述区间下限的情况，不是"第 6000 步的结果出于偶然"的结论；检查点之间的差没有做检验。
- 软骨病变：三个检查点的效应量都是负的，区间下限都不高于 0.5。
- 敏感性参考（不进入判读）：6 个比较作为一个族时，第 6000 步半月板的 Holm p = 0.0239，不高于 0.05。
- 仍是假设、没有检验：半月板的排序证据随训练步数增强；第 6000 步的取值是一个较小效应上的偏高取值；换种子时是否仍检出。三个检查点来自同一次运行、同一个种子，这次检查不能代替换种子重复；原运行在这两步没有读出，没有对照。
- 没有启动任何后续作业；不自动启动下一次训练；可能的下一步列在结果文件第 7 节，每一项都需另行请示。

## 真实 T07/T08 运行（2026-11-08，amax）

研究者 2026-11-08 同意：写 amax（新工作目录与私有子目录）、最多 2 张空闲 GPU、ISLES-2022 与 SKM-TEA 的数据使用（批准文件由研究者本人写入，尚未写入）、L8 划分规则（SKM 官方划分；ISLES 按病灶体积三分位分层 70/15/15，种子 20261108）。

| 项 | ISLES-2022 → `isles_u` | SKM-TEA → `skm_a` |
| --- | --- | --- |
| 来源核验 | 配对 250/250；图像–mask 几何 500/500 一致（`source_check_isles_2022.md`） | 配对 155/155；通道核验 155/155（137 例 x/y 互换，18 例另有 z 反转）（`source_check_skm_tea.md`） |
| 标签取值 | 247 通过，3 例全零 mask（保留为完整阴性） | 155 通过 |
| 迁移 | 250/250；索引与物理几何 verified | 155/155；索引 verified，物理几何 unknown（头文件无单位，毫米指标为 NA） |
| 降采样损失（候选因子） | 2×2×2：147 例共 846 个病灶连通域消失 → 建议不降采样 | 2×2×1：薄软骨与半月板共 151 个连通域消失 → 建议不降采样 |
| 冻结划分 | train 175 / development_val 38 / excluded 37 / locked_test 0（`split_isles_u.md`） | train 86 / development_val 33 / excluded 36 / locked_test 0（`split_skm_a.md`） |
| G-DATA 证据 | 6 项 PASS（`gdata_evidence_isles_2022.md`） | 6 项 PASS（`gdata_evidence_skm_tea.md`） |

- 全部 v41 记录带遗留曝光 `legacy_foundation_model_unverified`（角色 unknown），按 Proposal §3.3 阻断所有 lineage 的 locked_test，规则原本分到 locked_test 的组移到 `excluded`（blocker `LEGACY_EXPOSURE_UNKNOWN:isles_u,skm_a`）。B2 只用开发集，不受影响；G-LOCKED 之前须由研究者核实旧模型的实际曝光，并按同一规则与种子重新冻结。
- §1.6 关闭：L1–L3（`dfbef2d`），L8（规则登记于 `configs/v5/split_rule_*.yaml`，划分随真实 T08 冻结）。
- 本轮上下文、裁定与待办汇总：`reports/v5/real_run_t07_t08_report_20261108.md`。

## T10 真实运行准备与 T11 前期导入（2026-11-09）

本轮与历史分开记录。

- 本轮在 amax 上的运行（数据链复核、预测量、batch 检查）用的是提交 `2c2b7ab`。
- 收尾时把代码同步到 `3a478cb`，服务器 CPU 测试 691 passed，检出无改动，两个 smoke 计划的哈希不变。
- 没有重跑 T07/T08。

| 项 | 本轮结果 | 依据 |
| --- | --- | --- |
| 修复 3a：G-DATA 数据链守卫 | 来源策略、来源核验、冻结划分和迁移记录必须同属一条链。正确输入下证据逐字节不变；用 ISLES 输入评估 skm_a 被 `SCOPE_POLICY_MISMATCH` 拒绝 | `623f90b`；`t10_preapproval_20261109.md` §2 |
| 修复 3b：完整训练步测量 | 测量覆盖 optimizer.step、优化器状态、scaler 和调度器；OOM 按规则记录，不重试；只测前向加反向不能使候选可用 | `6fcb8fe`；`t10_preapproval_20261109.md` §3 |
| smoke 支撑 | 子集契约（`hash_rank_v1`，固定列表加哈希）；检查点写完后受控暂停；过拟合按窗口均值判定；续训对比 | `7fc47de`、`ed52709` |
| 驱动 `real_t10_v5.py` | 子命令：plan-hash、premeasure、batch-check、smoke、gdata-gate、gbase-gate（G-BASE 只读取按关卡分键的 resources 批准） | `3fabf80`、`e5742e1`、`2165233` |
| smoke 计划 | isles_u 和 skm_a 各一份，**提案，未批准**（sha256 为 `02b5c260…`、`93ce6daa…`） | `configs/v5/proposals/smoke_*.yaml` |
| 批准前运行 | 合成张量预测量（每个 scope 用 1 张 A800，候选全部 OK，都含优化器状态）；CPU 真实 batch 检查（每个 scope 读 2 个 train 样本，不注册运行） | `t10_preapproval_20261109.md` |
| 待批准材料 | 一次性提交 A：G-DATA data_use；B：smoke resources；C：smoke PASS 后的 G-BASE resources 与基线预算 | `t10_approval_package_20261109.md` |
| T11 前期（SKM） | 框和 tissue_id 导入代码，22 项合成测试；联合 scope 与来源绑定当时为提案，2026-11-10 获批准 | `0883395`；`t11_skm_joint_early_admission_20261109.md` |

- 基线驱动 `real_baseline_v5.py` 已与两份基线计划提案一起提交，见下文“基线驱动与批准 C 材料”。

### 真实 smoke（2026-11-09，amax，批准 A、B 由研究者签署后）

- 研究者签署：批准 A（G-DATA data_use）和批准 B（smoke resources）的文件由研究者写入，签名 CONGCONG，日期 2026-11-09。研究者同时授权把 ISLES-2022、SKM-TEA 用于本研究。
- G-DATA 关卡：isles_u 和 skm_a 均为 PASS（代码 `d99c981`）。
- 环境：1 张空闲 A800；Python 3.11、torch 2.5.1；启动时设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，与代码中确定性模式的设置相同。
- **第一次 isles_u（代码 `d99c981`）：失败，记录保留在私有目录。**
  - 失败位置：续训加载检查点时报 `TypeError: RNG state must be a torch.ByteTensor`。
  - 原因：检查点按运行设备加载，CPU 上的 RNG 状态被搬到了 GPU。合成测试只在 CPU 上跑，没有覆盖到。
  - 修复：`b4d9630`，加回归测试。另加 CUDA 端到端 smoke 测试（`5fea585`），在 amax GPU 上通过。
  - 计划、判定标准和哈希都没变。

| 项 | isles_u（代码 `5fea585`，重跑） | skm_a（代码 `5fea585`） |
| --- | --- | --- |
| 结果 | PASS，用时 0.057 h（预算 2 h） | PASS，用时 0.332 h（预算 2 h） |
| 按规则选中的候选 | 112×112×64，b2，fp32 | 192×192×48，b2，fp32 |
| 过拟合 | 损失下降 0.943（≥ 0.5），Dice 0.929（≥ 0.5） | 损失下降 0.584（≥ 0.5），Dice 0.607（≥ 0.6，余量小） |
| 续训对比（第 300 步暂停） | 计数器全部一致，参数逐位一致 | 计数器全部一致，参数逐位一致 |
| 全体积推理 | 通过校验，按哈希重新加载，形状同原网格 | 同左 |
| 报告 | `gpu_measurement_isles_u.md`（training_smoke sha256 `bf4ebff6cad2d0991327ca9252a2a9af53dc05de76208d27634b93b4cc507f73`） | `gpu_measurement_skm_a.md`（training_smoke sha256 `0fc50ac8ae0b2af99bba498c340214c5ad2518487c944577a617f5f5d0e64038`） |

- 读取的数据：每个 scope 只读子集规则选出的 2 个 train 样本，并登记为 run_kind `smoke` 的曝光。development_val 和 locked_test 都没有读。
- 冻结的 patch、batch 和精度：按 `first_ok_within_memory` 规则选中的候选（见上表），将作为基线计划提案的取值。
- G-BASE 预评估：两个 scope 的五项证据（g_data、supervision_policy、input_policy、frozen_dev_split、training_smoke）全部 PASS。门控为 BLOCKED，唯一阻断是 `APPROVAL_MISSING:resources`，即批准 C。smoke 批准不能打开这个门控。
- T10 的 `data_run_status` 当时记为 PARTIAL：smoke 已完成，真实基线没有运行。2026-11-10 两个基线完成后改为 PASS，见下文"真实基线"。

### 基线驱动与批准 C 材料（2026-11-09，未运行）

- 驱动 `anatobind/v41/real_baseline_v5.py`：
  - 子命令 `plan-hash`、`baseline`；
  - 随机初始化，用全部 train 训练，选择规则 `last`；
  - 在全部 development_val 上整卷推理，按患者等权汇总；locked_test 不读。
- 拒绝条件：
  - 计划必须是已通过 smoke 的配方加上规则选中的候选，其他改动一律拒绝；
  - 批准 C 必须按关卡分键并写明计划 sha256，否则在读取数据之前拒绝；
  - 训练失败或超出整体预算时，停在当前阶段并记录，不重试，不出部分结果。
- 测试：`tests/v5/test_real_baseline.py`，12 项，全部基于合成数据。
- 基线计划（**提案，未批准**）：
  - isles_u：`baseline_isles_u.yaml`，sha256 `96040004…`；
  - skm_a：`baseline_skm_a.yaml`，sha256 `3809a1ce…`。
- 待签材料：`t10_approval_c_20261109.md`，含批准文件格式、预算、资源和执行命令。
- 状态：两个基线 2026-11-10 完成，见下节。

### 真实基线（2026-11-10，amax，批准 C 签署后）

- 批准 C：`gbase_resources_20261109.yaml`，签名 CONGCONG，2026-11-09；写入前重新计算的两份计划哈希与材料一致。该文件由执行代理在研究者本次会话的明确授权下写入，属一次性例外，已在报告中记录。
- G-BASE-U、G-BASE-A 均 PASS，无阻断（代码 `c7cd0c1`）。

| 项 | isles_u | skm_a |
| --- | --- | --- |
| 结果 | COMPLETED，1.477 h（预算 5 h），A800 × 1 | COMPLETED，4.331 h（预算 8 h），A100 × 1（计划写 A800，研究者启动前同意改用） |
| 训练 | 随机初始化，train 175，30000 步，选择 last | 随机初始化，train 86，20000 步，选择 last |
| 开发集 | 38 患者；Dice 0.752，HD95 15.8 mm，NSD 0.881，病灶灵敏度 0.641，FP/scan 2.34 | 33 患者；Dice 0.831–0.887（六类） |
| 报告 | `module_baseline_isles_u.md`（sha256 `93467cb664be1eb44666f900d77bdea8993c5f5ae38d3dff26a9f906bf1d7409`） | `module_baseline_skm_a.md`（sha256 `6171e1381e78f42fc4725e9ff87f2400a217ce07bba1f1f47c86dd137a27aee5`） |

- 读 train（`training` 曝光）与 development_val（`model_selection` 曝光）；locked_test 未读。无失败、无重试、计划未改。
- 汇总：`t10_baseline_report_20261110.md`。T10 `data_run_status` 改为 PASS；科学结论仍 NOT_EVALUATED，不形成阈值。

## 阶段 A 补修（plan_v5.md §2A，外部审查后）

| 任务 | 提交 | 内容 | 测试 |
| --- | --- | --- | --- |
| FX1 | `c6427e9` | 准入证据绑定 scope_hash、来源（id、版本）与任务；测试专用批准人在非 fixture 模式下被拒 | `tests/v5/test_gates_v5.py` |
| FX2 | `f246926` | StateReference 按参照组织身份应用 A 的输入可见性（新原因位 `a_not_visible`=128） | `tests/v5/test_tissue_state_metrics.py` |
| FX3 | `fa15697` | `memory.md` 停止跟踪、加入忽略，新增 `memory.example.md` | `tests/v5/test_status_docs.py::test_memory_md_untracked_and_ignored` |
| FX4 | `4a5ae80` | D1–D4 决定登记；README、traceability、plan 同步 | `tests/v5/test_status_docs.py::test_decisions_recorded_with_separate_statuses` |

补修经独立终审（With fixes：Important 4、Minor 6）后一轮修复：G-DATA 批准另绑定来源与版本；fixture 模式的决定记录 `fixture_mode` 与 `fixture_approvals`，标记为 fixture 的证据在非 fixture 模式下被拒；补齐按组织的 A 可见性与同任务跨 scope 证据的守护测试；本节与 D2 记录更正。
