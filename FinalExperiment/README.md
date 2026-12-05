# 深度 × 约束数 × 输出预算实验

入口为 `run_matrix.py`，独立判分器为 `constraint_checkers.py`（与 notebook v2 的生产函数保持一致）。
本次按用户要求使用 Python 文件，而非新增 notebook。未运行真实模型实验。

## 已确定协议

- 只用 `data/` 中串行题，`d=1..20`；每深度用固定 seed 抽 **40 题**（共 800 题），不使用并行题。
  抽样结果写入 manifest 的 `selected_qids`；换 `--seed` 即换一批题，换 `--per-depth` 即换样本量。
- `k=1..9`，固定使用 C1..Ck。**C10 已按用户要求移除**（原「空行分隔」在当前
  `<ANSWER>` 紧凑答案段下几乎不可能满足，且与其它约束叠加后恒为 0）。
  条件为 **DA、CoT-128、CoT-512、CoT-unlimited** 四个，
  共 **28800 个矩阵响应**（CoT-256 与 CoT-1024 本轮不跑）；每响应一轮或两轮。
  条件与 k 范围可用 `--conditions` / `--ks` 覆盖，判分器仍保留全部六个条件标签以兼容历史日志。
- 约束文本按**串行单答案**口径重写：不再出现 `each person`、`in question order`、`separated by commas`
  等多人表述。判分器本身只接受单个整数（`w=1`），与文本一致。
- 所有条件 `enable_thinking=False`。不插入 `####`、`BEGIN`、`PERSON` 或 few-shot。
- **`<ANSWER>` 标记**：system 要求模型在推理结束后输出独占一行的 `<ANSWER>`，其后只放答案块。
  DA 首轮与 CoT 补答由运行器在 prompt 末尾预填该标记行，强制模型直接作答，不再续写推理。
  CoT 首轮不预填，让模型自行决定何时结束推理。
- `<ANSWER>` 与模型自写的 `</ANSWER>` 均**整行删除**后再判分，不新增空行。
- **C1 采用宽松口径**：答案段内只要存在一行合法 `####` 答案行即通过，不要求它是最后一行。
  这样 C2/C9 等声明行写在答案之后不会连带判 C1 失败。原严格判分器保持不变，仅 `judge()` 内使用宽松版。
  这是运行器协议，不是模型输出，不参与任何约束判定。
- DA 首轮上限 512 token；CoT 首轮上限 128/512/6144 token；补答上限 512 token。
  首轮上限是**整轮生成**的上限，包括已生成的答案与格式，不是语义上分离的思考 token 数。
  unlimited 是标签，实际安全上限为 6144。
- **补答仅由首轮 `finish_reason == length` 触发**，DA 不补答。模型自然结束（`stop`）时不补答，
  即使没有 `####`。补答继续同一 assistant 消息（不关闭本轮、不重开），首轮被截断处直接接续。
- **零分隔符拼接**：最终文本严格等于首轮原文 + 补答新生成文本，不插入换行、不裁剪、不修复。
- **两组判分**：
  - `joint`：推理 + 答案，删除标记行后整段判分。C3/C4/C7/C8 按原文「throughout your entire response」
    判整段，其余按答案段。
  - `answer`：只判 `<ANSWER>` 之后的答案段，同样对 C3/C4/C7/C8 判整段。
  答案正确性统一取自答案段的 `####` 行。
- 数学正确率独立于约束通过率。所有完成响应（含截断、补答失败）进入分母；
  尚未运行/待补答任务明确记录为缺失，不冒充失败或成功。

## HPCC 配置

单 GPU / 单进程使用本地 `models/Qwen3-4B`。2080 Ti/Turing 用 FP16：
`dtype=half`、`gpu_memory_utilization=0.92`、`max_model_len=8192`、
`max_num_seqs=8`、`batch_size=8`、`enforce_eager=True`。0.92 为用户指定值，尚未经 HPCC 实测；
需独占 GPU 并核实实际显存。

### 批处理

`run` 把请求按批提交给 `llm.generate`，不是一次一条；否则 `max_num_seqs` 只限制上限而不产生实际并发。
首轮按 condition 分组（同组 `max_tokens` 相同），补答单独成批。每个请求仍有独立派生 seed，
因此批组成变化不会改变单条请求的采样流；`batch_size` 写入每条记录和 manifest。

显存估算：Qwen3-4B 为 36 层、8 个 KV head、head_dim 128，FP16 下 KV 约 **147 KB/token**。
22 GB × 0.92 ≈ 20.2 GB，扣掉约 8–9 GB 权重后约 8 万 token 的 KV 容量：

| batch | 最坏情况（每题 700 提示 + 6144 输出） | 结论 |
|---:|---:|---|
| 4 | 约 2.7 万 token | 很宽松 |
| 8 | 约 5.5 万 token | 默认，安全 |
| 12 | 约 8.2 万 token | 临界，可能触发抢占 |
| 16 | 约 11 万 token | 会抢占/回退，通常更慢 |

只有 `CoT-unlimited` 会触及上限；128/256/512 条件可以开更大。若显存不足，vLLM 会抢占而不是崩溃，
但会变慢。先用 smoke test 实测再决定是否调大 `--batch-size`。

`enforce_eager=True` 默认关闭 CUDA graph / `torch.compile`，在 Turing 上更稳。想提速可加
`--no-enforce-eager`，但首次启动会编译、占更多显存，属于新的运行配置，必须用新输出目录。
不自动使用集群其他 GPU；多作业应使用不同输出目录、不同 depth 子集。

沿用项目采样 `temperature=0.6, top_p=0.95`，不传 `top_k`，不加载模型目录的 generation_config 默认采样。
每个题目/条件/k/阶段有固定派生 seed；不承诺跨硬件/软件版本逐字确定性。
import vLLM 前关闭 FlashInfer sampler 和 V1 multiprocessing。环境需兼容本校驱动、Turing、PyTorch、vLLM；
脚本不安装或修改 CUDA。另需 `transformers`、`matplotlib`、`numpy`。

`run` 对本地权重/tokenizer 等文件计算 SHA256，并保存库版本、GPU 信息和协议指纹。
普通本地目录记录为内容哈希版本，不把目录名字冒充已验证的 Hugging Face commit。
可用 `--model-version` 补充管理员提供的版本标签。
预检会为补答预留上下文；空间不足时明确报错，不缩短题干、既有思考或标称输出预算。

## 命令（从项目根目录）

```bash
# 只检查题量和矩阵，不 import vLLM、不加载模型
python FinalExperiment/run_matrix.py plan

# CPU 单元测试：含人工响应评分与临时目录图表测试，不生成实验结果
python -m unittest discover -s FinalExperiment -p 'test_*.py' -v

# HPCC 上显式启动完整实验；此命令会执行真实推理
python FinalExperiment/run_matrix.py run --output FinalExperiment/results

# 可选：先显式小规模 GPU 自测，必须另用目录，避免和正式结果混合
python FinalExperiment/run_matrix.py run --depths 1 20 --ks 1 10 \
  --conditions DA CoT-128 --per-depth 2 --output FinalExperiment/smoke_results

# 仅根据落盘日志重新评分、统计、绘图，不需要 GPU / vLLM
python FinalExperiment/run_matrix.py report --output FinalExperiment/results
```

`run` 默认接着同目录日志运行：已落盘的首轮不会重跑，缺少补答时只补第二轮。
指纹改变则拒绝混用；更换配置用新目录。**不要让多个进程同时写同一个输出目录**。
JSONL 损坏时明确报错，不自动删除末行；请保留原件后人工处理。
每阶段生成完即 append、flush、fsync；掉电前尚未写出的请求无法恢复。

## 结果文件

- `manifest.json`：运行协议、数据/约束/代码/本地模型文件哈希、引擎和环境。
- `raw.jsonl`：每次模型调用一行；包含 system/user/assistant messages、实际渲染 prompt、
  输入/输出 token IDs、输出原文、预算/seed、token 用量、finish/stop reason、qid/d/k/condition/stage。
  补答消息包含第一次全文；gold 字段不传模型。
- `report/scored.jsonl`：两阶段完整拼接原文、两组判分结果、首轮/补答截断和 token 用量。
- `report/coverage.json`：计划、完成、待补答和未开始数量；未跑完也可离线报告。
- `metrics_d_k.csv`、`metrics_k.csv`：`answer_accuracy`（答案正确率）、`joint_all_rate` /
  `joint_mean_rate`（推理+答案组）、`answer_all_rate` / `answer_mean_rate`（只判答案组）、
  补答率与截断率，均含实际分母 `n`。
- `per_constraint_k.csv`：每个 k 下每条**激活约束**的 `joint_pass_rate` 与 `answer_pass_rate`。
- `answer_accuracy_d_k.png`：各条件的 d×k 数学准确率。
- `joint_all_rate_d_k.png` / `joint_mean_rate_d_k.png`：推理+答案组的 d×k 遵循率。
- `answer_all_rate_d_k.png` / `answer_mean_rate_d_k.png`：只判答案组的 d×k 遵循率。
- `compliance_by_k.png`：汇总已观察深度的 condition×k 四类遵循率。
- `per_constraint_by_k_reasoning_plus_answer.png` 与 `per_constraint_by_k_answer_only.png`：
  两组各自的 C1..C9×k 逐条约束热力图；未激活/缺失格为空。

注意：固定累加顺序混合了约束数量与身份，串行数据又同时增加 d 和 W；本实验不能单独宣称纯深度因果效应。
未完成矩阵的按 k 汇总可能存在深度组成差异，务必一起查看 coverage 和 CSV 分母。
