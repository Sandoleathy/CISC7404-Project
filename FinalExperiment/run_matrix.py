"""串行 d×k×预算实验：plan 不加载模型；run 推理；report 只读日志生成图表。"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
from datetime import datetime, timezone

from constraint_checkers import (
    CONDITIONS, CONSTRAINT_VERSION, check_constraint,
    answer_candidates, lines_of, parse_answer_line, validate_active,
)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'serial-budget-v4-answer-marker-c10-removed'
TRUNCATED = ('length', 'max_tokens')
# 本轮实验只跑这四个条件；判分器仍保留全部六个标签以兼容历史日志。
EXPERIMENT_CONDITIONS = ('DA', 'CoT-128', 'CoT-512', 'CoT-unlimited')
# C10 已按用户要求移除，k 轴为 1..9（C1..C9）。
EXPERIMENT_IDS = ('C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9')
MAX_K = len(EXPERIMENT_IDS)
ANSWER_MARKER = '<ANSWER>'
ANSWER_CLOSE = '</ANSWER>'
# 运行器插入的 <ANSWER> 与模型自写的 </ANSWER> 都不参与约束判定，整行删除。
MARKER_LINES = frozenset({ANSWER_MARKER, ANSWER_CLOSE})
DA_MODE = (
    'Give the final counts and requested fields or formatting markers only. '
    'Do not explain, reason aloud, or show calculations. '
    'Write the exact line <ANSWER> and put everything required after it. '
    'Nothing may come after the <ANSWER> marker except the required answer block.'
)
COT_MODE = (
    'Solve step by step, showing intermediate calculations. '
    'When your reasoning is finished, write the exact line <ANSWER> and then put the final answer '
    'and every requested declaration or marker after it. '
    'Nothing may come after the <ANSWER> marker except the required answer block.'
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    # 不静默跳过损坏的末行，避免把未记录的生成当作完成。
    with Path(path).open(encoding='utf-8') as stream:
        for i, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f'{path}:{i}: invalid JSON; preserve and inspect this log') from exc


def append_jsonl(path, record):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def prefix_constraints(k):
    """k 条约束固定取 C1..Ck；k 上限由 EXPERIMENT_IDS 决定（C10 已移除）。"""
    if type(k) is not int or not 0 <= k <= MAX_K:
        raise ValueError(f'k must be an integer in 0..{MAX_K}')
    return EXPERIMENT_IDS[:k]


def load_inputs(args):
    definitions = list(read_jsonl(args.constraints))
    if [c['id'] for c in definitions] != list(EXPERIMENT_IDS):
        raise ValueError('Constraint JSONL must contain C1..C9 exactly once, in order')
    if any(c['constraint_version'] != CONSTRAINT_VERSION for c in definitions):
        raise ValueError('Constraint version does not match the copied checkers')
    rows = [r for r in read_jsonl(args.data) if r['kind'] == 'serial']
    counts = Counter(r['d'] for r in rows)
    if counts != Counter({d: 100 for d in range(1, 21)}):
        raise ValueError(f'Expected 20 depths × 100 serial questions, got {counts}')
    if len({r['qid'] for r in rows}) != len(rows):
        raise ValueError('Duplicate qid')
    if any(r['w'] != 1 or r['answer_decimals'] != 0 for r in rows):
        raise ValueError('Expected integer serial questions')
    rows = sorted((r for r in rows if r['d'] in args.depths), key=lambda r: (r['d'], r['qid']))
    # 每个深度用固定 seed 抽样，抽样结果写入 manifest；换 --seed 即为另一批题。
    selected = []
    for d in args.depths:
        group = [r for r in rows if r['d'] == d]
        if args.per_depth < len(group):
            rng = random.Random(f'{args.seed}:{d}')
            group = rng.sample(group, args.per_depth)
        selected.extend(sorted(group, key=lambda r: r['qid']))
    return definitions, selected


def make_messages(row, condition, active, definitions, previous=None):
    mode = DA_MODE if condition == 'DA' or previous is not None else COT_MODE
    instructions = {c['id']: c['instruction'] for c in definitions}
    system = '\n'.join(['Solve the math word problem.', mode] +
                       [f'{cid}: {instructions[cid]}' for cid in active])
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': row['q']}]
    if previous is not None:
        messages.append({'role': 'assistant', 'content': previous})
    return messages


def render_prompt(tokenizer, messages, suffix=''):
    # Qwen 的 assistant 模板会剥除开头换行、解释 think 标签；不能用于原文无损续写。
    # 先按 enable_thinking=False 渲染新 assistant 起点，再原样附加已有 assistant 文本。
    continuation = messages[-1]['role'] == 'assistant'
    base = messages[:-1] if continuation else messages
    prompt = tokenizer.apply_chat_template(
        base, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    if continuation:
        prompt += messages[-1]['content']
    return prompt + suffix


def answer_parts(text):
    """按 <ANSWER> 标记行切分可见文本。

    返回 (去掉标记行的整体文本, 标记行之后的答案段)。没有标记时两者都等于原文。
    <ANSWER> 与模型自写的 </ANSWER> 都整行删除，不新增空行，因此不影响 C10 的空行判定。
    """
    lines = text.replace('\r\n', '\n').split('\n')
    split_at = None
    for index, line in enumerate(lines):
        if line.strip() == ANSWER_MARKER:
            split_at = index
            break
    body = [line for line in lines if line.strip() not in MARKER_LINES]
    whole = '\n'.join(body)
    if split_at is None:
        return whole, whole
    return whole, '\n'.join(line for line in lines[split_at + 1:]
                            if line.strip() not in MARKER_LINES)


# 按约束自身声明的 applies_to 归属：整个回答 vs 答案段。
ENTIRE_RESPONSE = frozenset({'C3', 'C4', 'C7', 'C8'})


def check_c1_anywhere(text, row, active):
    """宽松 C1：答案段内只要存在一行合法 #### 答案行即可，不要求它是最后一行。

    仍保留原来的答案语法与元数要求（C3 激活时接受编码数字，C6 激活时接受方括号）。
    这样 C2/C9 等声明行写在答案之后不再连带判 C1 失败。
    """
    active = validate_active(active)
    for line in lines_of(text):
        parsed = parse_answer_line(line)
        if (parsed is not None
                and len(parsed['values']) == row['w']
                and ('C3' in active or all(k == 'decimal' for k in parsed['kinds']))
                and ('C6' in active or not parsed['bracketed'])):
            return True
    return False


def judge(text, row, active, condition, finish_reason):
    """返回两个判分组：joint=推理+答案，answer=只判答案段。

    答案正确性始终取自答案段（#### 行所在位置），两组共用。
    """
    whole, answer = answer_parts(text)
    result = {'joint': {}, 'answer': {}}
    for name, body in (('joint', whole), ('answer', answer)):
        per = {}
        for cid in active:
            if cid == 'C1':
                per[cid] = check_c1_anywhere(answer, row, active)
            else:
                per[cid] = bool(check_constraint(
                    cid, answer if cid not in ENTIRE_RESPONSE else body, row, active))
        candidates = answer_candidates(answer)
        complete = len(candidates) == 1 and len(candidates[0][1]['values']) == row['w']
        values = candidates[0][1]['values'] if complete else None
        answer_ok = values == [int(v) for v in row['answers']]
        result[name] = {'per_cons': per, 'cons_pass': all(per.values()),
                        'answer_complete': complete, 'answer_ok': answer_ok,
                        'answer_values': values, 'joint_ok': answer_ok and all(per.values())}
    result.update({'qid': row['qid'], 'condition': condition, 'active': list(active),
                   'k': len(active), 'finish_reason': finish_reason,
                   'truncated': finish_reason in TRUNCATED})
    return result


def budget(condition, args):
    if condition == 'DA':
        return args.answer_tokens
    if condition == 'CoT-unlimited':
        return args.unlimited_tokens
    return int(condition.split('-')[1])


def needs_fallback(condition, first):
    """补答仅由首轮截断触发；DA 不补答。"""
    return condition != 'DA' and first['finish_reason'] in TRUNCATED


def jobs(rows, args):
    for row in rows:
        for k in args.ks:
            for condition in args.conditions:
                yield row, k, condition


def iter_batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def pending_stage1(all_jobs, stages, args):
    # 同一 condition 的 max_tokens 相同，先按 condition 分组再切批，便于批量解码。
    for condition in args.conditions:
        group = [j for j in all_jobs
                 if j[2] == condition and (key_of(j[0]['qid'], j[1], condition), 1) not in stages]
        yield from iter_batches(group, args.batch_size)


def pending_stage2(all_jobs, stages, args):
    # 补答只由首轮真实截断触发；DA 无补答机制。
    group = []
    for row, k, condition in all_jobs:
        if condition == 'DA':
            continue
        key = key_of(row['qid'], k, condition)
        first = stages.get((key, 1))
        if first is None or (key, 2) in stages:
            continue
        if needs_fallback(condition, first):
            group.append((row, k, condition))
    yield from iter_batches(group, args.batch_size)


def run_matrix(rows, args, stages, generate_batch):
    """两阶段批处理调度；generate_batch(batch, stage) 返回本次新落盘的记录。"""
    all_jobs = list(jobs(rows, args))
    first_done = sum((key_of(r['qid'], k, c), 1) in stages for r, k, c in all_jobs)
    second_done = sum((key_of(r['qid'], k, c), 2) in stages for r, k, c in all_jobs)
    for batch in pending_stage1(all_jobs, stages, args):
        first_done += len(generate_batch(batch, 1))
        print(f'stage1 {first_done}/{len(all_jobs)} | stage2 {second_done}', flush=True)
    for batch in pending_stage2(all_jobs, stages, args):
        second_done += len(generate_batch(batch, 2))
        print(f'stage1 {first_done}/{len(all_jobs)} | stage2 {second_done}', flush=True)


def key_of(qid, k, condition):
    return json.dumps([qid, k, condition], separators=(',', ':'))


def sampling_seed(args, qid, k, condition, stage):
    return int(digest([args.seed, qid, k, condition, stage])[:8], 16) % (2**31)


def model_identity(path):
    # 普通本地目录不冒充已验证 HF commit；逐文件哈希固定真实权重和 tokenizer。
    files = sorted(p for p in path.rglob('*') if p.is_file() and
                   (p.suffix in ('.json', '.safetensors', '.jinja', '.model', '.txt')))
    if not any(p.suffix == '.safetensors' for p in files):
        raise ValueError(f'No safetensors found under {path}')
    return {str(p.relative_to(path)): file_hash(p) for p in files}


def run(args, definitions, rows):
    # 必须先设置环境再 import vllm；2080 Ti / Turing 使用 FP16。
    os.environ['VLLM_USE_FLASHINFER_SAMPLER'] = '0'
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    from vllm import LLM, SamplingParams
    import torch
    from transformers import AutoTokenizer

    model_path = args.model.resolve()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    engine_config = dict(model=str(model_path), dtype='half', gpu_memory_utilization=args.gpu_memory_utilization,
                         max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
                         enforce_eager=args.enforce_eager, seed=args.seed, generation_config='vllm')
    versions = {name: importlib.metadata.version(name) for name in ('vllm', 'transformers', 'torch')}
    config = {
        'protocol': PROTOCOL, 'data_sha256': file_hash(args.data),
        'constraints_sha256': file_hash(args.constraints), 'constraint_version': CONSTRAINT_VERSION,
        'runner_sha256': file_hash(Path(__file__)),
        'checker_sha256': file_hash(Path(__file__).with_name('constraint_checkers.py')),
        'model_files_sha256': model_identity(model_path), 'model_version_label': args.model_version,
        'model_source': 'local-content-hashes-not-a-verified-HF-commit',
        'engine': engine_config, 'versions': versions, 'python': platform.python_version(),
        'gpu': [dict(name=torch.cuda.get_device_properties(i).name,
                     total_memory=torch.cuda.get_device_properties(i).total_memory,
                     capability=list(torch.cuda.get_device_capability(i))) for i in range(torch.cuda.device_count())],
        'sampling': {'temperature': 0.6, 'top_p': 0.95, 'top_k_defined_not_passed': 20},
        'answer_tokens': args.answer_tokens, 'unlimited_tokens': args.unlimited_tokens,
        'enable_thinking': False, 'forced_answer_prefix': None, 'boundary_separator': '',
        'fallback': 'once only when the first call ends with finish_reason length; DA never falls back',
        'fallback_tokens': args.answer_tokens,
        'budget_policy': 'first-call total generated tokens, not a semantic reasoning-token counter',
        'depths': args.depths, 'ks': args.ks, 'conditions': args.conditions,
        'selected_qids': [r['qid'] for r in rows], 'seed': args.seed, 'per_depth': args.per_depth,
        'max_num_seqs': args.max_num_seqs, 'batch_size': args.batch_size,
    }
    run_id = digest(config)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / 'manifest.json'
    log_path = args.output / 'raw.jsonl'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['run_id'] != run_id:
            raise ValueError('Existing run has a different fingerprint; use a new --output directory')
    else:
        if log_path.exists():
            raise ValueError('raw.jsonl exists without manifest; refusing to mix runs')
        manifest = {'run_id': run_id, 'created_at': datetime.now(timezone.utc).isoformat(), 'config': config}
        with manifest_path.open('x', encoding='utf-8') as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
    stages = {}
    if log_path.exists():
        for record in read_jsonl(log_path):
            key = (record['key'], record['stage'])
            if record['run_id'] != run_id or key in stages:
                raise ValueError('Foreign run or duplicate stage in raw log')
            stages[key] = record

    # 预检整个所选矩阵；不能静默截断题干、裁剪旧推理或缩小标称预算。
    for row, k, condition in jobs(rows, args):
        active = prefix_constraints(k)
        first = render_prompt(tokenizer, make_messages(row, condition, active, definitions))
        direct = render_prompt(tokenizer, make_messages(row, 'DA', active, definitions))
        nfirst = len(tokenizer.encode(first, add_special_tokens=False))
        ndirect = len(tokenizer.encode(direct, add_special_tokens=False))
        first_budget = budget(condition, args)
        # 只有 CoT 条件可能补答，因此只为它们预留补答空间。
        # 小额余量应对原文重新分词的边界变化；真实补答请求仍再次检查。
        if condition == 'DA':
            required = nfirst + first_budget
        else:
            required = max(nfirst + first_budget,
                           ndirect + first_budget + args.answer_tokens + 32)
        if required > args.max_model_len:
            raise ValueError(f'Context preflight failed: {row["qid"]}, k={k}, {condition}: '
                             f'need about {required}, context={args.max_model_len}. '
                             'Increase --max-model-len explicitly; no input/budget was truncated.')

    llm = LLM(**engine_config)

    def generate_batch(batch, stage):
        # 一次 llm.generate 提交整批；批内共享阶段/预算，但每个请求保留独立 seed。
        prepared = []
        for row, k, condition in batch:
            key = key_of(row['qid'], k, condition)
            previous = stages[key, 1]['output_text'] if stage == 2 else None
            messages = make_messages(row, condition, prefix_constraints(k), definitions, previous)
            # DA 首轮与 CoT 补答都由运行器预填 <ANSWER> 行，强制模型直接作答。
            # 该标记是运行器注入，不属于模型输出；判分时整行删除。
            force_answer = condition == 'DA' or stage == 2
            suffix = '\n' + ANSWER_MARKER + '\n' if force_answer else ''
            prompt = render_prompt(tokenizer, messages, suffix)
            token_ids = tokenizer.encode(prompt, add_special_tokens=False)
            max_tokens = args.answer_tokens if stage == 2 else budget(condition, args)
            if len(token_ids) + max_tokens > args.max_model_len:
                raise ValueError(f'Context overflow before {key}, stage={stage}; no text trimmed')
            seed = sampling_seed(args, row['qid'], k, condition, stage)
            params = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=max_tokens,
                                    seed=seed, skip_special_tokens=False)
            prepared.append((row, k, condition, key, previous, messages, prompt, token_ids, params,
                             force_answer))
        outputs = llm.generate([{'prompt_token_ids': item[7]} for item in prepared],
                               [item[8] for item in prepared], use_tqdm=False)
        records = []
        for (row, k, condition, key, previous, messages, prompt, token_ids, params,
             force_answer), output in zip(prepared, outputs):
            completion = output.outputs[0]
            # 预填的 <ANSWER> 行拼回可见文本，使首轮/补答原文可直接拼接并保留标记。
            text = (ANSWER_MARKER + '\n' if force_answer else '') + completion.text
            # 保留所有模型新生成的可见文本，不去掉 think 标签或修复格式。
            record = {
                'run_id': run_id, 'key': key, 'qid': row['qid'], 'kind': row['kind'],
                'd': row['d'], 'w': row['w'], 'W': row['W'], 'k': k,
                'active': list(prefix_constraints(k)), 'condition': condition, 'stage': stage,
                'messages': messages, 'rendered_prompt': prompt, 'prompt_token_ids': token_ids,
                'enable_thinking': False, 'assistant_prefill': previous,
                'forced_answer_marker': force_answer,
                'boundary_separator': '', 'sampling': {'temperature': 0.6, 'top_p': 0.95,
                                                      'max_tokens': params.max_tokens, 'seed': params.seed},
                'batch_size': len(prepared),
                'output_text': text, 'output_token_ids': list(completion.token_ids),
                'prompt_tokens': len(token_ids), 'output_tokens': len(completion.token_ids),
                'finish_reason': completion.finish_reason, 'stop_reason': completion.stop_reason,
                'request_id': output.request_id, 'timestamp': datetime.now(timezone.utc).isoformat(),
            }
            append_jsonl(log_path, record)
            stages[key, stage] = record
            records.append(record)
        return records

    run_matrix(rows, args, stages, generate_batch)
    report(args)


def write_csv(path, records):
    if not records:
        return
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def report(args):
    # 仅从落盘原文重新评分，不信任缓存分数；不加载 vLLM 或 CUDA。
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    manifest = json.loads((args.output / 'manifest.json').read_text(encoding='utf-8'))
    config = manifest['config']
    if file_hash(args.data) != config['data_sha256'] or file_hash(args.constraints) != config['constraints_sha256']:
        raise ValueError('Data or constraints differ from the run manifest')
    if file_hash(Path(__file__).with_name('constraint_checkers.py')) != config['checker_sha256']:
        raise ValueError('Checker source differs from the run manifest')
    rows = {r['qid']: r for r in read_jsonl(args.data) if r['kind'] == 'serial'}
    grouped = defaultdict(dict)
    for record in read_jsonl(args.output / 'raw.jsonl'):
        if record['run_id'] != manifest['run_id']:
            raise ValueError('Mixed run IDs in raw log')
        group = grouped[record['key']]
        if record['stage'] in group or record['stage'] not in (1, 2):
            raise ValueError('Duplicate or invalid stage')
        group[record['stage']] = record
    scored = []
    pending = 0
    expected_keys = {key_of(qid, k, c) for qid in config['selected_qids']
                     for k in config['ks'] for c in config['conditions']}
    if set(grouped) - expected_keys:
        raise ValueError('Log contains unexpected jobs')
    for key, group in grouped.items():
        if 1 not in group:
            raise ValueError('Stage two has no stage one')
        first = group[1]
        row = rows[first['qid']]
        # 用日志里记录的 active，兼容约束集变更前的历史运行。
        active = tuple(first['active'])
        needs_second = needs_fallback(first['condition'], first)
        if needs_second and 2 not in group:
            pending += 1
            continue
        if not needs_second and 2 in group:
            raise ValueError('Unexpected fallback for a response that was not truncated')
        second = group.get(2)
        if second is not None and second['assistant_prefill'] != first['output_text']:
            raise ValueError('Continuation does not preserve stage-one text')
        text = first['output_text'] + (second['output_text'] if second else '')
        last = second or first
        score = judge(text, row, active, first['condition'], last['finish_reason'])
        scored.append(dict(score, d=row['d'], kind=row['kind'], w=row['w'], W=row['W'],
                           complete_text=text, fallback_used=needs_second,
                           stage1_c1=check_constraint('C1', first['output_text'], row, active),
                           stage1_truncated=first['finish_reason'] in TRUNCATED,
                           stage2_truncated=bool(second and second['finish_reason'] in TRUNCATED),
                           stage1_tokens=first['output_tokens'],
                           stage2_tokens=second['output_tokens'] if second else 0))
    report_dir = args.output / 'report'
    report_dir.mkdir(exist_ok=True)
    with (report_dir / 'scored.jsonl').open('w', encoding='utf-8') as stream:
        for record in scored:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    summary = dict(expected=len(expected_keys), completed=len(scored), pending_fallback=pending,
                   not_started=len(expected_keys - set(grouped)),
                   complete=len(scored) == len(expected_keys), run_id=manifest['run_id'])
    (report_dir / 'coverage.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    if not scored:
        print('No completed responses to plot.')
        return
    cells = defaultdict(list)
    by_k = defaultdict(list)
    for record in scored:
        cells[record['condition'], record['d'], record['k']].append(record)
        by_k[record['condition'], record['k']].append(record)

    def rates(records):
        def group(name):
            per = [r[name]['per_cons'] for r in records]
            return (sum(all(p.values()) for p in per) / len(records),
                    sum(sum(p.values()) / r['k'] for p, r in zip(per, records)) / len(records))

        joint_all, joint_mean = group('joint')
        answer_all, answer_mean = group('answer')
        return dict(n=len(records),
                    answer_accuracy=sum(r['answer']['answer_ok'] for r in records) / len(records),
                    joint_all_rate=joint_all, joint_mean_rate=joint_mean,
                    answer_all_rate=answer_all, answer_mean_rate=answer_mean,
                    fallback_rate=sum(r['fallback_used'] for r in records) / len(records),
                    stage1_truncation_rate=sum(r['stage1_truncated'] for r in records) / len(records),
                    stage2_truncation_rate=sum(r['stage2_truncated'] for r in records) / len(records))

    write_csv(report_dir / 'metrics_d_k.csv', [dict(condition=c, d=d, k=k, **rates(rs))
                                            for (c, d, k), rs in sorted(cells.items())])
    write_csv(report_dir / 'metrics_k.csv', [dict(condition=c, k=k, **rates(rs))
                                          for (c, k), rs in sorted(by_k.items())])
    per_constraint = []
    for (c, k), records in sorted(by_k.items()):
        for cid in records[0]['active']:
            per_constraint.append(dict(
                condition=c, k=k, constraint=cid, n=len(records),
                joint_pass_rate=sum(r['joint']['per_cons'][cid] for r in records) / len(records),
                answer_pass_rate=sum(r['answer']['per_cons'][cid] for r in records) / len(records)))
    write_csv(report_dir / 'per_constraint_k.csv', per_constraint)

    def heatmap(ax, matrix, xlabels, ylabels, title):
        image = ax.imshow(np.ma.masked_invalid(matrix), vmin=0, vmax=1, cmap='viridis', aspect='auto')
        ax.set_xticks(range(len(xlabels)), xlabels)
        ax.set_yticks(range(len(ylabels)), ylabels)
        ax.set_title(title)
        for (i, j), value in np.ndenumerate(matrix):
            if np.isfinite(value):
                ax.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=6,
                        color='black' if value > 0.55 else 'white')
        return image

    conditions, depths, ks = config['conditions'], config['depths'], config['ks']

    def grid(count):
        # 按实际条件数选择最紧凑的网格，避免留空位：<=4 用 2 列，其余 3 列。
        cols = 2 if count <= 4 else 3
        rows = max(1, -(-count // cols))
        return plt.subplots(rows, cols, figsize=(6.3 * cols, 7.0 * rows),
                            constrained_layout=True, squeeze=False)

    metrics = ('answer_accuracy', 'joint_all_rate', 'joint_mean_rate',
               'answer_all_rate', 'answer_mean_rate')
    for metric in metrics:
        fig, axes = grid(len(conditions))
        for ax, c in zip(axes.flat, conditions):
            matrix = np.full((len(depths), len(ks)), np.nan)
            for i, d in enumerate(depths):
                for j, k in enumerate(ks):
                    if (c, d, k) in cells:
                        matrix[i, j] = rates(cells[c, d, k])[metric]
            image = heatmap(ax, matrix, ks, depths, c)
            ax.set_xlabel('k'); ax.set_ylabel('d')
            fig.colorbar(image, ax=ax, shrink=0.7)
        for ax in list(axes.flat)[len(conditions):]:
            ax.set_visible(False)
        fig.suptitle(f'{metric} | completed {len(scored)}/{len(expected_keys)}')
        fig.savefig(report_dir / f'{metric}_d_k.png', dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(17, 9), constrained_layout=True)
    for ax, metric in zip(axes.flat, ('joint_all_rate', 'joint_mean_rate',
                                      'answer_all_rate', 'answer_mean_rate')):
        matrix = np.full((len(conditions), len(ks)), np.nan)
        for i, c in enumerate(conditions):
            for j, k in enumerate(ks):
                if (c, k) in by_k:
                    matrix[i, j] = rates(by_k[c, k])[metric]
        image = heatmap(ax, matrix, ks, conditions, metric)
        ax.set_xlabel('k'); fig.colorbar(image, ax=ax)
    fig.suptitle('Pooled over observed depths; see coverage.json and CSV denominators')
    fig.savefig(report_dir / 'compliance_by_k.png', dpi=180)
    plt.close(fig)
    for group, label in (('joint', 'reasoning_plus_answer'), ('answer', 'answer_only')):
        fig, axes = grid(len(conditions))
        for ax, c in zip(axes.flat, conditions):
            matrix = np.full((len(EXPERIMENT_IDS), len(ks)), np.nan)
            for j, k in enumerate(ks):
                records = by_k.get((c, k), [])
                for i, cid in enumerate(EXPERIMENT_IDS):
                    if cid in records[0]['active']:
                        matrix[i, j] = sum(r[group]['per_cons'][cid] for r in records) / len(records)
            image = heatmap(ax, matrix, ks, EXPERIMENT_IDS, c)
            ax.set_xlabel('k'); fig.colorbar(image, ax=ax, shrink=0.7)
        for ax in list(axes.flat)[len(conditions):]:
            ax.set_visible(False)
        fig.suptitle(f'Individual active-constraint pass rates, {label} (inactive = blank)')
        fig.savefig(report_dir / f'per_constraint_by_k_{label}.png', dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'run', 'report'))
    parser.add_argument('--data', type=Path, default=ROOT / 'data/synthesis_math_word_dataset.jsonl')
    parser.add_argument('--constraints', type=Path, default=Path(__file__).with_name('math_word_output_constraints.jsonl'))
    parser.add_argument('--model', type=Path, default=ROOT / 'models/Qwen3-4B')
    parser.add_argument('--model-version', default='local-unverified')
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('results'))
    parser.add_argument('--depths', type=int, nargs='+', default=list(range(1, 21)))
    parser.add_argument('--ks', type=int, nargs='+', default=list(range(1, MAX_K + 1)))
    parser.add_argument('--conditions', nargs='+', choices=CONDITIONS,
                        default=list(EXPERIMENT_CONDITIONS))
    parser.add_argument('--per-depth', type=int, default=40,
                        help='每个深度抽取的题数（固定 seed 抽样，默认 40）')
    parser.add_argument('--answer-tokens', type=int, default=512,
                        help='DA 首轮上限，也是补答上限（默认 512）')
    parser.add_argument('--unlimited-tokens', type=int, default=6144)
    parser.add_argument('--max-model-len', type=int, default=8192)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.92)
    parser.add_argument('--max-num-seqs', type=int, default=8, help='vLLM 并发序列上限')
    parser.add_argument('--batch-size', type=int, help='每次 llm.generate 提交的请求数，默认等于 --max-num-seqs')
    parser.add_argument('--enforce-eager', action=argparse.BooleanOptionalAction, default=True,
                        help='默认关闭 CUDA graph / torch.compile；--no-enforce-eager 可提速但需自行验证')
    parser.add_argument('--seed', type=int, default=7404)
    args = parser.parse_args()
    if args.batch_size is None:
        args.batch_size = args.max_num_seqs
    for name, allowed in (('depths', range(1, 21)), ('ks', range(1, MAX_K + 1)), ('conditions', CONDITIONS)):
        values = getattr(args, name)
        if len(set(values)) != len(values) or any(v not in allowed for v in values):
            parser.error(f'Invalid or duplicate {name}')
    if (min(args.answer_tokens, args.unlimited_tokens, args.max_model_len) <= 0
            or not 0 < args.gpu_memory_utilization < 1
            or not 1 <= args.per_depth <= 100):
        parser.error('Invalid token, memory, or per-depth value')
    if args.max_num_seqs < 1 or not 1 <= args.batch_size <= args.max_num_seqs:
        parser.error('Require 1 <= batch_size <= max_num_seqs')
    if args.command == 'report':
        report(args)
        return
    definitions, rows = load_inputs(args)
    if args.command == 'plan':
        print(json.dumps({'serial_questions': len(rows), 'depth_counts': dict(Counter(r['d'] for r in rows)),
                          'per_depth': args.per_depth, 'ks': args.ks, 'conditions': args.conditions,
                          'matrix_responses': len(rows) * len(args.ks) * len(args.conditions),
                          'max_calls_per_response': 2, 'answer_tokens': args.answer_tokens,
                          'unlimited_tokens': args.unlimited_tokens,
                          'max_num_seqs': args.max_num_seqs, 'batch_size': args.batch_size,
                          'forced_answer_prefix': None, 'boundary_separator': '',
                          'model': str(args.model), 'output': str(args.output)}, indent=2))
        return
    run(args, definitions, rows)


if __name__ == '__main__':
    main()
