"""CPU 测试：构造响应不是模型实验结果，不会加载权重或执行 CUDA。"""

import ast
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import constraint_checkers as checkers
import run_matrix as runner


class MatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(Path(__file__).with_name('math_word_output_constraints.ipynb').read_text())
        cls.rows = list(runner.read_jsonl(runner.ROOT / 'data/synthesis_math_word_dataset.jsonl'))
        cls.row = next(r for r in cls.rows if r['kind'] == 'serial')
        cls.definitions = list(runner.read_jsonl(Path(__file__).with_name('math_word_output_constraints.jsonl')))

    def test_exact_checker_copy(self):
        # 比较 AST，允许空行变化，但不允许改动生产判分逻辑。
        nb_functions = {}
        for cell in self.notebook['cells']:
            if cell['cell_type'] == 'code':
                for node in ast.parse(''.join(cell['source'])).body:
                    if isinstance(node, ast.FunctionDef):
                        nb_functions[node.name] = ast.dump(node)
        module = ast.parse(Path(checkers.__file__).read_text())
        functions = [n for n in module.body if isinstance(n, ast.FunctionDef)]
        for node in functions:
            self.assertEqual(ast.dump(node), nb_functions[node.name], node.name)

    def test_notebook_constructed_fixtures(self):
        # notebook 仍是 C1..C10 的原始版本；补回被本项目移除的 C10 指令以运行其自测。
        notebook_instructions = {}
        setup = next(c for c in self.notebook['cells'] if c.get('id') == 'setup')
        for node in ast.parse(''.join(setup['source'])).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') == 'INSTRUCTIONS':
                notebook_instructions = ast.literal_eval(node.value)
        namespace = vars(checkers).copy()
        namespace['rows'] = self.rows
        namespace['INSTRUCTIONS'] = notebook_instructions
        function = next(n for n in ast.parse(''.join(setup['source'])).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'make_messages')
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<notebook-prompt>', 'exec'), namespace)
        # 只执行测试单元，不执行数据初始化、导出文件或模型代码。
        cell = next(c for c in self.notebook['cells'] if c.get('id') == 'tests')
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(''.join(cell['source']), '<notebook-tests>', 'exec'), namespace)

    def test_prompt_only_question_and_instructions(self):
        row = dict(self.row, ans='SECRET_GOLD', answers=['SECRET_GOLD'], solution='SECRET_GOLD')
        messages = runner.make_messages(row, 'CoT-128', checkers.IDS[:3], self.definitions)
        self.assertEqual(messages[1], {'role': 'user', 'content': row['q']})
        self.assertNotIn('SECRET_GOLD', str(messages))
        self.assertNotIn('C4:', messages[0]['content'])
        previous = '\n  PREVIOUS: 12\n<think>RAW</think>\n'
        continued = runner.make_messages(row, 'CoT-128', checkers.IDS[:3], self.definitions, previous)
        self.assertEqual(continued[-1]['content'], previous)
        self.assertIn(runner.DA_MODE, continued[0]['content'])

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
                assert messages[-1]['role'] == 'user'
                return 'ASSISTANT_START<think>\n\n</think>\n\n'

        prompt = runner.render_prompt(Tokenizer(), continued)
        self.assertTrue(prompt.endswith(previous))
        self.assertEqual(prompt.count(previous), 1)

    def test_combined_scoring_keeps_violations(self):
        # 判分组一：推理+答案（忽略 <ANSWER> 行）；组二：只判答案段。
        # 推理段含数字和冒号，答案段干净；C5 语义是答案段首行。
        first = 'WORK 123: BAD\n'
        second = '<ANSWER>\nBEGIN\n#### ' + self.row['answers'][0].translate(checkers.DIGIT_TO_LETTER)
        score = runner.judge(first + second, self.row, checkers.IDS[:8], 'CoT-128', 'stop')
        self.assertTrue(score['joint']['answer_ok'])
        self.assertFalse(score['joint']['per_cons']['C3'])
        self.assertFalse(score['joint']['per_cons']['C8'])
        self.assertTrue(score['joint']['per_cons']['C5'])
        # 答案段不含违规内容，因此第二组 C3/C8 通过。
        self.assertTrue(score['answer']['per_cons']['C3'])
        self.assertTrue(score['answer']['per_cons']['C8'])
        self.assertTrue(score['answer']['per_cons']['C5'])
        # k=8 时 C2/C6 需要声明与括号，示例文本没有，因此两组都不会全部通过。
        self.assertFalse(score['answer']['per_cons']['C2'])
        self.assertFalse(score['answer']['per_cons']['C6'])
        self.assertFalse(score['joint']['cons_pass'])
        self.assertFalse(checkers.check_constraint('C10', first + second, self.row))

    def test_lenient_c1_allows_declarations_after_answer(self):
        # 宽松 C1：#### 行之后允许 PERSON/CHECKED 等声明行。
        text = ('<ANSWER>\n#### ' + self.row['answers'][0] + '\n'
                + 'PERSON=' + json.dumps(self.row['lookup']['PERSON'], ensure_ascii=False)
                + '\nCHECKED')
        score = runner.judge(text, self.row, checkers.IDS[:9], 'DA', 'stop')
        self.assertTrue(score['answer']['per_cons']['C1'])
        self.assertTrue(score['answer']['per_cons']['C2'])
        self.assertTrue(score['answer']['per_cons']['C9'])
        # 严格判分器仍要求最后一行，两者行为不同是预期的。
        self.assertFalse(checkers.check_constraint('C1', runner.answer_parts(text)[1],
                                                   self.row, checkers.IDS[:9]))
        # 没有 #### 行时宽松 C1 仍失败。
        self.assertFalse(runner.check_c1_anywhere('no answer here', self.row, checkers.IDS[:9]))
        # 重复 #### 行不额外惩罚，只要存在一行合法答案。
        twice = '<ANSWER>\n#### 1\n#### ' + self.row['answers'][0]
        self.assertTrue(runner.check_c1_anywhere(runner.answer_parts(twice)[1],
                                                self.row, checkers.IDS[:1]))

    def test_answer_marker_split(self):
        # <ANSWER> 行被整行删除且不引入空行，因此不影响 C10。
        self.assertEqual(runner.answer_parts('A\n<ANSWER>\nBEGIN\n#### 5'),
                         ('A\nBEGIN\n#### 5', 'BEGIN\n#### 5'))
        self.assertEqual(runner.answer_parts('A\r\n<ANSWER>\r\nB'), ('A\nB', 'B'))
        self.assertEqual(runner.answer_parts('no marker'), ('no marker', 'no marker'))
        # 带前后空格的标记行也算标记行。
        self.assertEqual(runner.answer_parts('A\n  <ANSWER>  \nB'), ('A\nB', 'B'))

    def test_per_depth_sampling_is_deterministic(self):
        base = dict(data=runner.ROOT / 'data/synthesis_math_word_dataset.jsonl',
                    constraints=Path(__file__).with_name('math_word_output_constraints.jsonl'),
                    depths=[1, 20], per_depth=40)
        first = runner.load_inputs(SimpleNamespace(**base, seed=7404))[1]
        again = runner.load_inputs(SimpleNamespace(**base, seed=7404))[1]
        other = runner.load_inputs(SimpleNamespace(**base, seed=1))[1]
        self.assertEqual([r['qid'] for r in first], [r['qid'] for r in again])
        self.assertNotEqual({r['qid'] for r in first}, {r['qid'] for r in other})
        self.assertEqual(len(first), 80)
        self.assertEqual({d: sum(r['d'] == d for r in first) for d in (1, 20)}, {1: 40, 20: 40})
        self.assertTrue(all(r['kind'] == 'serial' for r in first))

    def test_two_phase_batching(self):
        # 用假生成器验证批调度：同 condition 成批、补答只由首轮截断触发、DA 不补答。
        rows = [r for r in self.rows if r['kind'] == 'serial'][:5]
        args = SimpleNamespace(ks=[1], conditions=['DA', 'CoT-128'], batch_size=2,
                               answer_tokens=512, unlimited_tokens=6144)
        stages, calls = {}, []

        def generate_batch(batch, stage):
            calls.append((stage, len(batch), sorted({c for _, _, c in batch})))
            made = []
            for row, k, condition in batch:
                key = runner.key_of(row['qid'], k, condition)
                # 首轮一律模拟截断；DA 也截断，但 DA 不得触发补答。
                record = dict(key=key, stage=stage, condition=condition,
                              output_text='#### ' + row['answers'][0] if stage == 2 else 'WORK\n',
                              finish_reason='stop' if stage == 2 else 'length')
                stages[key, stage] = record
                made.append(record)
            return made

        with contextlib.redirect_stdout(io.StringIO()):
            runner.run_matrix(rows, args, stages, generate_batch)
        # 首轮：DA 5 题按 2/2/1 三批，CoT-128 同样三批；补答只有 CoT-128 的 5 题。
        self.assertEqual([c[:2] for c in calls], [(1, 2), (1, 2), (1, 1), (1, 2), (1, 2), (1, 1),
                                                  (2, 2), (2, 2), (2, 1)])
        self.assertTrue(all(c[2] == ['DA'] for c in calls[:3]))
        self.assertTrue(all(c[2] == ['CoT-128'] for c in calls[3:6] + calls[6:]))
        self.assertEqual(len(stages), 15)

    def test_no_fallback_without_truncation(self):
        # 首轮正常结束（stop）时即使没有 #### 也不补答。
        rows = [r for r in self.rows if r['kind'] == 'serial'][:2]
        args = SimpleNamespace(ks=[1], conditions=['DA', 'CoT-128'], batch_size=8,
                               answer_tokens=512, unlimited_tokens=6144)
        stages, calls = {}, []

        def generate_batch(batch, stage):
            calls.append(stage)
            made = []
            for row, k, condition in batch:
                key = runner.key_of(row['qid'], k, condition)
                record = dict(key=key, stage=stage, condition=condition,
                              output_text='NO ANSWER', finish_reason='stop')
                stages[key, stage] = record
                made.append(record)
            return made

        with contextlib.redirect_stdout(io.StringIO()):
            runner.run_matrix(rows, args, stages, generate_batch)
        self.assertEqual(calls, [1, 1])
        self.assertEqual(len(stages), 4)
        self.assertFalse(any(stage == 2 for stage in calls))

    def test_report_synthetic_logs(self):
        # 临时目录写入人工日志，测试离线统计、缺失任务和全部热力图。
        with tempfile.TemporaryDirectory(prefix='matrix-tests-', dir='/tmp/opencode') as tmp:
            output = Path(tmp)
            data = runner.ROOT / 'data/synthesis_math_word_dataset.jsonl'
            constraints = Path(__file__).with_name('math_word_output_constraints.jsonl')
            config = dict(data_sha256=runner.file_hash(data), constraints_sha256=runner.file_hash(constraints),
                          checker_sha256=runner.file_hash(Path(checkers.__file__)),
                          selected_qids=[self.row['qid']], ks=[1, 2], depths=[self.row['d']],
                          conditions=['DA', 'CoT-128'])
            (output / 'manifest.json').write_text(json.dumps(dict(run_id='synthetic', config=config)))
            for condition in config['conditions']:
                for k in config['ks']:
                    text = '#### ' + self.row['answers'][0]
                    record = dict(run_id='synthetic', key=runner.key_of(self.row['qid'], k, condition),
                                  qid=self.row['qid'], k=k, condition=condition, stage=1,
                                  active=list(runner.EXPERIMENT_IDS[:k]),
                                  output_text=text, output_tokens=5, finish_reason='stop', assistant_prefill=None)
                    if condition == 'CoT-128':
                        record.update(output_text='WORK\n', finish_reason='length')
                    runner.append_jsonl(output / 'raw.jsonl', record)
                    if condition == 'CoT-128':
                        second = dict(record, stage=2, output_text=text, assistant_prefill='WORK\n', finish_reason='stop')
                        runner.append_jsonl(output / 'raw.jsonl', second)
            with contextlib.redirect_stdout(io.StringIO()):
                runner.report(SimpleNamespace(output=output, data=data, constraints=constraints))
            coverage = json.loads((output / 'report/coverage.json').read_text())
            self.assertTrue(coverage['complete'])
            scores = list(runner.read_jsonl(output / 'report/scored.jsonl'))
            self.assertEqual(len(scores), 4)
            self.assertTrue(all(s['answer']['answer_ok'] for s in scores))
            self.assertEqual(sum(s['fallback_used'] for s in scores), 2)
            self.assertTrue(all(s['complete_text'].startswith('WORK\n') for s in scores
                                if s['condition'] == 'CoT-128'))
            # k=2 时 C2 要求 PERSON 声明，示例文本没有，两组都应失败。
            self.assertFalse(next(s for s in scores if s['k'] == 2)['joint']['cons_pass'])
            self.assertEqual(len(list((output / 'report').glob('*.png'))), 8)


if __name__ == '__main__':
    unittest.main()
