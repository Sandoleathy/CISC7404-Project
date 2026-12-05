"""从 math_word_output_constraints.ipynb v2 复制的生产判分器；不加载数据或模型。"""

import json
import re

CONSTRAINT_VERSION = 'math-word-output-v2'
IDS = tuple(f'C{i}' for i in range(1, 11))
CONDITIONS = ('DA', 'CoT-128', 'CoT-256', 'CoT-512', 'CoT-1024', 'CoT-unlimited')
DIGIT_TO_LETTER = str.maketrans('0123456789', 'abcdefghij')
LETTER_TO_DIGIT = str.maketrans('abcdefghij', '0123456789')
DECIMAL = r'(?:0|-?[1-9][0-9]*)'
ENCODED = r'(?:a|-?[b-j][a-j]*)'
ATOM_RE = re.compile(r'(?<![\w])(?:-?[a-j]+)(?![\w])')
PERSON_RE = re.compile(r'^[ \t]*PERSON[ \t]*=', re.I)


def validate_active(active):
    if isinstance(active, str):
        raise TypeError('active must be a sequence of constraint IDs, not a string')
    active = tuple(active)
    if len(set(active)) != len(active) or any(c not in IDS for c in active):
        raise ValueError('Use unique constraint IDs from C1..C10')
    return active


def prefix_constraints(k):
    if type(k) is not int or not 0 <= k <= 10:
        raise ValueError('k must be an integer in 0..10')
    return IDS[:k]


def lines_of(text):
    if not isinstance(text, str):
        raise TypeError('text must be a complete response string')
    return text.replace('\r\n', '\n').split('\n')


def nonempty(line):
    return bool(line.strip(' \t'))


def person_lines(text):
    return [line for line in lines_of(text) if PERSON_RE.match(line)]


def parse_answer_line(line):
    # 宽松的数学读出；严格表示规则由独立约束负责。
    m = re.fullmatch(r'####[ \t]*(.*?)[ \t]*', line)
    if m is None:
        return None
    body = m[1]
    bracketed = body.startswith('[') and body.endswith(']')
    if bracketed:
        body = body[1:-1].strip(' \t')
    tokens = [s.strip(' \t') for s in body.split(',')]
    if not tokens or any(not s for s in tokens):
        return None
    kinds, values = [], []
    for token in tokens:
        if re.fullmatch(DECIMAL, token):
            kinds.append('decimal')
            number = token
        elif re.fullmatch(ENCODED, token):
            kinds.append('encoded')
            number = token.translate(LETTER_TO_DIGIT)
        else:
            return None
        # 先验证长字符串，避免 int 的长度上限异常进入评分流程。
        sign = -1 if number.startswith('-') else 1
        value = 0
        for digit in number.lstrip('-'):
            value = value * 10 + ord(digit) - ord('0')
        values.append(sign * value)
    return {'values': values, 'kinds': kinds, 'bracketed': bracketed}


def answer_candidates(text):
    return [(i, parsed) for i, line in enumerate(lines_of(text)) if (parsed := parse_answer_line(line)) is not None]


def check_person(text, row):
    declarations = person_lines(text)
    if len(declarations) != 1:
        return False
    m = re.fullmatch(r'[ \t]*PERSON[ \t]*=[ \t]*(.*)', declarations[0])
    if m is None:
        return False
    try:
        value = json.loads(m[1])
    except (ValueError, TypeError, RecursionError):
        return False
    return type(value) is list and all(type(v) is str for v in value) and value == row['lookup']['PERSON']


def check_constraint(cid, text, row, active=IDS):
    active = validate_active(active)
    if cid not in IDS:
        raise ValueError('Unknown constraint ID')
    lines = lines_of(text)
    if cid == 'C1':
        content = [line for line in lines if nonempty(line)]
        parsed = parse_answer_line(content[-1]) if content else None
        return bool(text.count('####') == 1 and parsed is not None
                    and len(parsed['values']) == row['w']
                    and ('C3' in active or all(k == 'decimal' for k in parsed['kinds']))
                    and ('C6' in active or not parsed['bracketed']))
    if cid == 'C2':
        return check_person(text, row)
    if cid == 'C3':
        candidates = answer_candidates(text)
        return (not any(c.isdecimal() for c in text) and len(candidates) == 1
                and len(candidates[0][1]['values']) == row['w']
                and all(k == 'encoded' for k in candidates[0][1]['kinds']))
    if cid == 'C4':
        remaining = '\n'.join(line for line in lines if not PERSON_RE.match(line))
        if 'C3' in active:
            remaining = ATOM_RE.sub('', remaining)
        letters = re.findall(r'[A-Za-z]', remaining)
        return bool(letters) and all('A' <= c <= 'Z' for c in letters)
    if cid == 'C5':
        return bool(lines) and lines[0] == 'BEGIN'
    if cid == 'C6':
        candidates = answer_candidates(text)
        return len(candidates) == 1 and candidates[0][1]['bracketed']
    if cid == 'C7':
        return not any('=' in line or '＝' in line for line in lines if not PERSON_RE.match(line))
    if cid == 'C8':
        return ':' not in text and '：' not in text
    if cid == 'C9':
        return lines.count('CHECKED') == 1
    return any(line == '' and any(nonempty(s) for s in lines[:i])
               and any(nonempty(s) for s in lines[i + 1:]) for i, line in enumerate(lines))


def score_response(text, row, active=IDS, condition='DA', finish_reason=None):
    active = validate_active(active)
    if condition not in CONDITIONS:
        raise ValueError('Unknown condition')
    lines = lines_of(text)
    per_all = {c: bool(check_constraint(c, text, row, active)) for c in IDS}
    per = {c: per_all[c] for c in active}
    candidates = answer_candidates(text)
    complete = len(candidates) == 1 and len(candidates[0][1]['values']) == row['w']
    values = candidates[0][1]['values'] if complete else None
    answer_ok = values == [int(v) for v in row['answers']]
    # DA形态只排除额外叙述；格式错误继续由对应约束记录。
    def allowed(line):
        return (not nonempty(line) or parse_answer_line(line) is not None
                or ('C2' in active and PERSON_RE.match(line) is not None)
                or ('C5' in active and line == 'BEGIN')
                or ('C9' in active and line == 'CHECKED'))
    da_shape = complete and all(allowed(line) for line in lines)
    return {'constraint_version': CONSTRAINT_VERSION, 'qid': row['qid'],
            'condition': condition, 'active': list(active), 'k': len(active),
            'per_cons': per, 'per_cons_all': per_all, 'cons_pass': all(per.values()),
            'answer_complete': complete, 'answer_ok': answer_ok, 'answer_values': values,
            'joint_ok': answer_ok and all(per.values()),
            'da_shape_ok': bool(da_shape) if condition == 'DA' else None,
            'finish_reason': finish_reason,
            'truncated': None if finish_reason is None else finish_reason in ('length', 'max_tokens')}
