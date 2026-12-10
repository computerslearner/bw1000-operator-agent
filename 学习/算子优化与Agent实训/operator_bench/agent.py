"""第 7 课：模型选择 block，工具给出真实结果。grid/replay 明确不属于模型决策。"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import urllib.error
from .search import best_report

ALLOWED_BLOCKS = [64, 128, 256, 512]
MATMUL_CONFIGS = [{'tile': tile, 'block': block}
                  for block in ALLOWED_BLOCKS for tile in (8, 16, 32)
                  if block <= tile * tile]
AGENT_TASKS = ['relu', 'reduce_sum', 'reduce_sum_warp', 'add_relu',
               'softmax', 'softmax_warp', 'rmsnorm', 'rmsnorm_warp',
               'matmul', 'matmul_tiled']


def validate_decision(value, task='relu'):
    if not isinstance(value, dict) or type(value.get('block')) is not int or value['block'] not in ALLOWED_BLOCKS:
        raise ValueError('模型必须返回允许的 block 和 reason；不能执行任意命令')
    decision = {'block': value['block'], 'reason': str(value.get('reason', ''))[:1000]}
    if task == 'matmul_tiled':
        tile = value.get('tile')
        if type(tile) is not int or {'tile': tile, 'block': value['block']} not in MATMUL_CONFIGS:
            raise ValueError('tile/block 不在允许的联合候选列表中')
        decision['tile'] = tile
    return decision


def _json_content(content):
    """读取模型的 JSON 文本，也接受模型包裹的 markdown code fence。"""
    if not isinstance(content, str) or not content.strip():
        raise ValueError('模型没有返回 JSON 文本，检查输出 token 上限和 finish_reason')
    content = content.strip()
    if content.startswith('```'):
        lines = content.splitlines()
        if lines and lines[0].startswith('```'):
            lines = lines[1:]
        if lines and lines[-1].strip() == '```':
            lines = lines[:-1]
        content = '\n'.join(lines).strip()
    return json.loads(content)


def ask_model(history, task, n, shape=None, timing_metric='wall'):
    prompt = {'task': task, 'n': n, 'shape': shape or {}, 'allowed_blocks': ALLOWED_BLOCKS,
              'timing_metric': timing_metric,
              'history': [{k: r.get(k) for k in ('tile', 'block', 'status', 'correct', 'latency_ms', 'error')} for r in history]}
    schema = {
        'type': 'object',
        'properties': {
            'block': {'type': 'integer', 'enum': ALLOWED_BLOCKS},
            'reason': {'type': 'string'},
        },
        'required': ['block', 'reason'],
        'additionalProperties': False,
    }
    instruction = 'You optimize a CUDA kernel. Return JSON with block and a short reason. Try an untested allowed block. Correctness and times come only from tools. Do not invent measurements.'
    if task == 'matmul_tiled':
        prompt['allowed_configs'] = MATMUL_CONFIGS
        prompt['kernel'] = ('Each block covers a square tile. Threads cooperatively load FP16 inputs '
                            'into FP32 shared memory and accumulate FP32 outputs in registers. '
                            'Outputs per thread = tile*tile/block. Grid = ceil(N/tile)*ceil(M/tile). '
                            'Two block barriers per K tile. Current-stream PyTorch extension.')
        schema['properties']['tile'] = {'type': 'integer', 'enum': [8, 16, 32]}
        schema['required'].append('tile')
        instruction = ('Choose an untested allowed tile/block pair to minimize measured latency_ms. '
                       'Return JSON with tile, block and a short reason. Read shape, kernel details '
                       'and measured history. Correctness and times come only from tools. '
                       'Do not invent measurements. Keep the reason within 25 words.')
    return request_decision(prompt, instruction, schema, lambda value: validate_decision(value, task),
                            completion_tokens=2048 if task == 'matmul_tiled' else 96)


def request_decision(prompt, instruction, schema, validator, *, completion_tokens=2048):
    """Shared transport; task adapters own their prompts, schemas and validation."""
    config_path = Path(os.environ.get('OPLAB_MODEL_CONFIG',
                       Path(__file__).resolve().parents[1] / 'configs/model.json'))
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    provider = os.environ.get('OPLAB_MODEL_PROVIDER', config.get('provider', 'qwen3_raw'))
    if provider not in ('qwen3_raw', 'ollama_chat', 'openai_chat', 'openai_compatible'):
        raise ValueError('provider 只能是 qwen3_raw、ollama_chat、openai_chat 或 openai_compatible')
    endpoint = 'generate' if provider == 'qwen3_raw' else 'chat'
    default_url = 'https://api.openai.com/v1/chat/completions' if provider in ('openai_chat', 'openai_compatible') else 'http://127.0.0.1:11434/api/' + endpoint
    url = os.environ.get('OPLAB_MODEL_URL', config.get('url', default_url))
    model = os.environ.get('OPLAB_MODEL', config.get('model', 'qwen3:30b'))
    if provider == 'openai_compatible':
        # This service accepts plain Chat JSON, with the schema in the prompt.
        # Validation below remains mandatory even without server-side grammar.
        prompt = dict(prompt, response_schema=schema)
        instruction += ' Return only the JSON object matching response_schema; no prose or thinking.'
    body = {'model': model, 'stream': False, 'format': schema,
            'options': {'temperature': 0, 'num_ctx': 2048, 'num_predict': 96},
            'messages': [{'role': 'system', 'content': instruction},
                         {'role': 'user', 'content': json.dumps(prompt)}]}
    if provider == 'qwen3_raw':
        # 既有服务模板总追加 <think>，与 JSON grammar 冲突；仅在请求中关闭思考段。
        body.pop('messages')
        body.update(raw=True, prompt='<|im_start|>system\n' + instruction + '<|im_end|>\n'
                    '<|im_start|>user\n' + json.dumps(prompt) + '<|im_end|>\n'
                    '<|im_start|>assistant\n<think>\n\n</think>\n\n')
    elif provider == 'ollama_chat':
        body['think'] = False
    elif provider == 'openai_chat':
        # OpenAI 与多数兼容服务使用 response_format，密钥只来自进程环境。
        body.pop('format')
        body.pop('options')
        body['max_completion_tokens'] = completion_tokens
        body['response_format'] = {
            'type': 'json_schema',
            'json_schema': {'name': 'block_decision', 'strict': True, 'schema': schema},
        }
    else:
        body.pop('format')
        body.pop('options')
        body['max_tokens'] = config.get('max_tokens', 1024)
        body['temperature'] = config.get('temperature', 0.7)
        body['chat_template_kwargs'] = config.get('chat_template_kwargs', {'enable_thinking': False})
    headers = {'Content-Type': 'application/json'}
    # An unauthenticated compatible endpoint must not receive unrelated ambient keys.
    if provider == 'openai_chat' or (provider == 'openai_compatible' and config.get('auth_required', False)):
        api_key = os.environ.get('OPLAB_MODEL_API_KEY') or os.environ.get('OPENAI_API_KEY')
        if not api_key:
            raise ValueError('此模型配置需要 OPLAB_MODEL_API_KEY 或 OPENAI_API_KEY')
        headers['Authorization'] = 'Bearer ' + api_key
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    record = {'provider': provider, 'model': model, 'url': url, 'request': body,
              'recorded_at': datetime.now(timezone.utc).isoformat()}
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            response_text = response.read().decode('utf-8')
            record['http_status'] = getattr(response, 'status', None)
    except urllib.error.HTTPError as error:
        details = error.read().decode('utf-8', errors='replace')
        record.update(http_status=error.code, response_text=details[:4000])
        failure = RuntimeError(f'model HTTP {error.code}: {details[:4000]}')
        failure.model_record = record
        raise failure from error
    except (urllib.error.URLError, OSError) as error:
        error.model_record = record
        raise
    finally:
        record['request_seconds'] = time.perf_counter() - started
    try:
        raw = json.loads(response_text)
        record['response'] = raw
        record['reported_model'] = raw.get('model')
        if provider == 'qwen3_raw':
            content = raw['response']
        elif provider == 'ollama_chat':
            content = raw['message']['content']
        else:
            choice = raw['choices'][0]
            if choice.get('finish_reason') not in (None, 'stop'):
                raise ValueError('模型回复未正常结束：finish_reason=' + str(choice['finish_reason']))
            content = choice['message']['content']
        decision = validator(_json_content(content))
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        if 'response' not in record:
            record['response_text'] = response_text[:4000]
        failure = ValueError('模型决策解析失败：' + str(error))
        failure.model_record = record
        raise failure from error
    return decision, record


def check_model(output, task='relu', n=1003, shape=None, timing_metric='wall'):
    """One real model request, no GPU tools or invented performance feedback."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the observation path before sending a request; never overwrite a prior call.
    with output.open('x', encoding='utf-8') as handle:
        result = dict(mode='model-check', task=task, n=n, shape=shape or {},
                      performance_evaluated=False, model_call_count=0,
                      scope='model adapter and whitelisted decision only; not a budget optimization run',
                      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        try:
            decision, record = ask_model([], task, n, shape, timing_metric)
            result.update(status='ok', decision=decision, model_record=record)
        except Exception as error:
            result.update(status='error', error=str(error), model_record=getattr(error, 'model_record', {}))
        result['model_call_count'] = int('request_seconds' in result['model_record'])
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    return result


def evaluate_tool(block, task, n, target, output, m=128, k=256, out_n=128,
                  tile=0, timing_metric='wall'):
    # 每次在子进程编译/检查/计时；只传固定白名单参数。
    command = [sys.executable, '-m', 'operator_bench.benchmark', '--task', task,
               '--block', str(block), '--n', str(n), '--target', target, '--output', str(output)]
    if task in ('matmul', 'matmul_tiled'):
        command.extend(['--m', str(m), '--k', str(k), '--out-n', str(out_n)])
    command.extend(['--timing-metric', timing_metric])
    if task == 'matmul_tiled':
        command.extend(['--tile', str(tile)])
    if os.name == 'posix' and task in ('matmul', 'matmul_tiled'):
        # 多个模式同时运行时，将本项目的 MatMul 测速串行执行。
        lock = Path(__file__).resolve().parents[1] / 'temp/matmul-benchmark.lock'
        lock.parent.mkdir(parents=True, exist_ok=True)
        command = ['flock', '-w', '180', str(lock), *command]
    try:
        process = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', timeout=180)
        output.with_suffix('.log').write_text(process.stdout + process.stderr, encoding='utf-8')
        if output.exists():
            report = json.loads(output.read_text(encoding='utf-8'))
        else:
            report = {'status': 'error', 'correct': False, 'error': (process.stdout + process.stderr)[-4000:]}
        report['exit_code'] = process.returncode
        if process.returncode != 0:
            report.update(status='error', correct=False)
        return report
    except subprocess.TimeoutExpired:
        return {'status': 'timeout', 'correct': False, 'error': '工具超过 180 秒'}


def run(args):
    if args.budget < 1:
        raise ValueError('budget 必须大于零')
    tiled = args.task == 'matmul_tiled'
    timing_metric = getattr(args, 'timing_metric', 'wall')
    shape = {'m': getattr(args, 'm', 128), 'k': getattr(args, 'k', 256),
             'out_n': getattr(args, 'out_n', 128)} if args.task in ('matmul', 'matmul_tiled') else {'n': args.n}
    if any(type(value) is not int or value < 1 for value in shape.values()):
        raise ValueError('输入维度必须为正整数')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # 原始工具记录每次使用独立目录，不能读到上次残留的结果。
    work = output.parent / (output.stem + '-' + str(time.time_ns()))
    work.mkdir()
    reports, messages = [], []
    result = {'mode': args.mode, 'model_decisions': args.mode == 'live',
              'reports': reports, 'best': None, 'model_messages': messages,
              'target': args.target, 'budget': args.budget,
              'task': args.task, 'shape': shape, 'input_seed': 17,
              'timing_metric': timing_metric,
              'allowed_configs': MATMUL_CONFIGS if tiled else [{'block': b} for b in ALLOWED_BLOCKS],
              'scope': '模型选择已实现的 tile/block 参数，由真实工具完成正确性和计时'}

    def save():
        result['reports'] = reports
        result['best'] = best_report(reports)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')

    if args.mode == 'replay':
        if not args.input:
            raise ValueError('replay 必须提供 --input，使用已有真实实验报告')
        source = json.loads(Path(args.input).read_text(encoding='utf-8'))
        if tiled and any(source.get(key) != result[key]
                         for key in ('task', 'target', 'shape', 'timing_metric', 'input_seed', 'allowed_configs')):
            raise ValueError('replay 的任务、形状、种子、候选空间或计时指标与源轨迹不一致')
        reports = source['reports'][:args.budget]
        result['replay_source'] = str(Path(args.input))
        result['model_messages'] = []
    else:
        for i in range(args.budget):
            if tiled and len({(r.get('tile'), r.get('block')) for r in reports
                              if 'tile' in r}) >= len(MATMUL_CONFIGS):
                break
            started = time.perf_counter()
            decision = {}
            try:
                if args.mode == 'live':
                    decision, raw = ask_model(reports, args.task, args.n, shape,
                                              timing_metric=timing_metric)
                    messages.append(raw)
                elif args.mode == 'student':
                    policy = importlib.import_module('exercises.agent')
                    choose = policy.decide_matmul if tiled else policy.decide
                    decision = choose(reports, args.budget - i)
                    if decision is None:
                        break
                    decision = validate_decision(decision, args.task)
                else:
                    candidate = MATMUL_CONFIGS[i] if tiled else {'block': ALLOWED_BLOCKS[i % len(ALLOWED_BLOCKS)]}
                    decision = dict(candidate, reason='固定顺序网格搜索')
                if tiled and any((r.get('tile'), r.get('block')) == (decision['tile'], decision['block'])
                                 for r in reports):
                    raise ValueError('重复 tile/block 候选，请根据历史选择尚未测试的组合')
                report = evaluate_tool(
                    decision['block'], args.task, args.n, args.target, work / f'{i:02d}.json',
                    m=getattr(args, 'm', 128), k=getattr(args, 'k', 256),
                    out_n=getattr(args, 'out_n', 128), tile=decision.get('tile', 0),
                    timing_metric=timing_metric)
                report.update(decision)
            except Exception as error:
                if hasattr(error, 'model_record'):
                    messages.append(error.model_record)
                report = dict(status='error', correct=False, error=str(error), **decision)
            report['attempt_seconds'] = time.perf_counter() - started
            reports.append(report)
            save()
            print(json.dumps({'attempt': i + 1, 'status': report['status'], 'tile': report.get('tile'), 'block': report.get('block'),
                              'latency_ms': report.get('latency_ms')}, ensure_ascii=False), flush=True)
    save()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['live', 'grid', 'replay', 'student', 'model-check'], default='live')
    parser.add_argument('--budget', type=int, default=3)
    parser.add_argument('--task', choices=AGENT_TASKS, default='relu')
    parser.add_argument('--n', type=int, default=1048576)
    parser.add_argument('--m', type=int, default=128)
    parser.add_argument('--k', type=int, default=256)
    parser.add_argument('--out-n', type=int, default=128)
    parser.add_argument('--timing-metric', choices=['wall', 'event'], default='wall')
    parser.add_argument('--target', choices=['solutions', 'exercises'], default='exercises')
    parser.add_argument('--output', required=True)
    parser.add_argument('--input')
    args = parser.parse_args()
    if args.mode == 'model-check':
        shape = dict(m=args.m, k=args.k, out_n=args.out_n) if args.task in ('matmul', 'matmul_tiled') else None
        result = check_model(args.output, args.task, args.n, shape, args.timing_metric)
        print(json.dumps({k: result[k] for k in ('status', 'decision', 'error') if k in result}, ensure_ascii=False))
        raise SystemExit(0 if result['status'] == 'ok' else 1)
    result = run(args)
    if result['best'] is None:
        raise SystemExit('没有正确且计时有效的候选；完整轨迹已保存')


if __name__ == '__main__':
    main()
