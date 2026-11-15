"""第 7 课：模型选择 block，工具给出真实结果。grid/replay 明确不属于模型决策。"""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
from .search import best_report

ALLOWED_BLOCKS = [64, 128, 256, 512]


def validate_decision(value):
    if not isinstance(value, dict) or type(value.get('block')) is not int or value['block'] not in ALLOWED_BLOCKS:
        raise ValueError('模型必须返回允许的 block 和 reason；不能执行任意命令')
    return {'block': value['block'], 'reason': str(value.get('reason', ''))[:1000]}


def ask_model(history, task, n):
    config_path = Path(__file__).resolve().parents[1] / 'configs/model.json'
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    provider = os.environ.get('OPLAB_MODEL_PROVIDER', config.get('provider', 'qwen3_raw'))
    if provider not in ('qwen3_raw', 'ollama_chat'):
        raise ValueError('provider 只能是 qwen3_raw 或 ollama_chat')
    endpoint = 'generate' if provider == 'qwen3_raw' else 'chat'
    url = os.environ.get('OPLAB_MODEL_URL', config.get('url', 'http://127.0.0.1:11434/api/' + endpoint))
    model = os.environ.get('OPLAB_MODEL', config.get('model', 'qwen3:30b'))
    prompt = {'task': task, 'n': n, 'allowed_blocks': ALLOWED_BLOCKS,
              'history': [{k: r.get(k) for k in ('block', 'status', 'correct', 'latency_ms', 'error')} for r in history]}
    schema = {'type': 'object', 'properties': {'block': {'type': 'integer', 'enum': ALLOWED_BLOCKS},
                                             'reason': {'type': 'string'}}, 'required': ['block', 'reason']}
    instruction = 'You optimize a CUDA kernel. Return JSON with block and a short reason. Try an untested allowed block. Correctness and times come only from tools. Do not invent measurements.'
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
    else:
        body['think'] = False
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=180) as response:
        raw = json.load(response)
    content = raw['response'] if provider == 'qwen3_raw' else raw['message']['content']
    decision = validate_decision(json.loads(content))
    return decision, {'provider': provider, 'model': model, 'url': url, 'request': body, 'response': raw}


def evaluate_tool(block, task, n, target, output):
    # 每次在子进程编译/检查/计时；只传固定白名单参数。
    command = [sys.executable, '-m', 'operator_bench.benchmark', '--task', task,
               '--block', str(block), '--n', str(n), '--target', target, '--output', str(output)]
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=180)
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
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # 原始工具记录每次使用独立目录，不能读到上次残留的结果。
    work = output.parent / (output.stem + '-' + str(time.time_ns()))
    work.mkdir()
    reports, messages = [], []
    result = {'mode': args.mode, 'model_decisions': args.mode == 'live',
              'reports': reports, 'best': None, 'model_messages': messages,
              'target': args.target, 'budget': args.budget,
              'scope': '只搜索已审阅内核的 block，未实现任意 CUDA 代码自动执行'}

    def save():
        result['reports'] = reports
        result['best'] = best_report(reports)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')

    if args.mode == 'replay':
        if not args.input:
            raise ValueError('replay 必须提供 --input，使用已有真实实验报告')
        reports = json.loads(Path(args.input).read_text(encoding='utf-8'))['reports'][:args.budget]
    else:
        for i in range(args.budget):
            started = time.perf_counter()
            try:
                if args.mode == 'live':
                    decision, raw = ask_model(reports, args.task, args.n)
                    messages.append(raw)
                elif args.mode == 'student':
                    decision = importlib.import_module('exercises.agent').decide(reports, args.budget - i)
                    if decision is None:
                        break
                    decision = validate_decision(decision)
                else:
                    decision = {'block': ALLOWED_BLOCKS[i % len(ALLOWED_BLOCKS)], 'reason': '固定顺序基线，非模型决策'}
                report = evaluate_tool(decision['block'], args.task, args.n, args.target, work / f'{i:02d}.json')
                report.update(decision)
            except Exception as error:
                report = {'status': 'error', 'correct': False, 'error': str(error)}
            report['attempt_seconds'] = time.perf_counter() - started
            reports.append(report)
            save()
            print(json.dumps({'attempt': i + 1, 'status': report['status'], 'block': report.get('block'),
                              'latency_ms': report.get('latency_ms')}, ensure_ascii=False), flush=True)
    save()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['live', 'grid', 'replay', 'student'], default='live')
    parser.add_argument('--budget', type=int, default=3)
    parser.add_argument('--task', choices=['relu', 'reduce_sum', 'add_relu'], default='relu')
    parser.add_argument('--n', type=int, default=1048576)
    parser.add_argument('--target', choices=['solutions', 'exercises'], default='exercises')
    parser.add_argument('--output', required=True)
    parser.add_argument('--input')
    result = run(parser.parse_args())
    if result['best'] is None:
        raise SystemExit('没有正确且计时有效的候选；完整轨迹已保存')


if __name__ == '__main__':
    main()
