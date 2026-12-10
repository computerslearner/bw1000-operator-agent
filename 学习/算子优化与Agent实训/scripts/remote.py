"""WSL 内通过 Windows 已有 SSH 配置同步、运行和取回；不保存密码或复制私钥。"""
import argparse
import io
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = {'host': '172.18.144.20', 'root': '/mnt/ai4s/zhouhaojie/hanlingkang/operator-agent-study'}
SSH = shutil.which('ssh.exe') or shutil.which('ssh')


def remote(config, command, **kwargs):
    if not SSH:
        raise RuntimeError('未找到 ssh.exe 或 ssh；请在已配置 SSH 的环境运行')
    batch_mode = 'yes' if config.get('batch_mode', True) else 'no'
    timeout = int(config.get('connect_timeout', 10))
    if timeout < 1:
        raise ValueError('connect_timeout 必须大于零')
    return subprocess.run([SSH, '-o', 'BatchMode=' + batch_mode, '-o', 'ConnectTimeout=' + str(timeout),
                           config['host'], command], check=True, **kwargs)


def pack():
    content = io.BytesIO()
    with tarfile.open(fileobj=content, mode='w:gz') as tf:
        for path in sorted(ROOT.iterdir()):
            if path.name in {'.git', '.venv', 'temp', 'results', '__pycache__', '.env', '.course-deploy.json'}:
                continue
            def filter_member(member):
                if (any(part in {'.git', '.venv', '__pycache__', '.env'} for part in Path(member.name).parts)
                        or Path(member.name).name in {'remote.json', 'model.json', 'gpu.env'} or member.issym() or member.islnk()):
                    return None
                return member
            tf.add(path, arcname=path.name, filter=filter_member)
        if (ROOT / 'results/README.md').exists():
            tf.add(ROOT / 'results/README.md', arcname='results/README.md')
    return content.getvalue()


def restore_results(content, root):
    root = root.resolve()
    boundary = root / 'results'
    if boundary.is_symlink():
        raise ValueError('results 不能是符号链接')
    with tarfile.open(fileobj=io.BytesIO(content), mode='r:gz') as tf:
        members = tf.getmembers()
        for member in members:
            relative = Path(member.name)
            destination = root / relative
            if (relative.is_absolute() or '..' in relative.parts or
                    not relative.parts or relative.parts[0] != 'results' or
                    not destination.resolve().is_relative_to(boundary) or
                    destination.is_symlink() or not (member.isdir() or member.isfile())):
                raise ValueError('结果归档不允许越界路径、链接或特殊文件：' + member.name)
        for member in members:
            destination = root / member.name
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                data = tf.extractfile(member).read()
                # 这是课程索引，pull 只带回实验；服务器上的原文件仍保留。
                if member.name == 'results/README.md' and destination.exists():
                    continue
                if destination.exists() and destination.read_bytes() != data:
                    history = root / 'temp' / 'pull-history' / str(time.time_ns()) / member.name
                    if not history.resolve().is_relative_to(root):
                        raise ValueError('结果历史目录不能指向课程之外')
                    history.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(destination, history)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['push', 'run', 'pull'])
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    config_path = ROOT / 'configs/remote.json'
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else DEFAULT
    if not config['root'].startswith('/') or any(c in config['host'] for c in '\r\n') or config['host'].startswith('-'):
        raise ValueError('非法远程配置')
    quoted_root = shlex.quote(config['root'])
    if args.action == 'push':
        # SSH 接收字节流，不依赖 WSL 中另配密钥；先为远程练习建立可恢复副本。
        stamp = str(time.time_ns())
        command = (f'set -eu; mkdir -p {quoted_root}/temp; '
                   f'if test -d {quoted_root}/exercises; then tar -czf {quoted_root}/temp/exercises-before-{stamp}.tar.gz '
                   f'-C {quoted_root} exercises; fi; tar -xzf - -C {quoted_root}')
        remote(config, command, input=pack())
        print('源码已同步，远程原练习已在 temp 中备份；远程 .venv、results、编译缓存保留。')
    elif args.action == 'run':
        if not args.arguments:
            parser.error('run 后提供 Python 参数，例如 -m operator_bench.check --target solutions --device cuda')
        command = f'cd {quoted_root} && bash scripts/run_gpu.sh {shlex.join(args.arguments)}'
        remote(config, command)
    else:
        response = remote(config, f'tar -czf - -C {quoted_root} results', stdout=subprocess.PIPE)
        restore_results(response.stdout, ROOT)
        print('结果已取回至', ROOT / 'results')


if __name__ == '__main__':
    main()
