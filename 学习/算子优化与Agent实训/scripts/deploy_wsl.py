"""在 WSL 运行：将本地交付版本部署到学习工作区；保留已有作业和运行环境。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def deploy(source, destination):
    source, destination = source.resolve(), destination.resolve()
    if source == destination or destination in source.parents or source in destination.parents:
        raise ValueError('源目录与目标目录必须彼此独立')
    destination.mkdir(parents=True, exist_ok=True)
    state = destination / '.course-deploy.json'
    if state.is_symlink():
        raise ValueError('部署记录不能是符号链接')
    previous = json.loads(state.read_text(encoding='utf-8')) if state.exists() else {}
    baseline = dict(previous)
    preserved = []
    for path in sorted(source.rglob('*')):
        relative = path.relative_to(source)
        if any(part in {'.git', '.venv', 'temp', '__pycache__', '.env', '.course-deploy.json'} for part in relative.parts):
            continue
        if relative.parts[0] == 'results' and relative.as_posix() != 'results/README.md':
            continue
        if path.is_file() and not path.is_symlink():
            target = destination / relative
            if target.is_symlink() or not target.resolve().is_relative_to(destination):
                raise ValueError('部署目标不能通过链接指向课程之外：' + str(relative))
            key, incoming = relative.as_posix(), digest(path)
            if target.exists() and digest(target) not in {incoming, previous.get(key)}:
                # 没有基线时也保留不同内容；不能假定已有文件是可覆盖的旧模板。
                preserved.append(key)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            target.chmod(0o755 if path.suffix == '.sh' else 0o644)
            baseline[key] = incoming
    state.write_text(json.dumps(baseline, ensure_ascii=False, indent=2), encoding='utf-8')
    print('部署完成：', destination)
    if preserved:
        print('保护了已有修改，未覆盖；请与 Windows 课程源文件对照合并：', preserved)
    return preserved


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', default='/home/cyrus/operator-agent-study')
    args = parser.parse_args()
    deploy(Path(__file__).resolve().parents[1], Path(args.destination))
