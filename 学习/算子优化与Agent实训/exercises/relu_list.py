import json
from pathlib import Path

x = [-2, 0, 3]
y = []

for value in x:
    if value < 0:
        y.append(0)
    else:
        y.append(value)

print("输入：", x)
print("输出：", y)

result = {
    "input": x,
    "output": y,
}

output_path = Path("results/learning/01_reference/relu-python.json")
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(
    json.dumps(result, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("结果已保存到：", output_path)