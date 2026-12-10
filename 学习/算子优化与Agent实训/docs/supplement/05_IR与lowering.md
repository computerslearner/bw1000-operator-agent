# 补充05：看懂 IR、Dialect 与 lowering 的一条小路径

前置：能解释源码、编译器、可执行文件；已有tutor经历可复用。对应计划第22周。目标是画出计算如何变成循环和低层代码，并读懂一个真实Toy例子，不要求现在写完整编译器。

## 1. 理论：编译器为什么需要多种表达

高级表达容易看清“算什么”，例如矩阵相乘、转置；低级表达容易落实“怎样执行”，例如循环、内存访问、指令。中间表示IR让编译器在两者之间逐步转换和优化。

| 名称 | 起步理解 | 一个例子 |
| --- | --- | --- |
| IR | 程序的结构化中间表达 | 有类型、操作和依赖关系的计算 |
| SSA value | 每个名字在IR中只定义一次 | `%0`表示某个操作的结果 |
| Dialect | MLIR中一组相关操作和类型的约定 | Toy、Affine、LLVM Dialect |
| Pass | 对IR执行一次分析或变换 | 常量折叠、循环融合、lowering |
| Lowering | 把较高层语义转为较低层表达 | Toy乘法→Affine循环→LLVM |

这些是概念对应，不表示每个PyTorch/Triton内核都必须经过完全相同的Toy流水线。MLIR的多层设计允许多个dialect共存；partial lowering可以先转换一部分，保留暂时无法或不希望转换的操作。

主要依据：[Toy第1章](https://mlir.llvm.org/docs/Tutorials/Toy/Ch-1/)、[第5章Partial Lowering](https://mlir.llvm.org/docs/Tutorials/Toy/Ch-5/)、[第6章LLVM与代码生成](https://mlir.llvm.org/docs/Tutorials/Toy/Ch-6/)。官方示例会随LLVM主线更新，本章先阅读2026-11-16保存的页面快照；真实构建要固定同一源码提交。

## 2. 先手算一个小程序

~~~text
a = [[1, 2], [3, 4]]
b = transpose(a)
c = a * b       # Toy示例中的逐元素乘法，不是矩阵乘
print(c)
~~~

先自己写出b和c：b=[[1,3],[2,4]]，c=[[1,6],[6,16]]。再画依赖图 `a→transpose→b`，`a,b→mul→c→print`。同一个符号`*`在不同语言/题目中的语义必须由定义确定，不能直接推断是MatMul。

## 3. 操作一：没有MLIR工具也可以立即做

当前服务器未发现 `mlir-opt`、`mlir-translate`、`toyc-ch*`。因此先做阅读和标注，不把没有执行过的IR输出冒充本机生成结果。

1. 打开[第5章离线快照](../../third_party/reading/mlir-lowering.html)，找到 `ConversionTarget`、`ConversionPattern` 和 `toy.print`。
2. 抄出一个Toy操作对应的输入、结果和类型；使用文档原例时标注“官方页面摘录”。
3. 在真实lowering例子中找 `affine.for`、`memref.load`、`memref.store`，说明哪一步产生循环、哪一步产生内存访问。
4. 解释为什么`toy.print`可以暂时留下：当前pass只降低某些计算，不意味着整个程序都已经变成机器码。
5. 到[第6章快照](../../third_party/reading/mlir-llvm.html)找类型转换、LLVM Dialect与JIT的关系。

自建 `results/learning/13_ir/README.md`，左边贴带出处的短IR片段，右边用自己的话解释“输入类型、计算、循环、内存、未降低操作”。先只选10—20行，不通抄整个页面。

## 4. 操作二：有匹配的Toy工具后实际执行

本段是依赖满足后的操作，不是当前服务器已验收命令。普通 `mlir-opt` 不包含Toy Dialect和Toy专用pass，安装一个通用二进制不等于获得 `toyc-ch5`。

若已有同一固定LLVM源码树和其构建产物，将真实绝对路径保存在变量中：

~~~bash
command -v mlir-opt
command -v mlir-translate
command -v toyc-ch5
command -v toyc-ch6
~~~

若无工具，先完成上面的阅读任务；不要为了一周概念学习直接在共享服务器全量编译LLVM。若后续要构建，单独确定源码版本、磁盘、内存、构建目录和目标工具后再执行，遵循已有tutor环境安排。

已具备工具时，参照官方第5章，令 `LLVM_SRC` 和 `LLVM_BUILD` 指向你实际拥有的同版本目录；下列变量值是待填写路径，不可原样执行：

~~~bash
LLVM_SRC=/absolute/path/to/llvm-project
LLVM_BUILD=/absolute/path/to/llvm-build
mkdir -p results/learning/13_ir
"$LLVM_BUILD/bin/toyc-ch5" "$LLVM_SRC/mlir/test/Examples/Toy/Ch5/affine-lowering.mlir" -emit=mlir-affine > results/learning/13_ir/affine-before.mlir
"$LLVM_BUILD/bin/toyc-ch5" "$LLVM_SRC/mlir/test/Examples/Toy/Ch5/affine-lowering.mlir" -emit=mlir-affine -opt > results/learning/13_ir/affine-after.mlir
diff -u results/learning/13_ir/affine-before.mlir results/learning/13_ir/affine-after.mlir
~~~

`diff`发现差异时退出码为1，这是“内容不同”，不是编译失败；先检查前两条命令本身是否成功，再解释循环融合或无效load消除。输出名称对应本次独立观测，复跑请另存并记录版本。

第6章的最小JIT例子按官方文档为：

~~~bash
echo 'def main() { print([[1, 2], [3, 4]]); }' | "$LLVM_BUILD/bin/toyc-ch6" -emit=jit
~~~

也可比较 `-emit=mlir`、`-emit=mlir-affine`、`-emit=mlir-llvm`、`-emit=llvm`。同一工具是否支持某种输入/输出组合，以固定版本的 `--help` 为准，不把不同章、不同版本的文本混成同一次运行。

## 5. 独立手写任务

- 从自己熟悉的ReLU写出一段普通C++循环，再画出“张量语义→索引/循环→load/比较/store”的概念路径。
- 在官方Toy样例中选择一个实际变换，标记变换前后保留的计算含义，以及消失或新增的循环/内存操作。
- 写清“语义相同”和“执行成本相同”为什么不是一回事。例：融合可能消除中间写回，但增加寄存器使用。
- 将已有tutor经历与本页对应：哪些pass已经运行过，哪些只阅读，哪些还没有工具。不要把概念图写成已实现编译后端。

## 6. 验收

无工具时交带出处的IR标注、三层概念图和未执行说明，完成的是阅读阶段；有工具时再交源码提交、工具版本、真实前后IR、命令与结果。计划中的“一张编译路径概念图”不要求完成Triton/MLIR后端研发。

回到[学习路线](../补充学习路线.md)。
