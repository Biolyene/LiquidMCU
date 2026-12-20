# LiquidMCU 0.3 · 在 MCU 更新输出层

从 [Rust 示例](../examples/online.rs) 开始，核心实现见 [online.rs](../crates/liquid-core/src/online.rs)。运行 `cargo run --example online`，或者在 Windows 双击 `run-online.cmd` 运行等价的 MicroPython 示例。两个程序都重放同一个首帧 50 次。这样可以单独观察权重的作用。

## 一次更新

CfC 或 LTC 先递推隐藏状态 h。对每个输出 j，输出层计算预测值 y。应用在拿到本帧监督目标 t 后调用 learn。

```text
y[j] = b[j] + sum(W[j,k] * h[k])
e[j] = y[j] - t[j]
loss = sum(e[j]^2) / 2
b[j]   -= lr * e[j]
W[j,k] -= lr * e[j] * h[k]
```

返回的是更新之前的半平方误差和。只有输出数为 2 时，它才等于均方误差。下一帧才使用新权重。循环层、时间门控和前置层都冻结，不保存反向传播轨迹。学习率必须有限且大于零。应用需要自行选择输入归一化和学习率。数值检查不能保证收敛。

- step 或 predict 成功后，最多更新一次。可跳过 learn，下一次成功预测会替换未用样本。预测失败时跳过该帧训练。C 接口在指针或长度检查失败时不会进入核心。
- 重复更新或未预测就更新返回 State（C 为 LNN_STATE，即 -5）。长度不符为 -3，非有限值、非法学习率或结果溢出为 -4。所有行预检通过才写入。失败的 learn 不修改权重，可修正标签后重试。
- reset 清空序列状态和待训练标记，保留权重。restart 同时从原始模型恢复输出层。未提供断电持久化。在线更新只存在于当前实例的 RAM。
- 训练工作区需要 W + 1 + O × (H + 1) 个 float，W 是模型的原推理工作区。前 W 个元素存放推理状态和临时值，之后是待更新标志及按输出排列的 [偏置, 权重...]。示例 30 + 1 + 18 = 49 个 FP32，即 196 字节。数值不含输入、标签、句柄、栈、解释器和固件。核心使用调用方内存，无堆分配。

## 四种调用方式

Rust 使用 `Model::from_bytes(blob)?.shape().online_len()` 查询长度。每个流使用独立工作区。训练时借用原始只读模型，`readout()` 可读取当前参数。

```rust
let mut arena = [0.0_f32; 49];
let mut net = liquidmcu::Online::new(include_bytes!("cfc.lnn"), &mut arena)?;
let mut y = [0.0; 2];
net.step(&[0.12, 0.35, 0.76], 0.01, &mut y)?;
let loss = net.learn(&[0.3, -0.2], 0.08)?;
```

C 在 [lnn.h](../bindings/c/lnn.h) 中提供以下接口。示例还需包含模型头文件 cfc.h。在同一个模型上复用工作区，避免读写缓冲区重叠。用 `lnn_reset(work, LIQUID_WORK+1)` 清空状态并保留训练结果。重新初始化会恢复原始权重。不要对在线工作区调用普通推理函数。

```c
enum { N = LNN_ONLINE_FLOATS(LIQUID_WORK, LIQUID_H, LIQUID_O) };
static float work[N];
float x[3] = {.12f,.35f,.76f}, target[2] = {.3f,-.2f}, y[2], loss;
int rc = lnn_online_init(weights,sizeof weights,work,N);
if (!rc) rc = lnn_online_step(weights,sizeof weights,work,N,x,3,.01f,y,2);
if (!rc) rc = lnn_learn(weights,sizeof weights,work,N,target,2,.08f,&loss);
```

C++ 包含 LiquidMCU.hpp 和模型头文件。使用 `LiquidOnline<LIQUID_I,LIQUID_H,LIQUID_O,LIQUID_WORK> net(weights);`，依次检查 status、step、learn 的返回码。参见 [online.cpp](../examples/online.cpp)。

MicroPython 需重新编译原生 lnn 模块。普通 CfC.load 保持推理模式，仅 online=True 分配额外的训练空间。LTC 使用相同的方法。

```python
from liquidmcu import CfC
net = CfC.load("cfc.lnn", online=True)
y = net.step([0.12, 0.35, 0.76], 0.01)
loss = net.learn([0.3, -0.2], 0.08)
print(y, loss)
```

## 复测

- Rust 运行 `cargo test --workspace --locked`。在线测试覆盖有无前置层的 CfC、LTC、梯度公式、流隔离、错误回滚、重置和收敛。
- MinGW-w64 在根目录执行以下命令。C 和 C++ 都应从约 0.07118 降到 0.000002545。
- 四套 ELF 在 Unicorn 下通过 1024 × 2 帧推理对照和 50 次输出层更新，入口为 `py tests/emulate.py`，需要 unicorn 和 pyelftools。控制联调见 [P4 联合仿真](../sim/README.md)。

```powershell
$lib = "lib/x86_64-pc-windows-gnu/libliquidmcu.a"
gcc -std=c11 -Ibindings/c -Iexamples tests/online.c $lib -o test-c.exe
g++ -std=c++11 -Ibindings/c -Ibindings/cpp examples/online.cpp $lib -o test-cpp.exe
./test-c.exe
./test-cpp.exe
Set-Location examples
../win64/micropython.exe ../tests/micropython_online.py
../win64/micropython.exe ../tests/micropython_test.py
../win64/micropython.exe ../tests/micropython_parity.py
```
