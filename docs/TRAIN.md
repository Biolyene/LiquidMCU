# LiquidMCU 0.7.0 使用说明

Rust 核心支持 no_std。稠密 FP32 CfC 可做整段序列的全参数反向传播和原地 SGD。普通推理及仅更新读出层的在线 API 对 CfC 和 LTC 均可用。全网反传仅接受 CFC1。

## v0.7 连续动作强化学习

通用 Actor–Critic 接受用户采集的状态、动作、奖励、折扣和下一状态。支持多维动作、连续窗口反传和独立回放读出层训练。先阅读 `docs/AC07.md`，最小例子在 `examples/actor_critic.rs`、`examples/actor_critic.c`、`examples/actor_critic.py`。完整源码包另含 `sim/arm/README.md`、三维交互窗口和 P4 实验数据。SDK 包只携带通用算法和示例。v0.5、v0.4 接口保留。

## v0.5 连续窗口训练

Windows 可直接双击 `run-window.cmd` 运行随包的 MicroPython 示例。用 Rust 学习时先读 `examples/window.rs`，再看 `crates/liquid-core/src/window.rs` 和 `train.rs`。ESP32-P4 实测和 RAM 复测步骤见 `docs/P4-BENCH.md`。原 v0.4 的整段训练和推理接口继续可用。升级时请同时替换静态库、头文件和 MicroPython 原生模块。

每次传入一个非空窗口，长度取自 dt。x、signal 按时间行展开。窗口内权重固定，结束后更新一次。下一窗口沿用上次前向计算得到的隐藏状态，梯度在窗口边界截断。一次调用返回更新前的损失或上游目标值。窗口之间可变长，最后几帧无需补齐。两次调用传入重叠样本会让状态重复推进。

### 选择训练范围和内存

| Rust | C / C++ | MicroPython | 更新范围 |
|---|---|---|---|
| Full | LNN_FULL | full | 全部 |
| Readout | LNN_READOUT | readout | 线性读出 |
| Cell | LNN_CELL | cell | CfC 的四组仿射行 |
| CellAndReadout | LNN_CELL_READOUT | cell_readout | 除前置层以外的参数 |

- 默认是全网 SGD，重算激活值，关闭梯度裁剪。缓存模式每帧多用 3H+B+O 个 float，跳过反向时的激活值和输出重算。读出层模式直接在前向中累积梯度，忽略缓存开关。
- scratch 是可复用工作区。成功时前 N 个 float 保存本次选中参数的原始梯度，按模型中的顺序紧凑排列。函数已经完成更新，无需再调 apply。失败时丢弃工作区内容，模型和持久状态保持不变。
- persistent 前 H 个 float 为隐藏状态，首次使用全部置零。每个流单独保留一份。新回合只清零前 H 项。更换模型、训练范围或优化器时，应重新查询大小并清零整个 persistent。多流共享模型时由调用者串行安排训练。
- 优化器选 SGD、Momentum 或 Adam。Momentum 使用 v ← 0.9v + g。Adam 的 β₁ 和 β₂ 分别为 0.9 和 0.999，ε 为 1e−8，带偏差校正。除 H 个状态值外，三种优化器分别额外持有 0、N、2N+2 个 float。最后两个为 Adam 的校正系数。
- clip 为非负有限值。正数表示选中梯度的全局 L2 范数上限，先裁剪再交给优化器。学习率必须为正有限数。上游模式直接传入 dL/dy。闭环交互时由应用提供训练信号，在重放当前窗口之前保持起始隐藏状态和模型一致。

### Rust

```rust
use liquidmcu::{cfc_train_window, Model, Objective, TrainConfig};
let cfg = TrainConfig { cache: true, ..Default::default() };
let sizes = Model::from_bytes(&ram)?.cfc_window_size(8, cfg)?;
// 此处数组长度对应 examples/cfc.lnn，其他模型请按 sizes 分配。
let mut state = [0.0; 8];
let mut work = [0.0; 1012];
let loss = cfc_train_window(&mut ram, &x, &dt, &target, Objective::Squared,
                            cfg, 0.002, &mut state, &mut work)?;
```

在 Windows 上可运行 `cargo run --locked --example window --target x86_64-pc-windows-gnu`。源码用到了 slice::as_chunks，需要支持该方法的 Rust 工具链。本次实测使用 Rust 1.98。P4 静态库使用 fast 配置，其他目标使用 release。

### C

```c
// ram 是可写的示例模型副本，x、dt、target 对应连续 8 帧。
static float state[8], work[1012];
lnn_config_t cfg = {LNN_FULL, LNN_SGD, 1, 0.0f};
lnn_window_size_t s;
int rc = lnn_cfc_window_size(ram, bytes, 8, cfg, &s);
if (rc) return rc;
if (s.scratch > 1012 || s.persistent != 8) return LNN_SIZE;
float loss;
rc = lnn_cfc_train_window(ram, bytes, x, 24, dt, 8, target, 16,
    LNN_SQUARED, cfg, 0.002f, state, s.persistent, work, s.scratch, &loss);
if (rc) return rc;
```

所有缓冲区需正确对齐并已初始化。持久区传精确长度，工作区可传更大容量。可写缓冲区相互分离，也不能与输入重叠。完整例子和计时方法见 `examples/window.c`。

### C++11

包含 LiquidMCU.hpp。根据上面的 C 查询结果准备初始化过的数组，使用 `LiquidWindow net(ram, bytes, 8, cfg, state, 8, work, 1012)`，先检查 net.status()，然后调用 `net.train(x, 24, dt, 8, target, 16, 0.002f, loss)` 并检查返回值。net.reset() 只清隐藏状态，net.restart() 同时清优化器历史。都保留当前权重。详见 `examples/window.cpp`。

### MicroPython

```python
from liquidmcu import CfCWindow
with open("cfc.lnn", "rb") as f:
    trainer = CfCWindow(f.read(), 8, optimizer="sgd", cache=True)
# x、dt、target 都用 array("f")，可复用同一组缓冲区。
loss = trainer.train(x, dt, target, 0.002)
updated = trainer.snapshot()
```

用 trainable 参数指定训练范围，optimizer 可选 sgd、momentum、adam，clip 默认 0。reset() 和 restart() 的语义与 C++ 相同。snapshot() 保存更新后的参数，不含训练状态。Python 对象和数组由解释器管理。MCU 固件需要编入配套的 lnn 原生模块。完整示例见 `examples/window.py`。

## C 与 ESP-IDF

将 bindings/c 加入 include 路径，包含 lnn.h。链接目标对应的 libliquidmcu.a。ESP32-P4 的 ESP-IDF 工程可以在组件 CMakeLists.txt 中这样接入，按解压位置设置 SDK。

```cmake
set(SDK "${CMAKE_CURRENT_LIST_DIR}/../LiquidMCU-0.7.0")
idf_component_register(SRCS "main.c" INCLUDE_DIRS "${SDK}/bindings/c" "${SDK}/bindings/cpp")
target_link_libraries(${COMPONENT_LIB} PRIVATE "${SDK}/lib/riscv32imafc-unknown-none-elf/libliquidmcu.a")
```

Windows x64 MinGW 使用 lib/x86_64-pc-windows-gnu/libliquidmcu.a。头文件与静态库应成套更新。函数返回 0 表示成功。−1 表示缓冲区问题，−2 格式错误，−3 尺寸错误，−4 数值错误，−5 调用状态错误。除模型长度按字节计算，其余长度按 float 个数计。所有可写区域与其余参数均应分离。以下代码中的 rc 每次都应检查，失败时停止当前操作。

```c
lnn_info_t s;
int rc = lnn_info(blob, bytes, &s);
if (rc) return rc;
// state 至少 s.workspace 个 float，每条独立输入流各一份
rc = lnn_reset(state, s.workspace);
if (rc) return rc;
rc = lnn_step(blob, bytes, state, s.workspace, input, s.inputs, seconds, output, s.outputs);
```

`lnn_step` 保留隐藏状态，dt 是正的有限秒数。上面的 reset 只在序列开始时调用。若要整段反传，将模型复制到可写 RAM。可复用同一 work 缓冲区。

```c
size_t n;
int rc = lnn_cfc_train_size(ram, bytes, T, &n);
if (rc) return rc;
if (n > work_capacity) return LNN_SIZE;
float loss;
rc = lnn_cfc_backward(ram, bytes, x, T*I, dt, T, signal, T*O,
                      LNN_SQUARED, work, n, &loss);
if (rc) return rc;
rc = lnn_cfc_apply(ram, bytes, work, (bytes-12)/4, lr);
```

- x、signal 按时间行展开，dt 每帧一个正数。每次 backward 从全零隐藏状态开始，独立于推理状态，沿整段 T 帧传播。T 至少为 1。反传不更改模型。
- LNN_SQUARED 的 signal 为目标，返回每帧半平方误差和的时间平均。LNN_UPSTREAM 的 signal 为调用方提供的 dL/dy，直接计算向量雅可比积，不再除以 T，返回值为逐项乘积之和 Σ(y × signal)。
- 成功后 work 前 P 个 float 为梯度，顺序与参数相同。失败时丢弃工作区内容。apply 前保持参数不变。apply 要求正有限学习率，执行 w ← w − lr × grad。非有限更新整体拒绝。更新后的 RAM 字节就是可保存、可推理的模型。更换模型后重置原来的推理状态。
- 原有 lnn_online_init、lnn_online_step、lnn_learn 是独立的读出层接口，与全网训练使用不同工作区。

## 模型字节格式

CFC1 前 12 字节依次为 ASCII CFC1、4 个小端 uint16，依次表示 I 输入、H 隐层、O 输出、B 前置层宽度。I/H/O 各在 1 至 4096，B 在 0 至 4096。其余是小端有限 float32。所有线性行都是偏置在前，权重随后。

1. B 非零时，先放 B 行前置层，每行输入依次为 x、上一帧 h，激活为 1.7159 tanh(0.666 z)。B 为零时跳过。
2. 按隐单元编号存放 H 组，每组连续 4 行，依次为候选 a、候选 b、时间斜率和时间偏置。每行输入为前置层输出，若 B 为零则为 x 与上一帧 h 的拼接。门 g = sigmoid(斜率 × dt + 时间偏置)，新状态为 (1−g)tanh(a) + g tanh(b)。
3. 最后 O 行线性读出，每行对应 H 个隐藏状态。
4. 设 D 为 B 非零时的 B，否则为 I+H。参数数目 P = B(I+H+1) + 4H(D+1) + O(H+1)。模型共 12+4P 字节。推理需 W = 2H+B+O 个 float。全网反传需 P+W+(T+3)H+B 个 float，另计模型、输入、dt、signal 和栈。优先调用查询函数检查尺寸。

## 其他语言

- Rust 使用 liquidmcu 包。用 Model::from_bytes 解析，parameter_count 取 P，cfc_train_len(T) 查询空间，cfc_backward(x, dt, signal, Objective::Squared 或 Objective::Upstream, work) 计算结果，cfc_apply(&mut blob, &work[..P], lr) 更新。
- C++11 包含 LiquidMCU.hpp，同时添加 bindings/c 与 bindings/cpp。用 LiquidTrainer net(ram, bytes, work, count) 构造。net.backward(x, nx, dt, T, signal, ns, result, mode) 后调用 net.apply(lr)。缓冲区由调用者持有。每次应用后需重新反传。
- MicroPython 需原生 lnn 模块。将 bindings/micropython/liquidmcu.py 放到模块搜索路径。用 CfCTrainer(blob, max_steps) 建立实例 t，x、dt、signal 使用 array('f')，t.backward(x, dt, signal, upstream=False) 后调用 t.apply(lr)。t.work 前 t.params 项为梯度。t.snapshot() 返回更新后的模型字节，传给 CfC 即可推理。设备固件构建使用 bindings/micropython/lnn/micropython.cmake 或 micropython.mk，LNN_LIB 指向对应静态库。
