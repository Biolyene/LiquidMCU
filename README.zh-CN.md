# LiquidMCU v0.7.0

[English](README.md) · 简体中文

**作者** [TEE YOKKY](AUTHORS.md) · [MIT 许可证](LICENSE-MIT) · [引用项目](CITATION.cff) · [参与贡献](CONTRIBUTING.md)

**在微控制器上运行液态神经网络，直接更新模型权重。** LiquidMCU 是一个独立的 Rust `no_std` 库，提供 C、C++11 和 MicroPython 接口。FP32 核心使用调用方提供的缓冲区，无需堆分配和操作系统。你可以在电脑上训练后导出权重，也可以让设备边运行边学习。

v0.7 新增面向低维连续控制的 **Actor–Critic**。在 [ESP32-P4 单臂起摆实验](sim/arm/README.md)里，真实开发板负责学习，MuJoCo 模拟机械运动。接上电机之前，你就可以观察策略能否从外力干扰中恢复。

![原生 MuJoCo 窗口中的滑块与自由摆臂](sim/arm/results/scene2100.png)

## 不接开发板，先看一次更新

安装 Rust 和 Cargo 后，在项目根目录运行下面两条命令。[最小示例](examples/actor_critic.rs)提供六条经验，奖励为 `−(a − 0.5s)²`。当状态 `s = 1` 时，动作 `a = 0.5` 能拿到最高奖励。策略最初输出零。

```sh
cargo run --locked --example actor_critic
cargo test --locked --workspace
```

在 Windows x64 上，也可以直接用包内带有原生 `lnn` 模块的 MicroPython 运行同一实验。打开 PowerShell 即可，无需安装 Rust 或 Python。

```powershell
Push-Location examples
../win64/micropython.exe actor_critic.py
Pop-Location
```

两种运行方式的输出都应接近 `TD MSE 1.7291666 action 0.5000005`。前一个数表示 Critic **拟合前**的时序差分均方误差，后一个数是 Actor **更新后**给出的动作。六条样本只对应这个标量示例，单臂起摆的样本量见下文。

<details>
<summary>用 C 或 C++11 在 Windows x64 上运行同一实验</summary>

在配置好 MinGW-w64 GCC 和 G++ 的 PowerShell 里运行。用 G++ 编译时，源文件会自动选择 C++ 封装。

```powershell
gcc -std=c11 -Ibindings/c examples/actor_critic.c lib/x86_64-pc-windows-gnu/libliquidmcu.a -o ac_c.exe
g++ -std=c++11 -Ibindings/c -Ibindings/cpp examples/actor_critic.c lib/x86_64-pc-windows-gnu/libliquidmcu.a -o ac_cpp.exe
./ac_c.exe
./ac_cpp.exe
```

</details>

## 按任务选择训练方式

| 任务 | 每次调用做什么 | 示例 |
|---|---|---|
| [CfC 和 LTC 推理](docs/MODEL.md) | 根据当前观测与采样间隔推进隐藏状态 | [cfc.rs](examples/cfc.rs) |
| [在线监督学习](docs/ONLINE.md) | 每收到一条带标签的样本，用 SGD 更新 CfC 或 LTC 的读出层 | [online.rs](examples/online.rs) |
| [稠密 CfC 全网训练](docs/TRAIN.md) | 沿完整序列进行时间反向传播 | [train.rs](examples/train.rs) |
| [分窗口训练](docs/TRAIN.md) | 跨窗口保留状态，截断梯度历史。支持选层、激活缓存、梯度裁剪和 SGD、Momentum、Adam | [window.rs](examples/window.rs) |
| [连续动作 Actor–Critic](docs/AC07.md) | 拟合二次函数 Critic，改进确定性 CfC 策略 | [Rust](examples/actor_critic.rs) · [C/C++](examples/actor_critic.c) · [MicroPython](examples/actor_critic.py) |

### 一次 Actor–Critic 更新怎么做

1. 按 `[当前状态, 实际动作, 奖励, 折扣, 下一状态]` 保存经验，另存以秒为单位的正时间间隔。动作应记录限幅后的实际执行值，并换算回策略的输出单位。折扣为零时，目标只取当前奖励。
2. 用 `Model::ac_size` 查询 Critic、持久状态和临时缓冲区各需要多少个 `f32`。给 Actor 一份可写模型，首次更新前将三组缓冲区清零。
3. 调用 [`ac_train`](crates/liquid-core/src/actor_critic.rs)。连续轨迹用 `natural=false`，可通过截断时间反向传播更新全网。独立回放样本用 `natural=true`，每条从零隐藏状态开始，只更新读出层。
4. 评估时关闭探索，停止更新。奖励函数、环境复位和执行器限幅由应用负责。

**先估算内存。** 设观测和动作合计有 `D` 个分量，Critic 就有 `P = D(D+1)/2` 个系数。仅 Gram 矩阵就占 `4P²` 字节。四个观测量加一个动作对应 15 个系数，矩阵占 900 字节。选择批次大小前，还要查询完整的缓冲区需求。

## ESP32-P4 与 MuJoCo 4.0.1 联合仿真

**离线检查。** 在根目录运行 `py -3.10 sim/arm/audit.py` 即可核验[六组历史记录](sim/arm/results/final/)，无需开发板。

**交互实验。** 准备 Windows x64、Python 3.10、MuJoCo 4.0.1 Windows x64 原生版和 ESP32-P4 rev 1.x。将 MuJoCo 解压到 `~/Downloads/mujoco-4.0.1-windows-x86_64`，也可用 `MUJOCO_401_DIR` 指定解压后的根目录。关闭占用串口的程序，将下面的 `COM3` 换成你的端口。

```powershell
py -3.10 -m pip install pyserial==3.5 esptool==5.2.0 glfw==2.10.2 Pillow==12.3.0
$env:LIQUID_PORT = "COM3"
./sim/arm/Start.cmd
```

**启动时会复位开发板。** 固件和种子 17 的冻结策略加载到 RAM，Flash 保持不变。只有仿真滑块受力。按住**空格**约三秒把摆臂拉到下垂，松开观察起摆。用鼠标左键拖动摆锤，或用方向键施加推力。按 **P** 暂停，按 **Esc** 退出。

[Train.cmd](sim/arm/Train.cmd) 在板上从零训练三个种子，结果写入新目录。[Verify.cmd](sim/arm/Verify.cmd) 在板上重新测试六个已保存的策略。一次只运行一个程序。

### 这组实验验证了什么

MuJoCo 计算物理运动，电脑安排复位、采样与更新批次。[P4 固件](sim/arm/firmware/main/agent.c)负责探索、奖励、动作计算和 Actor、Critic 的更新。每个种子采集 1,792 条经验，执行 194 次更新。起摆和平衡各用一套 `4 → 4 → 1` 策略，编码层固定，各自从零学习 5 个读出参数，各配一个有 15 个系数的 Critic。实验使用能量特征和人工设定的切换条件，训练时没有教师动作或预训练策略。

| 测试情形 | 六个种子达到稳定所需时间 |
|---|---:|
| 从静止下垂开始 | 2.86–4.85 秒 |
| 施加 12 N 推力 180 毫秒，撤力后计时 | 8.15–8.33 秒 |
| 强制拉回下垂，释放后计时 | 3.17–5.00 秒 |

以上均为仿真时间，包含四项指标连续达标的一秒确认期。前三个种子参与了切换阈值调整，另三个在调整后加入。[实验记录](sim/arm/README.md)保留了早期失败案例和稳定判据。任意强度干扰下的恢复能力和真实电机表现仍待验证。

## 移植到自己的项目

[Rust API](src/lib.rs) · [C ABI](bindings/c/lnn.h) · [C++ 封装](bindings/cpp/LiquidMCU.hpp) · [MicroPython](bindings/micropython/liquidmcu.py) · [Arduino](bindings/arduino/Stream/Stream.ino) · [接入示例与芯片对照表](docs/INTEGRATION.zh-CN.md)

从 [lib 目录](lib/) 选择与目标指令集和浮点 ABI 匹配的静态库。也可以用以下命令从源码编译 ESP32-P4 版本。

```sh
rustup target add riscv32imafc-unknown-none-elf
cargo build --locked -p liquid-ffi --profile fast --target riscv32imafc-unknown-none-elf
```

编译产物位于 `target/riscv32imafc-unknown-none-elf/fast/libliquidmcu.a`。使用 MicroPython 时，先将[原生模块](bindings/micropython/lnn/)编入固件，再把 `liquidmcu.py` 复制到开发板。解释器与应用另需内存。PyTorch 和 `ncps` 可用于[导出模型](tools/liquid.py)，运行库无需安装 PyTorch 或 TensorFlow。

[P4 内存基准](docs/P4-BENCH.md) · [浏览器联合仿真](sim/README.md) · [硬件在环](sim/HIL.md) · [全网反向传播](sim/BPTT.md) · [早期 Actor–Critic](sim/AC.md) · [三维小车倒立摆](sim/native/README.md)

重新构建早期 `sim/ac`、`sim/bptt` 实验时，请为 `liquid-ffi` 的构建命令加上 `--features experiments`。

## 作者与引用

**TEE YOKKY** 发起 LiquidMCU，确定研究目标并对设计方案做最终决策。**OpenAI Codex** 协助实现代码、运行测试和编写文档。

如果本项目对你的论文、机器人或产品有帮助，欢迎引用以下软件条目，或在致谢中提及 LiquidMCU。学术引用和公开致谢均为自愿。

> TEE YOKKY (2026). *LiquidMCU: Microcontroller-Native Liquid Neural Networks* (v0.7.0) [Software].

[引用元数据](CITATION.cff) · [作者信息](AUTHORS.md) · [参与贡献](CONTRIBUTING.md)

## 许可证

Copyright (c) 2026 TEE YOKKY

LiquidMCU 自有代码采用 [MIT 许可证](LICENSE-MIT)。允许商用、修改和闭源分发。复制本软件或其中的实质性部分时，请保留版权声明和许可声明。第三方组件遵循各自的许可证，详见[第三方声明](notices/)、[MuJoCo](sim/MUJOCO-LICENSE.txt) 和 [ESP-EMU](sim/ESP-EMU-LICENSE.txt)。
