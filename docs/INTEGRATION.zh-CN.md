# LiquidMCU 接入与移植指南

[中文首页](../README.zh-CN.md) · [English](../README.md)

## 先在 Windows x64 运行

解压后双击 `run-demo.cmd`，或在本目录执行以下命令。包内已提供带原生模块的 MicroPython 1.26.1，运行示例无需安装 Rust 或 PyTorch。

```powershell
Set-Location examples
..\win64\micropython.exe demo.py
Set-Location ..
```

第一帧应约为 `[0.12619124, 0.13488173]`。示例使用 3 个输入、8 个隐藏单元、12 个前置层单元和 2 个输出，模型文件 2324 字节，Rust 工作区 120 字节。它在合成传感器数据上训练，供验证部署流程使用。实际任务需要自己的训练数据和验证。

## 在 MCU 上选库

每个目录都在 `lib/` 下，归档文件名为 `libliquidmcu.a`。编译 C/C++ 时使浮点 ABI 和指令集与 Rust 一致，链接时将静态库放在调用方之后，并启用 `-Wl,--gc-sections`。

| Rust target | 适配示例 | 注意事项 |
|---|---|---|
| thumbv7em-none-eabihf | STM32H743、STM32F407 | M7 可用 `-mthumb -mcpu=cortex-m7 -mfpu=fpv5-d16 -mfloat-abi=hard`，M4F 用 cortex-m4 与 fpv4-sp-d16。启动代码要启用 FPU |
| thumbv6m-none-eabi | RP2040 | Cortex-M0+，软件浮点 |
| riscv32imc-unknown-none-elf | ESP32-C3 | RV32IMC、ILP32 |
| riscv32imac-unknown-none-elf | ESP32-C5、C6 | RV32IMAC、ILP32 |
| riscv32imafc-unknown-none-elf | ESP32-P4 | RV32IMAFC、ILP32F，参见 sim/firmware |
| x86_64-pc-windows-gnu | Windows x64 | 验证环境为 MinGW-w64 UCRT64 |

这里列的是指令集和 ABI 的适配关系。P4 的 RAM 实测见[单臂实验](../sim/arm/README.md)，其他目标请按具体硬件验证。ESP32-S3 使用 Xtensa，本包没有对应静态库。不要混用相同系列中不同 ISA 的库。

## MicroPython

```python
from liquidmcu import CfC
model = CfC.load("cfc.lnn")
print(model.step([0.12, 0.35, 0.76], dt=0.01))
model.reset()
```

循环采样时，在循环外创建模型和数组。每次只更新输入和实际采样间隔。

```python
from array import array
x = array("f", [0.12, 0.35, 0.76])
y = array("f", [0.0, 0.0])
model.step_into(x, 0.01, y)
```

- 对普通 MCU 固件，先编译原生 `lnn` 用户模块，再复制 `bindings/micropython/liquidmcu.py` 和 `examples/cfc.lnn` 到设备。单独复制 .py 文件无法提供原生模块。用 `import lnn` 检查固件。
- 固件须启用浮点，step_into 还需要 array('f')。模型加载会读取 bytes，普通 step 会创建列表。零堆分配仅指 Rust 推理核心。解释器本身需要额外内存。避免直接在硬中断执行 Python。
- 旧模型可通过 `from liquidmcu import LTC` 和 `LTC.load("model.lnn")` 加载。旧 `lnn.Network(blob)` 也可以识别两个格式。

以准备好工具链、mpy-cross 和依赖的 MicroPython 源码为例，Make 端口的 USER_C_MODULES 指向父目录。下例板型只适用于对应开发板，定制 H743 需要匹配的板定义、引脚和链接脚本。避免在 Make 路径中使用空格。

```sh
L=/absolute/path/to/LiquidMCU
make -C ports/stm32 BOARD=NUCLEO_H743ZI \
  USER_C_MODULES="$L/bindings/micropython" \
  LNN_LIB="$L/lib/thumbv7em-none-eabihf/libliquidmcu.a"
```

CMake 端口将 `USER_C_MODULES` 指向 `bindings/micropython/lnn/micropython.cmake` 的绝对路径，`LNN_LIB` 可作为 CMake 变量或环境变量传入。例如在已激活 ESP-IDF 的 ports/esp32 中，先确认所用版本包含目标板定义。以下以 C3 为例。

```powershell
$env:LNN_LIB = 'C:/src/LiquidMCU/lib/riscv32imc-unknown-none-elf/libliquidmcu.a'
idf.py -D MICROPY_BOARD=ESP32_GENERIC_C3 -D USER_C_MODULES=C:/src/LiquidMCU/bindings/micropython/lnn/micropython.cmake build
```

更换板型或静态库后清理对应的构建缓存。[MicroPython 外部模块机制](https://docs.micropython.org/en/latest/develop/cmodules.html) 支持上述两种构建系统。此版本没有提供可直接 import 的独立原生 .mpy。

## C、C++ 与 Arduino

C 工程添加 `bindings/c` 和模型头文件目录到 include 搜索路径。C++ 工程再加 `bindings/cpp`。在 CubeIDE 中将对应静态库目录加入 Library search path，Libraries 填 `liquidmcu`。ESP-IDF 可以在组件注册后用 target_link_libraries 将该目标静态库链接到组件。

```c
#include "liquidmcu.h"
#include "cfc.h"
static float arena[LIQUID_WORK];
static liquid_model_t model;

int start(void) {
    return liquid_init(&model, weights, sizeof weights, arena, LIQUID_WORK);
}
int sample(const float x[LIQUID_I], float dt, float y[LIQUID_O]) {
    return liquid_step(&model, x, LIQUID_I, dt, y, LIQUID_O);
}
```

先调用一次 start 并检查返回值。每帧调用 sample，返回 0 后读取 y。独立序列开始时调用 `liquid_reset(&model)`。保留了原有 `lnn_info/lnn_step/lnn_reset` ABI。新函数显式接收缓冲区长度，以便运行时检查。

```cpp
#include <LiquidMCU.hpp>
#include "cfc.h"
LiquidCfC<LIQUID_I, LIQUID_H, LIQUID_O, LIQUID_WORK> model(weights);

int sample(float (&out)[2]) {
    float x[] = {0.12f, 0.35f, 0.76f};
    return model.step(x, 0.01f, out);
}
```

C++11 模板在对象内保存工作区，权重数组必须比对象寿命长。可用 `model.status()` 检查初始化，`model.reset()` 清零。LTC 用 lnn.hpp 中的 `lnn::Network<I,H,O>`。

**Arduino** 可使用单独的 Arduino ZIP，或运行 `py tools/arduino.py` 生成。使用 Arduino IDE 的“添加 ZIP 库”，选 ESP32-C3/C5/C6 对应板，打开 Stream 示例。库内入口是 `#include <LiquidMCU.h>`，模型头文件在示例旁。该包按 [Arduino 预编译库布局](https://docs.arduino.cc/arduino-cli/library-specification/) 放置不同目标的静态库，依赖所选 ESP32 板包的 build.mcu 匹配。已验证示例桩及交叉链接，尚未用 Arduino IDE 完整编译或烧录。

## Rust

根包 liquidmcu 提供状态管理。crates/liquid-core 负责模型、数学运算和内存布局，crates/liquid-ffi 单独提供静态库与 C ABI。应用直接依赖根包即可，Rust 调用不经过 FFI。

```rust
use liquidmcu::{CfC, Error};

fn sample() -> Result<(), Error> {
    let weights = include_bytes!("cfc.lnn");
    let mut arena = [0.0; 30];
    let mut net = CfC::new(weights, &mut arena)?;
    let mut y = [0.0; 2];
    net.step(&[0.12, 0.35, 0.76], 0.01, &mut y)?;
    Ok(())
}
```

以 `Model::from_bytes(bytes)?.shape().workspace_len()` 查询 float 数。CfC 和 Ltc 均支持 step、sequence、state、restore、reset。sequence 按时间优先的扁平数组接收 T×I 输入、T 个间隔和 T×O 输出。单帧失败保留之前状态，整段推理发生数值错误时保留此前成功的帧。用 state 复制快照，restore 仅恢复同一模型对应的隐藏状态。

## 自行构建

```powershell
rustup target add thumbv7em-none-eabihf thumbv6m-none-eabi riscv32imc-unknown-none-elf riscv32imac-unknown-none-elf riscv32imafc-unknown-none-elf
py tools/build.py
cargo test --release --locked
cargo run --release --example cfc
```

也可单独执行 `cargo build --release --locked -p liquid-ffi --target thumbv7em-none-eabihf`。包内静态库直接可用。Rust 核心和 Rust 状态管理禁止 unsafe，FFI 负责处理外部指针。C 静态库的 panic handler 使用停机循环，裸机 Rust 应用由自身定义 panic handler。
