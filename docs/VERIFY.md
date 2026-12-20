# 0.2.0 验证记录

## 数值验收

参考环境为 PyTorch 2.6.0+cpu、ncps 1.0.1、NumPy 2.1.3。Python 直接调用 ncps.torch.CfCCell 和 torch.nn.Linear 生成二进制参考轨迹。每条记录按小端 float32 存储 dt、输入、参考隐藏状态和参考输出。Rust 独立从全零状态开始递推，后续帧只读输入和 dt，不回填参考状态。每个元素的绝对误差阈值为 2×10⁻⁵。

| 配置 | 帧数 | 隐藏状态最大绝对误差 | 输出最大绝对误差 |
|---|---:|---:|---:|
| 无前置层，2 输入、5 隐藏、3 输出 | 1024 | 2.0862×10⁻⁷ | 1.1921×10⁻⁷ |
| 单层 LeCun-tanh，3 输入、8 隐藏、2 输出 | 1024 | 4.3214×10⁻⁷ | 2.3842×10⁻⁷ |

Rust 主机测试和下面四个模拟目标都通过上述逐帧检查。Windows 版 MicroPython 通过两组输出对齐测试。误差度量只反映部署实现与参考实现的一致性。

## 已验证的范围

- Rust 1.98.0。Cargo 构建 5 个目标的静态库。Windows GNU release 测试 10 项全部通过，其中 CfC 与 LTC 各 5 项。Clippy 检查通过。测试涉及截断文件、非有限系数、时间参数、尺寸、状态隔离、错误回滚、重置、快照恢复及序列推理。
- Windows UCRT64 下 C11、C++11、原生 Rust、MicroPython 1.26.1 都输出约 [0.12619124, 0.13488173]。MicroPython 另测文件加载、列表、数组、GC、错误输入和 1000 次数组更新。
- PyTorch 导出后，再用 CLI 从示例 .pt 生成 .lnn 和 C 头文件，逐字节一致。
- Arduino 库 ZIP 解压后，使用模拟 Serial 和 micros 的测试程序编译 Stream.ino，主机数值通过。用 Espressif GCC 15.2 和三个目标目录中的库完成 RISC-V 链接。测试桩使用主机 printf，裸机交叉链接有 newlib 系统调用缺失警告。未使用 Arduino IDE 或实际板包验证自动选库及串口。
- 通过 ARM 和 RISC-V 的 C/C++ 裸机入口启动 Unicorn 指令模拟，再调用归档库中的 Rust ABI，检查模型、未对齐或重叠缓冲区、工作区长度、dt、参考轨迹及旧 LTC 数据。下表为 GNU size 的 text 字节数，含模型、测试入口和运行时代码。

| 文件 | 架构和入口 | text |
|---|---|---:|
| m0.elf | ARMv6-M，C | 10632 |
| m7.elf | ARMv7E-M hard float，C | 8344 |
| rv32imc.elf | RV32IMC，C | 12132 |
| rv32imac.elf | RV32IMAC，C++ | 12110 |

这些数值不等于完整固件 Flash。120 字节是样例的 Rust 工作区，不含栈、应用、MicroPython 堆或模型副本。**未在实体开发板上烧录，未实测实时延迟、功耗或栈峰值**。ELF 缺少板级启动与中断向量，只供模拟器，禁止直接刷入 MCU。板级 MicroPython Make 和 CMake 配置为接入示例。

## 复测

在项目根目录运行。已带参考轨迹，运行 cargo test 不依赖 PyTorch。

```powershell
cargo fmt --all --check
cargo test --locked --release --target x86_64-pc-windows-gnu -- --nocapture
cargo clippy --workspace --release --target x86_64-pc-windows-gnu -- -D warnings
$lib = 'lib/x86_64-pc-windows-gnu/libliquidmcu.a'
gcc -std=c11 -Ibindings/c examples/cfc.c $lib -o demo-c.exe
g++ -std=c++11 -Ibindings/c -Ibindings/cpp examples/cfc.cpp $lib -o demo-cpp.exe
.\demo-c.exe
.\demo-cpp.exe
Set-Location examples
..\win64\micropython.exe ../tests/micropython_test.py
..\win64\micropython.exe ../tests/micropython_parity.py
Set-Location ..
py -m pip install unicorn==2.1.4 pyelftools
py tests/emulate.py
```

重建模拟入口需要 Zig 0.14.1、Espressif GCC、rust-lld 或 ld.lld。以下命令将目标文件放到当前目录。无须重建即可运行随包的 ELF。

```sh
zig cc -target thumb-freestanding-eabihf -mcpu=cortex_m7+fp_armv8d16sp -Os -ffreestanding -DLIQUID_BARE -Ibindings/c -c examples/cfc.c -o cfc-arm.o
zig cc -target thumb-freestanding-eabi -mcpu=cortex_m0plus -Os -ffreestanding -DLIQUID_BARE -Ibindings/c -c examples/cfc.c -o cfc-m0.o
riscv32-esp-elf-gcc -march=rv32imc -mabi=ilp32 -msmall-data-limit=0 -Os -ffreestanding -DLIQUID_BARE -Ibindings/c -c examples/cfc.c -o cfc-rv.o
riscv32-esp-elf-g++ -march=rv32imac -mabi=ilp32 -msmall-data-limit=0 -Os -ffreestanding -fno-exceptions -fno-rtti -DLIQUID_BARE -Ibindings/c -Ibindings/cpp -c examples/cfc.cpp -o cfc-rvcpp.o
python tests/link.py .
python tests/emulate.py
```

要重新构建 Windows 解释器，在准备好 MSYS2 UCRT64、Make、Python 的 shell 里，从 MicroPython 1.26.1 源码根目录执行以下命令。这里沿用 lnn 的原生模块名称。

```sh
L=/absolute/path/to/LiquidMCU
make -C ports/windows FROZEN_MANIFEST= PYTHON=python USER_C_MODULES="$L/bindings/micropython" LNN_LIB="$L/lib/x86_64-pc-windows-gnu/libliquidmcu.a"
```

## 后续范围

当前实现覆盖稠密 FP32，加载端支持 CFC1 与 LNN1。NCP、稀疏算子、INT8/INT16、Xtensa、通用图编译、TensorFlow 导出和专用加速器属于后续阶段。本版本没有声称这些功能已上线。
