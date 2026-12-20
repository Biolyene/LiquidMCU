# ESP32-P4 上的 CfC 全网络反向传播实验

本分支在 LiquidMCU v0.3 的基础上增加一个固定形状的 Rust 实验。ESP32-P4 Rev 1.3（360 MHz）执行模型前向、梯度计算和 SGD。C6 未参与。MuJoCo 4.0.1 WASM 在电脑上积分。未接真实执行器。原有[仅输出层实验](HIL.md)及其两轮记录保留。

## 直接运行

关闭旧实验页和串口监视器，双击 [start-bptt.cmd](start-bptt.cmd)。它按 [HIL.md](HIL.md) 的依赖与串口规则选板，复位 P4，并将 [实验镜像](bptt/p4-bptt.bin) 加载到 RAM。不会写入 Flash。网页使用本地可用端口。点「复位」切换训练方式，再点「开始实验」。每次从相同模型和初态开始，学到的权重仅保留在 RAM 中。原版 start-hil.cmd 会重载旧固件。

## 谁提供监督信号

1. [实验脚本](web/experiment.mjs) 给小车加 +0.4 N 的恒力，并且只在第二阶段发送这个数值作为标签。MuJoCo 根据合力算出位置、速度、摆角和角速度。固定反馈控制器负责基本平衡。
2. [P4 固件](bptt/main/main.c) 先计算两个网络输出，将补偿力 2y₀ + y₁ 限制在 ±1.5 N 并与状态反馈相加。动作算完才把两个训练目标都设为 −0.4/3。两项输出达到目标时，补偿力正好抵消恒力。标签没有拼进前向输入。
3. [Rust 反传](../crates/liquid-core/src/bptt.rs) 优化窗口内各帧 ½‖y − target‖² 的算术平均，SGD 学习率 0.04。每个窗口内固定权重，按时间逆序重算激活值，累积两个输出、两个候选分支、时间门和前置层的梯度。上一时刻隐藏状态的梯度传到前一帧。跨窗口保留隐藏状态并截断梯度。没有对 MuJoCo、控制器或环境求导。
4. 第一、三阶段分别用初始权重和训练结束的权重。在两个阶段都清空隐藏状态，施加相同恒力及第 4 秒开始的 +4 N 冲击（80 ms），不提供有效标签、不更新参数。第二阶段没有冲击。各阶段 1000 帧，每帧 10 ms 仿真时间。

## 实测

下表的误差、位移与摆角都取无标签冻结复测。位移为最后 2 秒平均绝对值。每行链接含该轮串口和计时记录，同目录有 frames.csv。

| 训练方式 | SGD 次数 | 改变的参数 | 补偿力 RMSE | 位移 | 摆角 RMS | 每次训练耗时中位数 |
|---|---:|---:|---:|---:|---:|---:|
| 初始模型 | 0 | 0 | 0.32603 N | 12.541 cm | 0.9366° | — |
| [仅输出层，8 帧](results/bptt-8-head/report.json) | 125 | 18 | 0.08736 N | 0.890 cm | 0.9032° | 691.77 µs |
| [全网，8 帧](results/bptt-8-all/report.json) | 125 | 578 | 0.07895 N | 0.678 cm | 0.8932° | 742.59 µs |
| [全网，8 帧重复](results/bptt-8-all-repeat/report.json) | 125 | 578 | 0.07895 N | 0.678 cm | 0.8932° | 742.66 µs |
| [全网，逐帧](results/bptt-1-all/report.json) | 1000 | 578 | 0.07473 N | 0.653 cm | 0.8993° | 152.27 µs |
| [全网，完整 1000 帧](results/bptt-1000-all/report.json) | 1 | 575 | 0.26392 N | 9.688 cm | 0.9233° | 84.26 ms（单次） |

只有两种 8 帧方案保持了训练窗口和更新次数一致。与仅更新输出层相比，全网在该固定工况下补偿力 RMSE 下降 9.63%。仅输出层对照计算相同的梯度，提交时屏蔽前 560 个参数，其耗时不能替代旧版专用输出层算法的耗时。逐帧全网更新没有跨帧梯度，更新次数也多。完整序列只执行一次更新，不能据此判断哪种窗口普遍更好。没有做未知负载泛化评测。

板端将每组参数的 float32 字节与初值比较，返回变化的个数。依次为前置层、候选 A、候选 B、时间斜率、门偏移、输出层。8 帧全网为 [144,104,104,104,104,18]，整段反传为 [144,104,104,101,104,18]。整段反传覆盖全部参数，其中 3 个斜率参数在一次更新后与初值按位相同。

## 开销和验证

- 训练器占 4656 字节，包含权重、梯度和隐藏状态。每帧缓存 13 个 float32。为切换窗口，固件始终静态预留 1000 帧，总共 56656 字节，不含任务栈、固件及其他缓冲。若只编译 8 帧，训练器与所需记录合计 5072 字节，这是计算值。
- 8 帧全网第一轮推理中位数为 39.44 µs。训练计时含前向重算、反传及更新，均来自板上周期计数。完整 1000 帧更新时串口往返 88.43 ms，超过 10 ms，应放在回合间。同步仿真会等待 P4 回复，没有证明硬实时性能。
- [Rust 测试](../tests/bptt.rs) 在电脑上比对原始推理，并用独立的双精度整段重算做中心差分。578 个梯度分量最大绝对误差约 3.48 × 10⁻⁸。实板测试另外校验回包序号、每次更新时点、分组参数变化数、冻结状态及基线。仅计数无法证明两个权重数组逐字节相同。

## 复现

命令行采集时关闭实验页。在 sim 目录执行，保留板子供电。输出目录请指定新位置。窗口可用 1、8、1000，更新范围可用 all 或 head。

```powershell
py -3 -B load_ram.py COM3 --bptt
py -3 -B hil.py COM3 runs/repeat8 8 all
py -3 -B hil.py COM3 runs/control8 8 head
py -3 -B hil.py COM3 runs/whole 1000 all
py -3 -B serve.py --hil COM3 --bptt --open
```

最后一行启动固定地址 http://127.0.0.1:8748/ 的网页。若需重编，在项目根目录使用 ESP-IDF 6.0.2 环境，执行以下命令。实验接口只面向示例 CFC1 模型（3 输入、12 前置、8 隐藏、2 输出），未扩展通用 LTC 和 MicroPython API。

```powershell
cargo test --target x86_64-pc-windows-gnu
cargo build --release --target riscv32imafc-unknown-none-elf -p liquid-ffi --features experiments
Copy-Item target/riscv32imafc-unknown-none-elf/release/libliquidmcu.a sim/bptt/libbptt.a
Set-Location sim/bptt
idf.py -B build -D SDKCONFIG=build/sdkconfig -D "SDKCONFIG_DEFAULTS=../firmware/ram-v1.defaults;bptt.defaults" -D IDF_TARGET=esp32p4 build
Copy-Item build/liquid_p4.bin p4-bptt.bin
```
