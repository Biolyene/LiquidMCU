# ESP32-P4 上的 Actor–Critic 倒立摆实验

[一键启动](start-ac.cmd) · [Rust 训练器](../crates/liquid-core/src/ac.rs) · [固件串口协议](ac/main/main.c) · [环境](web/ac_env.mjs) · [回放测试](../tests/ac.rs)

## 怎么看结果

关闭旧实验页和占用串口的程序。Windows 双击 start-ac.cmd，保持终端打开，选种子，点「开始训练」。脚本会复位实验板，只把 [p4-ac.bin](ac/p4-ac.bin) 载入 RAM，不修改 Flash。启动器选择唯一的 CH343，也可传入 COM3。只支持 P4 Rev 1.x，对应本次 Rev 1.3。重启需重新加载。使用 Python 3.10+，本机已验证 esptool 5.2.0、pyserial 3.5、websockets 16.1.1。网页使用动态分配的本机端口。

训练结束后选「正向扰动 · 0 次更新」和「正向扰动 · 40 次更新」分别回放。回放使用当前页面暂存的实测轨迹。重新训练会清空本轮轨迹和权重。控制时刻相隔 50 ms 仿真时间，网页等待串口回复才推进，显示会跳帧。每次训练只需一个网页。

## 取消动作标签

- 电脑端 MuJoCo 4.0.1 WASM 负责物理积分。实验脚本提供随机初态，安排训练和复测，汇总日志。串口指令 R 设置种子，B 区分训练和冻结，P 只读参数。O 只携带序号、车位 x、速度 v、摆角 θ 和角速度 ω，后四项以 SI 单位乘 10⁶。没有恒力标签、参考动作、主机计算的奖励或预训练权重下发。
- 实体 P4 同时负责动作、探索、奖励、回合结束判断、Critic 拟合和 Actor 反传。C6 没有参与。原先的固定平衡反馈和 cfc.h 权重没有接入这个分支的 AC 固件。倒立摆、传感和外力均由仿真提供，未控制真实电机。
- 为了直接观察完整状态，另用 4 输入、4 个 CfC 隐单元、单输出的无偏置 Actor，含 132 个参数。输入候选分支用近似对角矩阵加微扰初始化，输出层为零，初始确定性动作恒为 0。没有预设平衡增益。探索期在归一化动作上叠加均匀噪声 ±0.32。推力为归一化动作乘 8 N，限幅 ±15 N。整个控制力都由策略产生。
- 人工定义的目标仍然存在。P4 收到下一状态后计算上一动作的奖励。令 z = (2x, v, θ/0.15, ω) 为下一状态，u 为上一步实际推力除以 8。奖励为 −(0.30 z₁² + 0.05 z₂² + z₃² + 0.03 z₄² + 0.18 u²)。这里没有直接规定如何打力。不同长度的测试先看存活时长，累计负奖励仅在等长回合间对比。
- Critic 用状态和动作的 15 个二次项估计 Q，适用于直立附近的局部任务。每 96 条转移做一次带微小岭正则的最小二乘 TD 拟合，目标为 r + 0.98 Q旧(s′, μ旧(s′))。Actor 用新 Q 对动作的导数做确定性策略梯度上升，读出层梯度用特征协方差及动作曲率缩放，循环层跨 4 帧反传。没有使用仿真器梯度。Critic 没有接收 Actor 隐状态，因此这是对有记忆策略价值的近似。
- 每批包含 24 个独立 4 步短片段，每段重置隐藏状态，时间截断处用真实末状态继续估值。训练不加外力。x、v、θ、ω 分别从 ±0.13 m、±0.24 m/s、±0.036 rad、±0.24 rad/s 均匀采样。40 批共 3840 条转移。训练用短片段和频繁自动复位，不能等同于从跌倒中自行恢复。测试从静止和 ±0.12 rad 开始，最长 200 步。若 |θ| ≥ 0.35 rad 或 |x| ≥ 0.85 m 则结束。

## 实体板结果

同一套随机初态序列，三个不同 Actor 初始化及探索种子。训练前后测试均关闭探索。三种测试为无外力、+0.4 N 恒力且第 4 秒额外 +4 N 持续 80 ms、初始摆角和扰动力反号。无扰动初始策略在 0.40 秒越界，正负扰动均在 0.45 秒越界。三轮训练后的九项测试均到达 10 秒上限。每次测试组前后读取全部 147 个参数的 float32 位模式并比对。

| 实测记录 | 正向扰动下更新 10 / 20 / 40 次后的持续时间 | 最终正向摆角 RMS | 正向末 2 秒平均绝对位移 | 无外力末 2 秒平均绝对位移 |
|---|---|---:|---:|---:|
| [17](results/ac-17/report.json) · [CSV](results/ac-17/frames.csv) | 7.85 / 10 / 10 s | 0.584° | 4.597 cm | 0.040 cm |
| [29](results/ac-29/report.json) · [CSV](results/ac-29/frames.csv) | 7.90 / 10 / 10 s | 0.581° | 4.629 cm | 0.041 cm |
| [43](results/ac-43/report.json) · [CSV](results/ac-43/frames.csv) | 7.90 / 10 / 10 s | 0.582° | 4.932 cm | 0.043 cm |

360 MHz P4 上，各轮冻结动作计算中位数 17.27 至 17.43 µs，每 96 条经验触发一次更新，含末帧处理的中位数 3.49 ms，来自 CPU 周期计数。串口往返、环境积分和绘图另计。训练器及缓存实际大小 12532 字节，C 侧预留 16384 字节，任务栈另配 24576 字节。未验证硬实时性、实物稳定性、长期运行或不同质量下的泛化。该实验有恒力残余偏差，旧版使用已知外力监督且有固定平衡反馈，两者训练条件不同。

## 命令行

在 sim 目录执行，采集依赖 Node 22。目录下各种子使用新子目录，已有同名记录会拒绝覆盖。网页与命令行不要同时占用串口。

```powershell
py -3 -B load_ram.py COM3 --ac
py -3 -B ac_run.py COM3 runs/my-test 17 29 43
py -3 -B serve.py --hil COM3 --ac --open
```

第三条命令在本机 8749 端口启动网页。训练程序只发送重置、模式、状态和只读参数指令。CSV 记录每条状态和回包，含每段的初态及末态，因此总行数多于实际动作数。report.json 保存测试统计和冻结前后的参数快照。另有仅用于电脑预检的 examples/ac.rs 和 ac_host.mjs，实板采集和网页均不调用它们。

## 重建

在仓库根目录，Rust 已安装 riscv32imafc-unknown-none-elf 目标，固件采用 ESP-IDF 6.0.2。实验代码提供私有固件接口，未更改既有的 MicroPython 及通用 C/C++ 训练接口。

```powershell
cargo test --target x86_64-pc-windows-gnu
cargo build --release --target riscv32imafc-unknown-none-elf -p liquid-ffi --features experiments
Copy-Item target/riscv32imafc-unknown-none-elf/release/libliquidmcu.a sim/ac/libac.a
Set-Location sim/ac
idf.py -B build -D SDKCONFIG=build/sdkconfig -D "SDKCONFIG_DEFAULTS=../firmware/ram-v1.defaults;ac.defaults" -D IDF_TARGET=esp32p4 build
Copy-Item build/liquid_p4.bin p4-ac.bin
```
