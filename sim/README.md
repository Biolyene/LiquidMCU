# ESP32-P4 在线校准实验

**ESP32-P4 Actor–Critic 实验** · [实测和原理](AC.md) · [从零开始训练](start-ac.cmd)

**CfC 全网反向传播实验** · [实板结果和复现步骤](BPTT.md) · [启动 P4 训练](start-bptt.cmd)

**实体 ESP32-P4 Rev 1.x** 可用 [start-hil.cmd](start-hil.cmd) 临时载入 RAM 并运行 MuJoCo 闭环。详见[实板操作与测量记录](HIL.md)。

双击 start.cmd，保持控制台打开，在 MuJoCo 物理端点击“开始实验”。若浏览器只打开一页，请用另一窗口打开缺少的端。每端只连接一次。服务只监听本机，Ctrl+C 结束。需要 Python 3.10+ 和 websockets 16.x，已验证 16.1.1。缺依赖时执行 `py -3 -m pip install "websockets>=16,<17"`。

| 页面 | 内容 |
|---|---|
| http://127.0.0.1:8746/ | MuJoCo 4.0.1 WASM 负责物理积分，画面为二维 SVG |
| http://127.0.0.1:8746/p4 | ESP-EMU 执行 web/p4.bin，显示虚拟串口、更新次数和首个偏置 |

没有浏览器时，在项目根目录执行 `node sim/check.mjs`。已用 Node 22 复测。脚本跳过 WebSocket，直接运行同一对 WASM 和相同的 P4 镜像，输出见 [check.txt](check.txt)。本机 Python 只提供静态文件和消息转发。模型推理、梯度和权重更新在虚拟 P4 的固件内完成。

## 三个阶段各 1000 帧

1. 原始权重。在小车上持续施加 +0.4 N 的水平力，第 4 秒额外施加 +4 N，持续 80 ms。只推理。
2. 在线学习。恢复相同初态和初始权重，保留恒力，移除短时冲击。每帧先计算动作，再用仿真器给出的恒力标签更新 18 个输出层参数。学习率 0.04。
3. 冻结复测。清空隐藏状态，保持已学参数。重复第一阶段的外力和冲击，不提供有效标签，不更新参数。复位后下次从第一阶段重新开始。

每帧物理时间 10 ms，包含 5 个 2 ms 的 RK4 积分步。网页等待相同编号的动作返回才继续。P4 模拟时间与物理时间独立，不可用来报告实机延迟或功耗。后台节流可能影响墙钟耗时。

| 本机联合仿真 | 原始权重 | 冻结复测 |
|---|---:|---:|
| 补偿力均方根误差 | 0.3260 N | 0.0842 N |
| 末 2 秒平均绝对位移 | 12.541 cm | 0.972 cm |
| 摆角均方根 | 0.9366° | 0.9065° |
| 输出层首个偏置 | −0.095481 | −0.214077 |

控制器沿用状态反馈 2x + 4v + 45θ + 9ω，叠加 ΔF = clip(2y₀ + y₁, ±1.5 N)，总力限制为 ±15 N。两个输出目标均为 −0.4/3。补偿误差为 ΔF + 0.4 N 的均方根，不把短时冲击当成目标。固定标签可以由偏置学习，这项实验仅验证监督更新、保持和在同一恒力下的闭环结果。没有验证未知负载泛化、纯神经控制或强化学习。固件轮询 UART0，不接实体执行器。

## 固件和协议

输入为 S 帧号 位置 速度 角度 角速度 模式 恒力标签，模式取 0、1、2，非训练阶段标签字段固定为零。输出为 A 帧号 合力 修正力 y₀ y₁ 更新次数 首偏置 损失。物理量和网络输出乘 10000，偏置和损失乘 1000000 后截断为整数，小于精度的损失显示为零。换行分帧。

已用 ESP-IDF 6.0.2 和 riscv32imafc-unknown-none-elf 静态库构建。保留整个项目目录，进入 sim/firmware，执行以下命令。

```powershell
idf.py set-target esp32p4
idf.py build
Set-Location build
python -m esptool --chip esp32p4 merge-bin -o ../../web/p4.bin "@flash_args"
```

引擎来源为 [MuJoCo 4.0.1](https://github.com/google-deepmind/mujoco/tree/4.0.1/wasm) 的 npm 包 @mujoco/mujoco 和 [ESP-EMU](https://espressif.github.io/esp-emulator/) 的 pkg 资源，JS 扩展名改为 mjs。许可见本目录两个 LICENSE 文件。
