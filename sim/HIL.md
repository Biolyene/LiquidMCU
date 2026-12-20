# 在 ESP32-P4 上运行 LiquidMCU 输出层在线学习

本次接入 P4C6 的 P4 UART（CH343，COM3）。实测 ESP32-P4 Rev 1.3，360 MHz。C6 未参与。电脑运行 MuJoCo 4.0.1 WASM 中的小车倒立摆。实体 P4 每帧接收状态，执行状态反馈、CfC 推理、动作限幅和训练阶段的监督 SGD，再将控制力发回电脑。没有接入电机或真实传感器。

## Windows 重新运行

1. 仅使用独立实验板。关闭占用该 UART 的串口监视器和旧实验页。启动脚本会复位芯片，原先的 RAM 状态会丢失。
2. 双击 [start-hil.cmd](start-hil.cmd)。自动选择唯一的 CH343（1A86:55D3）。有多块板时在本目录运行 `./start-hil.cmd COM3`，将 COM3 换成对应的 P4 UART。下载前校验芯片类型和 Rev 1.x 范围。使用 [esptool RAM 加载](https://docs.espressif.com/projects/esptool/en/latest/esp32p4/esptool/advanced-commands.html)，不擦写 Flash。不要把仿真用的 web/p4.bin 烧到这块板。
3. 保持终端开启。启动器在本机分配可用端口并打开一个页面。看到「实体 P4」后点「开始实验」。点「复位」再开始会在第一帧重新初始化权重。页面占用串口，关闭页面后释放。Ctrl+C 结束服务。按板上复位键或断电后，程序和学到的参数都会丢失，重新运行启动器即可。
4. 本机已具备依赖。其他机器使用 Python 3.10+，可执行 `py -3 -m pip install esptool==5.2.0 pyserial==3.5 websockets==16.1.1`。命令行采集另需 Node 22。

## 命令行采集

在 sim 目录执行以下两行。第二行会把原始串口帧和统计报告写入 runs 下的时间戳目录。若只需网页，可把第二行换成 `py -3 -B serve.py --hil COM3 --open`，固定地址为 http://127.0.0.1:8747/ 。

```powershell
py -3 -B load_ram.py COM3
py -3 -B hil.py COM3
```

## 实验结果

每阶段 1000 帧，物理步长 10 ms。第一阶段和第三阶段使用相同初态、恒力 +0.4 N 和第 4 秒的 +4 N 冲击（80 ms）。第二阶段只施加恒力。电脑仅在第二阶段提供恒力标签。P4 先计算当帧控制量，再将两个输出目标设为 −0.4/3，学习率 0.04。模型的 578 个参数中只有输出层的 16 个权重和 2 个偏置更新。196 字节是模型在线工作区大小，不包含程序、原始模型和串口缓冲区。

冻结复测保留学到的输出层参数，清零隐藏状态。更新计数保持 1000，首个偏置由初始 −0.095481 变为 −0.214077。两轮数据的下表指标均与 [ESP-EMU](check.txt) 一致。

| 指标 | 原始权重 | 冻结复测 |
|---|---:|---:|
| 补偿力均方根误差 | 0.326027 N | 0.084218 N |
| 最后 2 秒平均绝对位移 | 12.541 cm | 0.972 cm |
| 摆角均方根 | 0.9366° | 0.9065° |

| 记录 | 推理中位数 | SGD 中位数 | 串口往返中位数 | 往返最大值 |
|---|---:|---:|---:|---:|
| [第 1 轮](results/run1/report.json) · [逐帧 CSV](results/run1/frames.csv) | 74.13 µs | 3.75 µs | 3.257 ms | 6.200 ms |
| [重新加载后第 2 轮](results/run2/report.json) · [逐帧 CSV](results/run2/frames.csv) | 74.12 µs | 3.74 µs | 3.298 ms | 8.044 ms |

首轮握手前曾做一次单帧测试，首轮基线第 0 帧重新初始化。第二轮重载后握手计数为 0。串口速率 460800。与[仿真协议](README.md)相比，回包末尾增加推理和学习周期数，分别围绕 Rust 接口 lnn_online_step 和 lnn_learn 读取 CPU 周期计数。推理统计每轮 3000 帧，学习统计每轮 1000 帧。电脑测量的往返时间含板端处理，不含物理积分和绘图。所有帧按请求和应答同步推进，不能据此保证 100 Hz 硬实时。

这验证了固定扰动下的有监督校准，平衡主要由固定状态反馈负责。没有验证全网反向传播、自主探索、不同负载的泛化或实物倒立摆稳定性。

## 重新编译 RAM 固件

使用 ESP-IDF 6.0.2 环境，从 sim/firmware 目录运行，保留仓库内的 Rust 静态库。预编译文件 [p4-v1-ram.bin](firmware/p4-v1-ram.bin) 的 SHA-256 为 `85d4651771d5a2d59ee793ce21d8c72aa330636d48552d1455b231746bb78700`。

```powershell
idf.py -B build-ram -D SDKCONFIG=sdkconfig.ram -D SDKCONFIG_DEFAULTS=ram-v1.defaults -D IDF_TARGET=esp32p4 build
Copy-Item build-ram/liquid_p4.bin p4-v1-ram.bin
```
