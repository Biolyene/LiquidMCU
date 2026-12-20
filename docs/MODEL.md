# 模型格式和导出

## 导出 PyTorch CfC

在电脑上使用 Python 3.10 和 PyTorch。在电脑上完整训练示例、转换 PyTorch 模型与生成参考值需要 PyTorch。v0.3 的输出层在线 SGD 直接在 Rust 中运行。安装依赖并复现包内模型的转换可执行以下命令。

```powershell
py -m pip install -r tools/requirements.txt
py tools/liquid.py export examples/cfc.pt -o sensor.lnn
py tools/liquid.py inspect sensor.lnn
py tools/liquid.py header sensor.lnn -o sensor.h
```

inspect 和 header 只用 Python 标准库。export 读取以 liquid.checkpoint 保存的参数字典，启用 weights_only。只使用可信来源的权重。不能自动识别任意 .pt 或 ONNX 图。对于已有模型，在训练代码里直接使用下面的接口。cell 是 ncps.torch.CfCCell，head 是带偏置的 torch.nn.Linear。

```python
from pathlib import Path
import sys
sys.path.insert(0, "tools")
from liquid import checkpoint, encode_cfc, header

cell.eval()
head.eval()
checkpoint(cell, head, "sensor.pt")
blob = encode_cfc(cell, head)
Path("sensor.lnn").write_bytes(blob)
header(blob, "sensor.h")
```

支持 ncps 1.0.1 的 default 模式，稠密连接，backbone_layers 为 0 或 1。有前置层时要求 lecun_tanh。权重以 FP32 存储。导出器会拒绝 pure、no_gate、稀疏掩码和不支持的前置层。完整序列模型若包含混合记忆、多层堆叠、额外归一化等，不能仅用单元替换整张计算图。输入特征、单位、训练时使用的归一化与初始状态需要由应用保持一致。

`py tools/reference.py` 会重新训练小型示例并覆盖 examples/cfc.pt、cfc.lnn、cfc.h 和 tests 中两组轨迹。训练数据由三个合成输入通道生成，两个目标通道以不同时间常数滤波。生成器另建一个无前置层的固定随机模型。复现结果可能随 PyTorch 版本或 CPU 变化。重新生成后如需检查更新后的固件入口，应同时重建 tests/elf 并更新依赖固定输入值的冒烟测试。Arduino 打包脚本从 examples/cfc.h 取最新头文件。

## 计算定义

CfC 采用 [ncps 的 PyTorch 参考实现](https://ncps.readthedocs.io/en/latest/_modules/ncps/torch/cfc_cell.html) 中的 default 门控公式。来自 [Closed-form Continuous-time Neural Networks](https://arxiv.org/abs/2106.13898)。设 x 为输入，h 为上一帧隐藏状态。所有 affine 都带偏置，向量之间的乘法按元素计算。

```text
u = concat(x, h)
v = u                                  当 B = 0
v = 1.7159 * tanh(0.666 * affine(u))   当 B > 0
a = tanh(ff1(v))
b = tanh(ff2(v))
g = sigmoid(time_a(v) * dt + time_b(v))
h_next = (1 - g) * a + g * b
y = readout(h_next)
```

CFC1 的 dt 直接参与门控，本例单位是秒。网络要求 dt 有限且大于 0。训练间隔 0.01 至 0.13 秒。对齐测试额外覆盖 0.0001 至 10 秒，目的是测试数值实现，超出训练范围的预测质量没有评估。

原 LTC 路径沿用 [Liquid Time-constant Networks 算法 1](https://arxiv.org/pdf/2006.04439) 的稠密 sigmoid 门实现。每帧做 S 个同步子步，d = dt / S。旧 JSON 示例为 examples/model.json。用 `py tools/export_ltc.py examples/model.json examples/model` 重新生成旧版 .lnn 和 .h，或用 tools/train_ltc.py 对合成低通任务重新拟合读出层。

```text
f = sigmoid(Wx x + Wh h + bias)
h_next = (h + d * f * a) / (1 + d * (leak + f))
y = Wy h_final + by
```

## 二进制格式

所有整数和 float32 均为小端，无额外对齐或填充。模型在 RAM 或可寻址的 Flash 中保持只读。格式和数值校验不能替代完整性验证。

| 字节偏移 | 内容 |
|---|---|
| 0–3 | ASCII CFC1 或 LNN1 |
| 4–5 | u16 输入数 I |
| 6–7 | u16 隐藏数 H |
| 8–9 | u16 输出数 O |
| 10–11 | u16 前置层宽度 B 或 LTC 子步数 S |
| 12 起 | 有限的 FP32 系数 |

I、H、O 各为 1 到 4096，B 为 0 到 4096，S 为 1 到 64。尺寸上限用于保证 32 位目标地址计算可表示，实际模型规模受硬件资源限制。

- **CFC1** 先保存 B 行前置层，再按隐藏单元顺序依次保存该单元的 ff1、ff2、time_a、time_b 四行，最后 O 行线性读出。每行偏置在首位，随后是该行权重。记 D 为 B 非零时的 B，否则为 I+H。总长度为 12 + 4 × [B(I+H+1) + 4H(D+1) + O(H+1)] 字节。
- **LNN1** 每个隐藏单元依次保存 leak、a、bias、输入权重、循环权重，要求 leak > 0。末尾 O 行读出，每行先偏置再权重。总长度为 12 + 4 × [H(I+H+3) + O(H+1)] 字节。

## 工作区和调用约定

| 类型 | 每路工作区（float 元素） | 布局 |
|---|---:|---|
| CfC | 2H + B + O | 当前状态、候选状态、前置层特征、候选输出 |
| LTC | 3H + O | 当前状态、两个交替的子步缓存、候选输出 |

每个 float 占 4 字节。另计输入输出、对象、栈及运行环境开销。C 接口的模型长度以字节计，其他长度以 float 个数计。模型可跨实例共享，工作区每路独占。保证所有指针真实有效、对齐、容量充足且在使用期内存活。可写区域不得与其他区域重叠。一个模型句柄不能并发更新。初始化使用 liquid_init 或先调用 lnn_info 和 lnn_reset，不要将未初始化内存交给 lnn_step。

| 返回码 | 含义 |
|---:|---|
| 0 | 成功 |
| −1 | 空指针、未对齐或缓冲区重叠等 |
| −2 | 格式、尺寸字段或系数非法 |
| −3 | 容量不足或输入输出个数错误 |
| −4 | 非有限值、数值溢出或非法时间间隔 |

失败帧不会提交新状态或写入外部输出，暂存区可能改变。使用时先检查返回码，再消费输出。
