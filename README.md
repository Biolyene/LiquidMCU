[README.md](https://github.com/user-attachments/files/36603379/README.md)
# LiquidMCU
A lightweight, Rust-native liquid neural network library for microcontrollers, supporting on-device inference, backpropagation and reinforcement learning.

# LiquidMCU v0.7.0

English · [简体中文](README.zh-CN.md)

**Created by [TEE YOKKY](AUTHORS.md)** · [MIT license](LICENSE-MIT) · [Cite this project](CITATION.cff) · [Contribute](CONTRIBUTING.md)

**Run liquid neural networks on a microcontroller and train them in place.** LiquidMCU is a standalone `no_std` Rust library with C, C++11 and MicroPython bindings. The FP32 core uses caller-provided buffers and needs no heap or operating system. You can train on a PC and export weights, or update them on the device.

v0.7 adds continuous-action **Actor–Critic** for small control problems. The [ESP32-P4 swing-up experiment](sim/arm/README.md) puts learning on a real board and the mechanism in MuJoCo. This lets you test a policy under disturbances before connecting a motor.

![A cart and a freely swinging arm in the native MuJoCo viewer](sim/arm/results/scene2100.png)

## Try one update without a board

Run from the repository root with Rust and Cargo. The [example](examples/actor_critic.rs) uses six transitions with reward `−(a − 0.5s)²`. For `s = 1`, the best action is `0.5`. The actor starts at zero.

```sh
cargo run --locked --example actor_critic
cargo test --locked --workspace
```

On Windows x64, the bundled MicroPython interpreter includes the native `lnn` module. Run this in PowerShell without installing Rust or Python.

```powershell
Push-Location examples
../win64/micropython.exe actor_critic.py
Pop-Location
```

Both runs should print about `TD MSE 1.7291666 action 0.5000005`. The first number measures the critic's error **before** fitting. The second is the actor's output **after** the update. These six samples only solve this scalar example.

<details>
<summary>Run the same experiment with C or C++11 on Windows x64</summary>

Use MinGW-w64 GCC and G++ in PowerShell. The source selects the C++ wrapper when compiled as C++.

```powershell
gcc -std=c11 -Ibindings/c examples/actor_critic.c lib/x86_64-pc-windows-gnu/libliquidmcu.a -o ac_c.exe
g++ -std=c++11 -Ibindings/c -Ibindings/cpp examples/actor_critic.c lib/x86_64-pc-windows-gnu/libliquidmcu.a -o ac_cpp.exe
./ac_c.exe
./ac_cpp.exe
```

</details>

## Choose what to train

| Task | What changes | Example |
|---|---|---|
| [CfC and LTC inference](docs/MODEL.md) | Hidden state advances with each observation and time interval | [cfc.rs](examples/cfc.rs) |
| [Supervised online learning](docs/ONLINE.md) | One SGD update to the CfC or LTC readout per labeled sample | [online.rs](examples/online.rs) |
| [Dense CfC training](docs/TRAIN.md) | Backpropagate through time across a sequence | [train.rs](examples/train.rs) |
| [Windowed CfC training](docs/TRAIN.md) | Carry state across windows, limit gradient history, select layers, cache activations and clip gradients. Choose SGD, Momentum or Adam | [window.rs](examples/window.rs) |
| [Continuous Actor–Critic](docs/AC07.md) | Fit a quadratic critic and improve a deterministic CfC actor | [Rust](examples/actor_critic.rs) · [C/C++](examples/actor_critic.c) · [MicroPython](examples/actor_critic.py) |

### How the Actor–Critic update works

1. Store `[state, applied_action, reward, discount, next_state]` and a positive time interval in seconds. Record the action actually applied after clipping, in the actor's units. Use zero discount to stop bootstrapping.
2. Call `Model::ac_size` to size the critic, persistent state and scratch buffers in `f32` elements. Use a writable actor model and zero the buffers before the first update.
3. Call [`ac_train`](crates/liquid-core/src/actor_critic.rs). For ordered trajectories, `natural=false` can update the full network through truncated backpropagation. For independent replay samples, `natural=true` starts each sample with zero hidden state and updates only the readout.
4. Turn off exploration and updates to evaluate the learned policy. The application supplies rewards, resets and actuator limits.

**Memory limit.** For `D` observation and action components combined, the critic has `P = D(D+1)/2` coefficients. Its Gram matrix alone costs `4P²` bytes. Four observations and one action need 15 coefficients and a 900-byte matrix. Query the buffers for your model before choosing a batch size.

## ESP32-P4 and MuJoCo 4.0.1

**Offline.** Run `py -3.10 sim/arm/audit.py` to check the [six recorded runs](sim/arm/results/final/) without a board.

**Interactive.** Use Windows x64, Python 3.10, the native MuJoCo 4.0.1 Windows x64 distribution and an ESP32-P4 rev 1.x. Extract MuJoCo to `~/Downloads/mujoco-4.0.1-windows-x86_64` or set `MUJOCO_401_DIR` to its root. Close any serial monitor and replace `COM3` with your board's port.

```powershell
py -3.10 -m pip install pyserial==3.5 esptool==5.2.0 glfw==2.10.2 Pillow==12.3.0
$env:LIQUID_PORT = "COM3"
./sim/arm/Start.cmd
```

**Starting the demo resets the board.** It loads firmware and the frozen seed 17 policy into RAM. Flash stays unchanged. Only the simulated cart receives force. Hold **Space** for about three seconds, release and watch the arm swing up. Drag the tip with the left mouse button or push with the arrow keys. **P** pauses and **Esc** exits.

[Train.cmd](sim/arm/Train.cmd) trains three seeds from scratch in a new directory. [Verify.cmd](sim/arm/Verify.cmd) retests six saved policies on the board. Run one program at a time.

### What the experiment demonstrates

MuJoCo integrates the dynamics and the host schedules resets and batches. The [P4 firmware](sim/arm/firmware/main/agent.c) computes exploration, rewards, actions and both learning updates. Each seed uses 1,792 transitions and 194 updates. Two `4 → 4 → 1` policies handle swing-up and balance. Each learns five readout parameters from zero, with a fixed encoder and a 15-coefficient critic. The design uses energy features and hand-set switching thresholds. Training uses no teacher actions or pretrained policy.

| Recorded event | Time to confirmed stability across six seeds |
|---|---:|
| Start hanging at rest | 2.86–4.85 s |
| After a 12 N push lasting 180 ms | 8.15–8.33 s |
| After release from a forced drop | 3.17–5.00 s |

Times are simulated and include one second inside all four stability limits. Three seeds informed threshold tuning and three were added afterward. The [protocol and early failures](sim/arm/README.md) document the limits of this result. Recovery from arbitrary disturbances and real motor performance remain untested.

## Integrate the library

[Rust API](src/lib.rs) · [C ABI](bindings/c/lnn.h) · [C++ wrapper](bindings/cpp/LiquidMCU.hpp) · [MicroPython](bindings/micropython/liquidmcu.py) · [Arduino](bindings/arduino/Stream/Stream.ino) · [Integration examples in Chinese](docs/INTEGRATION.zh-CN.md)

Use [prebuilt static libraries](lib/) with a matching instruction set and floating-point ABI. To build the ESP32-P4 static library from source, run

```sh
rustup target add riscv32imafc-unknown-none-elf
cargo build --locked -p liquid-ffi --profile fast --target riscv32imafc-unknown-none-elf
```

The archive appears at `target/riscv32imafc-unknown-none-elf/fast/libliquidmcu.a`. For MicroPython, build the [native module](bindings/micropython/lnn/) into the firmware and copy `liquidmcu.py` to the board. The interpreter and application need their own memory. PyTorch and `ncps` are optional [export tools](tools/liquid.py). The runtime has no dependency on PyTorch or TensorFlow.

[Memory benchmarks](docs/P4-BENCH.md) · [Browser simulation](sim/README.md) · [Hardware in the loop](sim/HIL.md) · [BPTT](sim/BPTT.md) · [Earlier Actor–Critic](sim/AC.md) · [3D cart-pole](sim/native/README.md)

When rebuilding the older `sim/ac` and `sim/bptt` experiments, add `--features experiments` to the `liquid-ffi` build.

## Author and citation

**TEE YOKKY** initiated LiquidMCU, defined the research goals and made the final design decisions. **OpenAI Codex** assisted with implementation, testing and documentation.

If the library helps your research, robot or product, a citation or acknowledgment is welcome. Both are optional.

> TEE YOKKY (2026). *LiquidMCU: Microcontroller-Native Liquid Neural Networks* (v0.7.0) [Software].

[Citation metadata](CITATION.cff) · [Authors](AUTHORS.md) · [Contributing](CONTRIBUTING.md)

## License

Copyright (c) 2026 TEE YOKKY

LiquidMCU's own code is available under the [MIT license](LICENSE-MIT). Commercial use, modification and closed-source distribution are permitted. Include the copyright and permission notices in all copies or substantial portions of the software. Bundled components retain their own licenses. See [third-party notices](notices/), [MuJoCo](sim/MUJOCO-LICENSE.txt) and [ESP-EMU](sim/ESP-EMU-LICENSE.txt).
