# Contributing to LiquidMCU

Please describe the behavior you want to change and include a small test or example. For board measurements, report the chip revision, clock, build profile, model size and what the timer covers. Distinguish measurements on a physical board from simulation.

Run `cargo test --locked --workspace` before submitting Rust changes. If a change affects the C ABI, check the corresponding C, C++ and MicroPython examples. Keep dependency notices with their components. Contributions to LiquidMCU are welcome under the [MIT license](LICENSE-MIT).

## 参与贡献

请说明要改进的行为，并附上最小测试或示例。提交性能数据时，请注明芯片版本、频率、编译配置、模型规模和计时范围，并区分实板测量与仿真结果。

修改 Rust 代码后，请运行 `cargo test --locked --workspace`。如改动影响 C ABI，请同时检查对应的 C、C++ 和 MicroPython 示例。请保留第三方组件的许可声明。欢迎按 [MIT 许可证](LICENSE-MIT) 贡献代码。
