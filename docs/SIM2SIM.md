# MuJoCo 仿真与实时监控

在工程根目录激活 `bpx-sim2sim`。独立环境所用的包版本见 [requirements/sim2sim.txt](../requirements/sim2sim.txt)。图形模式需要桌面，两个曲线窗口还需要 Tkinter。无窗口推理无需 Tkinter 或训练依赖。

## 先选策略和控制方式

| 启动参数 | 策略来源 | 默认行为 |
|---|---|---|
| 无参数 | [平地配置](../configs/sim2sim/bpx_flat.toml) 的 `outputs/20261216-134259/model_2900.onnx` | 平地、窗口、手柄，按 RB 起身 |
| `--config configs/sim2sim/bpx_mixed.toml` | [综合场地配置](../configs/sim2sim/bpx_mixed.toml) 的 `outputs/20261217-113235/model_3400.onnx` | 综合场地、窗口、手柄，按 RB 起身 |
| `--policy 文件.onnx` | 指定模型 | 沿用所选 TOML，未指定配置时读取平地配置 |
| 位置参数 `文件.onnx` 且未给 `--config` | 指定模型 | 跳过 TOML，无窗口、无手柄、自动起身，运行 10 s |

两份 TOML 指向不同的本机实验。直接用 `--terrain mixed` 只切换地形，仍会使用平地配置中的策略。对比场地时请固定同一份 ONNX。若本地缺少这两个文件，可先按[训练与导出](TRAINING.md)生成模型，再给下方命令加 `--policy outputs/demo/model_2.onnx`。

```bash
conda activate bpx-sim2sim
python scripts/sim2sim.py --list-gamepads
python scripts/sim2sim.py
# 固定速度，自动起身，同时打开力矩和速度窗口
python scripts/sim2sim.py --command 0.5 0 0 --viewer --torque-plot --velocity-plot --seconds 30
# 无窗口快速验证并写入新文件
python scripts/sim2sim.py --no-gamepad --no-viewer --no-realtime --seconds 8 --verify --log outputs/sim2sim/run.csv
```

手柄模式下，左摇杆控制前后与横移，右摇杆控制转向。`--no-gamepad` 或显式 `--command VX VY WZ` 使用固定指令并自动起身。`--direct-policy` 从站姿直接使用固定指令，不能和 `--gamepad` 或 `--auto-init` 同用。直接模式按模型的 `tilt_limit` 退出。起身状态机模式关闭了姿态保护，倾斜或跌倒后仍可能运行到设定时长。

## 模型与地形

- 位置参数与 `--policy` 互斥。显式传入 `--config` 后，位置参数也会保留所选 TOML 的其余设置。
- TOML 中的资源相对工程根目录，命令行中的文件名相对当前目录。`--verify` 读取同名 NPZ。控制步长、分频、观测缩放与历史长度跟随模型。
- `--terrain` 可选 `flat`、`rough`、`boxes`、`stairs`、`downstairs`、`slope`、`downhill`、`mixed`。`--difficulty` 为 0 到 1，`--seed` 固定随机场地。单地形的 `terrain region` 按机身正下方射线命中结果区分平地、测试路段和水平平台。综合场地根据机身的 x、y 坐标标注路段。

### 策略 PD

在 [bpx_flat.toml](../configs/sim2sim/bpx_flat.toml) 或 [bpx_mixed.toml](../configs/sim2sim/bpx_mixed.toml) 的 `[policy_pd]` 中，将 `override` 改为 `true` 并调整以下参数，重新启动仿真即可生效。省略该组或使用 `override = false` 时沿用模型参数。启动日志显示实际增益和限幅。两份配置目前都关闭覆盖，因此综合场地文件中的 `kd = 1.0` 只在开启覆盖后生效。

```toml
[policy_pd]
override = true
kp = 50.0
kd = 1.2
torque_limit = 30.0
```

12 个关节共用这组参数，适用于策略接管后的站立、行走和 `--direct-policy`。要求 `kp > 0`、`kd >= 0`、`0 < torque_limit <= 30`，有效力矩上限取配置值和模型限值中的较小值。等待起身保持原控制参数，起身由 `[init_controller]` 控制，接管时增益按 `action_blend_duration` 平滑过渡。配置只影响本次 MuJoCo 仿真。

### 综合多地形场地（mixed）

`--terrain mixed` 或 [bpx_mixed.toml](../configs/sim2sim/bpx_mixed.toml) 沿用 BPX_DreamWaQ 的综合场地布局：

- 中央 `x∈[-3, 11]`、`y∈[-3, 3]`：分级起伏地形（平地区 → ±2 cm → ±4 cm）。
- `-Y` 一侧按 `step_width` 的踏深分组，组内依次使用 `step_heights` 的阶高。默认 1～3 号通道踏深 30 cm，4～6 号通道踏深 15 cm，每组阶高依次为 3、8、15 cm。各通道均为上楼 → 顶部平台 → 下楼。只需一组时可写 `step_width = 0.30`。
- `+Y` 一侧：按 `complex_sections` 排列复杂路线，可选 `ramps`、`cross_slope`、`waves`、`blocks`、`hurdles`、`stepping_stones`。

`--difficulty` 只调单地形。综合场地由 `[terrain]` 中的以下参数控制，分别为 `complex_sections`、`complex_scale`（0.25–2.0）、`step_heights`、`step_count`、`step_width`、`stair_width`、`platform_width`。命令行可用 `--complex-sections`、`--complex-scale`、`--step-heights` 覆盖。`--terrain-section <路线>` 可直接出生在某条复杂路线前方，`--stair-level N` 可出生在第 N 条楼梯通道前方。两个选项互斥，均要求地形为 `mixed`，只改变出生位置的 y 坐标。

```bash
# 完整综合场地，六条复杂路线
conda run -n bpx-sim2sim python scripts/sim2sim.py \
  --config configs/sim2sim/bpx_mixed.toml --no-gamepad --command 0.5 0 0 --viewer

# 直接在上台阶通道 2 前方出生（单级高度 8 cm）
conda run -n bpx-sim2sim python scripts/sim2sim.py \
  --config configs/sim2sim/bpx_mixed.toml --stair-level 2 \
  --no-gamepad --command 0.5 0 0 --viewer

# 5 号通道与 2 号同为 8 cm 阶高，踏深缩短到 15 cm
conda run -n bpx-sim2sim python scripts/sim2sim.py \
  --config configs/sim2sim/bpx_mixed.toml --stair-level 5 \
  --no-gamepad --command 0.5 0 0 --viewer

# 直接在方块路线上出生
conda run -n bpx-sim2sim python scripts/sim2sim.py \
  --config configs/sim2sim/bpx_mixed.toml --terrain-section blocks \
  --no-gamepad --command 0.5 0 0 --viewer
```

窗口中的 `terrain region` 和 CSV 列 `terrain_region` 会显示当前所在路段，例如 `LEVEL 0 / FLAT`、`STAIRS 1 / APPROACH`、`COMPLEX / BLOCKS`。综合场地打开时会显示路段标签。

## 窗口和记录

| TOML 的 `[visualization]` 项 | 命令行 | 默认行为 |
| --- | --- | --- |
| `overlay` | `--no-overlay` | 显示状态、控制器、策略文件名、机身高度、离地间隙、速度、接触和动作力矩峰值 |
| `follow_camera` | `--no-follow-camera` | 跟随机身 |
| `torque_plot` | `--torque-plot` / `--no-torque-plot` | 随主窗口打开 12 关节力矩图 |
| `velocity_plot` | `--velocity-plot` / `--no-velocity-plot` | 默认关闭，可打开 vx、vy、wz 对比和误差 |
| `torque_window`、`velocity_window` | `--torque-window`、`--velocity-window` | 默认 10 秒，可选 1–30 秒 |

`--no-viewer` 同时关闭 TOML 配置的图。命令行显式开启的曲线可独立运行。Tk 不可用时，主窗口模式会报告并跳过对应图。曲线窗口的 **Pause display** 只冻结显示，**Save visible CSV** 导出当前可见样本。关闭曲线窗口后仿真继续。

### 判读一次闭环

先看终端的策略路径、策略 PD 和 `status`，再查 `x_m` 和按 vx、vy、wz 排列的 `rmse`。状态机下，汇总误差包含等待和起身阶段，按当时的有效指令计算。比较稳定行走时，在 CSV 中筛选 `controller=policy` 且 `command_vx` 已达到目标的区间。结合 `terrain_region`、`base_x`、`base_y`、`tilt` 与逐足法向力确认经过了哪些路段。综合场地中，横向偏离通道也可能显示返回平地。`completed` 仅表示达到设定时长。

### 鼠标拖动外力

MuJoCo 窗口打开后默认选中机身。按住 **Ctrl 并用鼠标右键拖动** 即可对当前选中部件施加外力，松开鼠标后外力归零；双击其他部件可切换拖动对象。外力为弹簧力，大小随拖动位移线性增加（`k = 200 N/m`，最大 `200 N`），在选中点施加并产生对应力矩。窗口中的橙色箭头显示外力方向和相对大小，状态栏 `drag force` 显示力的大小、世界系 x/y/z 分量和受力部件。Ctrl + 左键拖动属于 MuJoCo 自带的旋转扰动，不施加本外力。

当前 CSV 未记录拖动外力。做扰动对照时，请另记施力时段、选中部件和窗口读数。

### 曲线与物理步日志

力矩图显示 `mj_step` 后按策略关节顺序读取的 `qfrc_actuator`，单位 N·m。±28 虚线只提示高负载，实际限幅取自控制配置。速度图用状态机处理后的有效指令与机体系实测值比较，显示窗口内的 RMSE。此处按物理步采样，终端汇总仍按原策略步统计。

图形队列满时丢弃显示样本并计数。要完整记录，请用 `--log 新文件.csv`。程序自动创建父目录，拒绝覆盖已有文件。日志每个物理步写一行，包含仿真时间、模式、控制器、模型、地形、指令、机体系速度、位置、高度、倾角、接触足数和每关节的角度、速度、目标角度、动作与实际力矩。当前模型每秒约 200 行，长时间测试请留意磁盘占用。

CSV 末尾的 `fl_normal_force_n`、`fr_normal_force_n`、`hl_normal_force_n`、`hr_normal_force_n` 依次为左前、右前、左后、右后各足与地面的法向力之和，单位 N。原 `feet_contact` 仍按几何接触计数。在平地可选取起身后的稳定行走区间，统计各足超过 1 N 的帧占比和各足力之和占四足总和的比例。坡面法向力和训练时世界系竖直分量方向不同。
