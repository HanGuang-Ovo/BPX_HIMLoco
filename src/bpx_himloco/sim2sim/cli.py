"""读取 MuJoCo 命令行，保留位置参数和 TOML 两种启动方式。"""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys

import numpy as np

from ..runtime.policy import load_policy, verify
from ..runtime.gamepad import (
    BTN_TL,
    BTN_TR,
    GamepadCommandSource,
    GamepadMapping,
    enumerate_gamepads,
    select_gamepad,
)
from .config import COMPLEX_TERRAIN_KINDS, DEFAULT_CONFIG, TERRAINS, load_config, mixed_config
from .runner import run


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="BPX HIM 在 MuJoCo 中的闭环测试",
                                     argument_default=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, help="TOML 配置，无模型参数时默认 configs/sim2sim/bpx_flat.toml")
    parser.add_argument("policy", type=Path, nargs="?", default=None, help="覆盖配置中的 ONNX 策略路径")
    parser.add_argument("--policy", dest="policy_override", type=Path, help="覆盖 TOML 中的策略路径")
    parser.add_argument("--log", type=Path, help="逐物理步写入新的 CSV 文件")
    parser.add_argument("--overlay", action=argparse.BooleanOptionalAction, help="显示窗口状态信息")
    parser.add_argument("--follow-camera", action=argparse.BooleanOptionalAction, help="相机跟随机身")
    parser.add_argument("--torque-plot", action=argparse.BooleanOptionalAction, help="显示 12 关节实际力矩")
    parser.add_argument("--velocity-plot", action=argparse.BooleanOptionalAction, help="显示指令与实际速度")
    parser.add_argument("--torque-window", type=float, help="力矩曲线滚动秒数（1–30）")
    parser.add_argument("--velocity-window", type=float, help="速度曲线滚动秒数（1–30）")
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, help="核对导出的 PyTorch 测试向量")
    parser.add_argument("--viewer", action=argparse.BooleanOptionalAction, help="打开 MuJoCo 可视化窗口")
    parser.add_argument("--seconds", "--duration", type=float, help="仿真时长，单位秒")
    parser.add_argument("--command", type=float, nargs=3, metavar=("VX", "VY", "WZ"))
    parser.add_argument("--terrain", choices=TERRAINS)
    parser.add_argument("--difficulty", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--complex-scale", type=float, help="综合地形复杂路线高度倍率，0.25–2.0")
    parser.add_argument("--complex-sections", nargs="+", choices=COMPLEX_TERRAIN_KINDS,
                        help="综合地形启用的复杂路线列表")
    parser.add_argument("--step-heights", nargs="+", type=float, metavar="METRES",
                        help="综合地形楼梯各等级单级高度，递增排列")
    spawn = parser.add_mutually_exclusive_group()
    spawn.add_argument("--stair-level", type=int, metavar="N",
                       help="在综合地形第 N 级楼梯通道前方出生（从 1 开始）")
    spawn.add_argument("--terrain-section", choices=COMPLEX_TERRAIN_KINDS,
                       help="在综合地形指定复杂路线前方出生")
    parser.add_argument("--list-gamepads", action="store_true", default=False, help="列出检测到的游戏手柄后退出")
    parser.add_argument("--gamepad", action=argparse.BooleanOptionalAction, help="用 Linux 游戏手柄实时生成速度指令")
    gamepad_selection = parser.add_mutually_exclusive_group()
    gamepad_selection.add_argument("--gamepad-device", type=Path, help="显式指定 /dev/input/eventN")
    gamepad_selection.add_argument("--gamepad-index", type=int, help="选择 --list-gamepads 输出的设备序号")
    parser.add_argument("--gamepad-deadzone", type=float, help="摇杆死区（默认 0.1）")
    parser.add_argument("--gamepad-max-vx", type=float, help="前后最大速度 m/s")
    parser.add_argument("--gamepad-max-vy", type=float, help="横向最大速度 m/s")
    parser.add_argument("--gamepad-max-wz", type=float, help="最大偏航角速度 rad/s")
    parser.add_argument("--gamepad-vx-axis", type=int, help="vx 对应的 Linux ABS 轴（默认 1/ABS_Y）")
    parser.add_argument("--gamepad-vy-axis", type=int, help="vy 对应的 Linux ABS 轴（默认 0/ABS_X）")
    parser.add_argument("--gamepad-wz-axis", type=int, help="wz 对应的 Linux ABS 轴（默认 3/ABS_RX）")
    parser.add_argument("--gamepad-vx-sign", type=float, choices=(-1.0, 1.0),
                        help="vx 轴方向（默认 -1）")
    parser.add_argument("--gamepad-vy-sign", type=float, choices=(-1.0, 1.0),
                        help="vy 轴方向（默认 -1）")
    parser.add_argument("--gamepad-wz-sign", type=float, choices=(-1.0, 1.0),
                        help="wz 轴方向（默认 -1）")
    parser.add_argument("--gamepad-deadman", action=argparse.BooleanOptionalAction,
                        help=f"仅按住 LB（Linux 按钮码 {BTN_TL}）时接受非零指令")
    supervision = parser.add_mutually_exclusive_group()
    supervision.add_argument("--supervisor", dest="direct_policy", action="store_false",
                             help="启用起身/行走状态机（默认已启用，保留旧命令兼容）")
    supervision.add_argument("--direct-policy", action="store_true",
                             help="跳过起身，站立出生并直接执行策略；用于旧命令兼容/对拍")
    parser.add_argument("--auto-init", action=argparse.BooleanOptionalAction,
                        help="自动触发起身（无手柄时默认自动；手柄模式下可跳过 RB 等待）")
    parser.add_argument("--realtime", action=argparse.BooleanOptionalAction, help="按真实时间运行")
    cli = parser.parse_args(argv)
    if cli.list_gamepads:
        return parser, cli

    if cli.policy is not None and hasattr(cli, "policy_override"):
        parser.error("位置参数与 --policy 只能指定一个")
    # 旧命令只传模型时不引入 TOML 的手柄或窗口设置。显式参数始终优先。
    path = getattr(cli, "config", DEFAULT_CONFIG if cli.policy is None else None)
    try:
        options = load_config(path)
    except (OSError, ValueError) as exc:
        parser.error(f"配置 {path} 加载失败，{exc}")
    # 直接策略只接受固定指令，显式冲突的命令行开关仍然报错。
    if getattr(cli, "direct_policy", options["direct_policy"]):
        options.update(gamepad=False, auto_init=False)
    if hasattr(cli, "gamepad_device") or hasattr(cli, "gamepad_index"):
        if getattr(cli, "gamepad", True) is False:
            parser.error("--no-gamepad 不能与手柄设备或序号同时指定")
        options.update(gamepad=True, gamepad_device=None, gamepad_index=None)
    elif hasattr(cli, "command"):
        options["gamepad"] = False
    options.update({key: value for key, value in vars(cli).items() if value is not None})
    if "policy_override" in options:
        options["policy"] = options.pop("policy_override")
    # TOML 的曲线开关跟随 viewer，命令行仍可单独开启一个曲线窗口。
    for kind in ("torque", "velocity"):
        key = f"{kind}_plot"
        if not options["viewer"] and not hasattr(cli, key):
            options[key] = False
        if not 1 <= options[f"{kind}_window"] <= 30:
            parser.error(f"{kind}_window 须在 1 到 30 秒之间")
    if options["policy"] is None:
        parser.error("请在 [paths] 中设置 policy 或通过命令行指定 ONNX 文件")
    if options["terrain"] not in TERRAINS or not 0 <= options["difficulty"] <= 1 or options["seed"] < 0:
        parser.error(f"terrain.kind 须为 {TERRAINS} 之一，difficulty 在 [0,1] 内，seed 非负")
    try:
        options["mixed"] = mixed_config(options)
    except ValueError as exc:
        parser.error(str(exc))
    if hasattr(cli, "stair_level"):
        if options["terrain"] != "mixed":
            parser.error("--stair-level 需要 --terrain mixed")
        from .terrain import stair_lanes
        lanes = stair_lanes(options["mixed"])
        if not 1 <= cli.stair_level <= len(lanes):
            parser.error(f"--stair-level 必须在 1 到 {len(lanes)} 之间")
        options["spawn_y"] = lanes[cli.stair_level - 1].y
    if hasattr(cli, "terrain_section"):
        if options["terrain"] != "mixed":
            parser.error("--terrain-section 需要 --terrain mixed")
        from .complex_terrain import complex_lanes
        lane = next((lane for lane in complex_lanes(options["mixed"]) if lane.kind == cli.terrain_section), None)
        if lane is None:
            parser.error("--terrain-section 需要在地形 complex_sections 中启用对应路线")
        options["spawn_y"] = lane.y
    args = argparse.Namespace(**options)
    args.config = path
    args.no_realtime = not args.realtime
    if not np.isfinite([args.seconds, *args.command]).all() or args.seconds <= 0:
        parser.error("仿真时长须为正，时长和指令须为有限数")
    if not 0 <= args.gamepad_deadzone < 1 or (args.gamepad_index is not None and args.gamepad_index < 0):
        parser.error("手柄死区须在 [0,1) 内，设备序号须非负")
    for axis in ("vx", "vy", "wz"):
        maximum = getattr(args, f"gamepad_max_{axis}")
        if not math.isfinite(maximum) or maximum < 0:
            parser.error(f"gamepad.max_{axis} 须为非负有限数")
        if not 0 <= getattr(args, f"gamepad_{axis}_axis") <= 63 or getattr(args, f"gamepad_{axis}_sign") not in (-1, 1):
            parser.error(f"gamepad 的 {axis} 轴编号须为 0–63，方向须为 -1 或 1")
    if args.direct_policy and (args.gamepad or args.auto_init):
        parser.error("--direct-policy 不能与手柄或 --auto-init 同用")
    return parser, args


def main(argv=None):
    parser, args = _parse_args(argv)
    if args.list_gamepads:
        devices = enumerate_gamepads()
        if not devices:
            print("没有找到 Linux input 游戏手柄。")
            return 1
        for index, device in enumerate(devices):
            print(f"[{index}] {device.label}")
        return 0
    if args.config:
        print("SIM2SIM 配置", args.config)
    print("ONNX 策略", args.policy)
    if not args.policy.is_file():
        parser.error(f"找不到策略 {args.policy}，请检查 paths.policy 或先运行 scripts/export_policy.py")
    if not args.mjcf.is_file():
        parser.error(f"找不到机器人模型 {args.mjcf}，请检查 paths.mjcf")
    if args.verify and not args.policy.with_suffix(".npz").is_file():
        parser.error("验证需要与 ONNX 同名的 .npz 文件，可用 --no-verify 关闭")
    session = load_policy(args.policy)
    if args.verify:
        print("PyTorch 与 ONNX 最大绝对差", verify(session, args.policy))

    gamepad_context = nullcontext(None)
    if args.gamepad:
        try:
            device = select_gamepad(args.gamepad_device, args.gamepad_index)
        except (RuntimeError, ValueError) as exc:
            print(f"手柄错误：{exc}", file=sys.stderr)
            return 1
        mapping = GamepadMapping(
            vx_axis=args.gamepad_vx_axis,
            vy_axis=args.gamepad_vy_axis,
            wz_axis=args.gamepad_wz_axis,
            vx_sign=args.gamepad_vx_sign,
            vy_sign=args.gamepad_vy_sign,
            wz_sign=args.gamepad_wz_sign,
        )
        gamepad_context = GamepadCommandSource(
            device=device,
            maximum_command=(args.gamepad_max_vx, args.gamepad_max_vy, args.gamepad_max_wz),
            deadzone=args.gamepad_deadzone,
            mapping=mapping,
            deadman_button=BTN_TL if args.gamepad_deadman else None,
            init_button=BTN_TR if not args.direct_policy else None,
        )

    try:
        with gamepad_context as gamepad:
            source_label = f"gamepad ({gamepad.device.label})" if gamepad is not None else "fixed"
            print(
                f"BPX HIM sim2sim: source={source_label}, command={list(args.command)}, "
                f"terrain={args.terrain}, supervisor={'off' if args.direct_policy else 'on'}"
            )
            if gamepad is not None and not args.auto_init:
                print(f"控制流程：机器人以趴姿等待；按下 RB（Linux 按钮码 {BTN_TR}）启动起身。")
            if gamepad is not None:
                print("左摇杆：前后/横移；右摇杆水平：转向；松开摇杆：减速站立。")
            if args.direct_policy:
                command_source = None
                init_request_source = None
            else:
                command_source = gamepad.read if gamepad is not None else None
                init_request_source = (
                    (lambda: True) if (args.auto_init or gamepad is None)
                    else gamepad.consume_init_request
                )
            result = run(args, session, command_source=command_source,
                         init_request_source=init_request_source)
            print(json.dumps(result, allow_nan=False))
    except OSError as exc:
        if exc.filename or not args.gamepad:
            print(f"仿真文件或设备错误：{exc}", file=sys.stderr)
            return 1
        print(f"手柄错误：{exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        if not args.gamepad:
            raise
        print(f"手柄错误：{exc}", file=sys.stderr)
        print("请检查设备节点、轴编号以及 /dev/input/event* 的读取权限。", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(f"仿真运行失败：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
