"""BPX 六类地形生成器。地形占比和尺寸读取 YAML 的 terrain 分组。"""
import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg


def make_terrain_generator(terrain):
    """DreamWaQ 风格的地形生成器（按 BPX 尺寸缩放）。

    包含崎岖（random_rough）、离散方块（boxes）、上下台阶（pyramid stairs）
    与坡面（slope，默认最大约 22°），行数为课程难度等级数。
    """
    ratios = terrain["proportions"]
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=terrain["levels"],
        num_cols=terrain["columns"],
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        curriculum=True,
        use_cache=False,
        sub_terrains={
            "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=ratios[0], noise_range=tuple(terrain["rough_height"]), noise_step=0.01, border_width=0.25
            ),
            "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=ratios[1], grid_width=terrain["box_width"],
                grid_height_range=tuple(terrain["box_height"]), platform_width=2.0
            ),
            "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
                proportion=ratios[2],
                step_height_range=tuple(terrain["stair_height"]),
                step_width=terrain["stair_width"],
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
            "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=ratios[3],
                step_height_range=tuple(terrain["stair_height"]),
                step_width=terrain["stair_width"],
                platform_width=3.0,
                border_width=1.0,
                holes=False,
            ),
            "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=ratios[4], slope_range=tuple(terrain["slope"]), platform_width=2.0, border_width=0.25
            ),
            "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                proportion=ratios[5], slope_range=tuple(terrain["slope"]), platform_width=2.0, border_width=0.25
            ),
        },
    )
