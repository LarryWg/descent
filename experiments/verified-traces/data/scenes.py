"""Train-only, authored fictional app data (no benchmark/native fixtures)."""

# (neutral fake domain, labels EN/ZH, three bilingual objects, synthetic metadata)
DOMAINS = (
    ("quarry_demo", ("Quarry exhibit", "采石场展览"), (
        ("Granite shard", "花岗岩碎片", "sample mass: 12 g"),
        ("Basalt pebble", "玄武岩卵石", "sample mass: 7 g"),
        ("Slate tile", "板岩片", "sample mass: 21 g"),
    )),
    ("tide_demo", ("Tide exhibit", "潮汐展览"), (
        ("Coral model", "珊瑚模型", "display depth: 4 m"),
        ("Shell model", "贝壳模型", "display depth: 9 m"),
        ("Kelp model", "海藻模型", "display depth: 3 m"),
    )),
    ("pigment_demo", ("Pigment viewer", "颜料查看器"), (
        ("Ochre swatch", "赭石色卡", "swatch code: O7"),
        ("Indigo swatch", "靛蓝色卡", "swatch code: I2"),
        ("Crimson swatch", "深红色卡", "swatch code: C8"),
    )),
    ("weaving_demo", ("Weaving exhibit", "织物展览"), (
        ("Linen sample", "亚麻样品", "warp count: 54"),
        ("Wool sample", "羊毛样品", "warp count: 78"),
        ("Hemp sample", "大麻纤维样品", "warp count: 41"),
    )),
    ("steam_demo", ("Steam exhibit", "蒸汽展览"), (
        ("Valve model", "阀门模型", "display tag: V4"),
        ("Wheel model", "轮子模型", "display tag: W2"),
        ("Gear model", "齿轮模型", "display tag: G7"),
    )),
    ("dune_demo", ("Dune exhibit", "沙丘展览"), (
        ("Crescent model", "新月形沙丘模型", "display height: 4 cm"),
        ("Star model", "星形沙丘模型", "display height: 13 cm"),
        ("Dome model", "穹形沙丘模型", "display height: 6 cm"),
    )),
)
EFFECTS = ("NAVIGATE", "READ", "MUTATE")
