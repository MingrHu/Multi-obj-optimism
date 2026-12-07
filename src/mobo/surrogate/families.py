"""DOE 协议模型编号与历史训练入口下标的对应关系。"""

# 外部协议和训练入口的编号均已被调用方使用，两者独立。
TRAINING_DISPATCH = {
    0: (2, "PRG"),
    1: (3, "SVR"),
    2: (4, "RF"),
    3: (0, "KM"),
    4: (1, "DNN"),
}
MODEL_FAMILIES = {index: family for index, (_, family) in TRAINING_DISPATCH.items()}
MODEL_INDICES = {family: index for index, family in MODEL_FAMILIES.items()}
