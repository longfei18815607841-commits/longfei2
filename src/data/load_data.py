
from pathlib import Path
import pandas as pd


# 1. 获取项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2] 

# 2. 获取原始数据文件夹
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def load_secom():
    """
    读取 SECOM 半导体制造数据集。

    返回：
        X: 制造过程特征数据
        y: 产品质量标签
        data: 合并后的完整数据
    """

    # 3. 获取数据文件路径
    feature_path = RAW_DATA_DIR / "secom.data"
    label_path = RAW_DATA_DIR / "secom_labels.data"

    # 4. 检查文件是否存在
    if not feature_path.exists():
        raise FileNotFoundError(f"找不到特征文件: {feature_path}")

    if not label_path.exists():
        raise FileNotFoundError(f"找不到标签文件: {label_path}")

    # 5. 读取制造过程特征
    X = pd.read_csv(
        feature_path,
        sep=r"\s+",
        header=None,
        engine="python"
    )

    # 6. 读取产品标签
    labels = pd.read_csv(
        label_path,
        sep=r"\s+",
        header=None,
        engine="python"
    )

    # 7. 处理标签文件中的时间信息
    if labels.shape[1] == 3:
        timestamp = (
            labels.iloc[:, 0].astype(str)
            + " "
            + labels.iloc[:, 1].astype(str)
        )
    elif labels.shape[1] == 2:
        timestamp = labels.iloc[:, 0].astype(str)
    else:
        raise ValueError(
            f"标签文件列数异常: {labels.shape[1]}"
        )

    # 8. 提取原始标签
    raw_y = pd.to_numeric(labels.iloc[:, -1], errors="raise")

    # 9. 检查标签是否合法
    if not set(raw_y.unique()).issubset({-1, 1}):
        raise ValueError("发现不符合预期的标签值")

    # 10. 将标签转换为 0 和 1
    # -1: Pass -> 0
    #  1: Fail -> 1
    y = raw_y.map({-1: 0, 1: 1}).astype("int64")
    y.name = "target"

    # 11. 检查特征和标签的样本数量
    if len(X) != len(y):
        raise ValueError(
            f"样本数量不一致: X={len(X)}, y={len(y)}"
        )

    # 12. 为特征添加列名
    X.columns = [
        f"sensor_{i:03d}"
        for i in range(1, X.shape[1] + 1)
    ]

    # 13. 合并特征、时间和标签
    data = X.copy()

    data.insert(
        0,
        "timestamp",
        timestamp.reset_index(drop=True)
    )

    data["target"] = y.reset_index(drop=True)

    return X, y, data


# 14. 直接运行本文件时，执行下面的代码
if __name__ == "__main__":

    X, y, data = load_secom()

    print("=" * 50)
    print("SECOM 半导体制造数据读取成功")
    print("=" * 50)

    print("特征数据形状:", X.shape)
    print("标签数据形状:", y.shape)
    print("完整数据形状:", data.shape)

    print("\n标签分布:")
    print(
        y.value_counts()
        .sort_index()
        .rename(index={0: "Pass", 1: "Fail"})
    )

    print("\n特征缺失值总数:")
    print(X.isna().sum().sum())

    print("\n前五条样本（展示前几个特征）:")
    print(data.iloc[:5, :8])
