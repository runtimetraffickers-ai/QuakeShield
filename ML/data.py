

import pandas as pd
from sklearn.model_selection import train_test_split


def load_data():
    df = pd.read_csv("../data/csv_building_structure.csv")
    df = df.dropna(subset=["damage_grade"])

    pilot, unused = train_test_split(
        df, train_size=50000, random_state=42, stratify=df["damage_grade"]
    )

    train, _ = train_test_split(
        pilot, test_size=0.2, random_state=42, stratify=pilot["damage_grade"]
    )

    _, test = train_test_split(
        unused, test_size=10000, random_state=42, stratify=unused["damage_grade"]
    )

    drop_cols = [
        "building_id", "vdcmun_id", "ward_id", "damage_grade",
        "count_floors_post_eq", "height_ft_post_eq",
        "condition_post_eq", "technical_solution_proposed"
    ]

    X_train = train.drop(columns=drop_cols)
    X_test = test.drop(columns=drop_cols)

    severe = ["Grade 4", "Grade 5"]
    y_train = train["damage_grade"].isin(severe).astype(int)
    y_test = test["damage_grade"].isin(severe).astype(int)

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()
    print("Training shape", X_train.shape)
    print("Testing shape", X_test.shape)
    print(y_train.value_counts())
