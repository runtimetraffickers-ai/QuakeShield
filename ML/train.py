from pathlib import Path
import joblib
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from data import load_data
from preprocessing import preprocessor, numerical_cols, categorical_cols, binary_cols


def save_model(model, X_train):
    choices = {}
    for col in categorical_cols + binary_cols:
        choices[col] = sorted(X_train[col].dropna().unique().tolist())

    limits = {}
    for col in numerical_cols:
        values = X_train[col]
        if col == "age_building":
            values = values[values != 999]
        limits[col] = [int(values.min()), int(values.max())]

    examples = X_train[X_train["age_building"] != 999].dropna()
    bundle = {
        "model": model,
        "choices": choices,
        "limits": limits,
        "example": examples.iloc[0].to_dict()
    }

    folder = Path(__file__).resolve().parent.parent / "backend"
    folder.mkdir(exist_ok=True)
    file = folder / "model.joblib"
    joblib.dump(bundle, file, compress=3)

    saved = joblib.load(file)
    print("Example prediction", saved["model"].predict(examples.head(1))[0])


def train():
    X_train, X_test, y_train, y_test = load_data()
    print(y_train.value_counts())

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    baseline = DummyClassifier(strategy="most_frequent")
    scores = cross_val_score(baseline, X_train, y_train, cv=cv, scoring="f1_macro")
    print("Baseline macro F1", scores.mean())

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(n_estimators=40, random_state=42))
    ])

    params = {
        "model__max_depth": [12, 18],
        "model__class_weight": [None, "balanced"]
    }

    grid = GridSearchCV(pipeline, params, cv=cv, scoring="f1_macro", n_jobs=2)
    grid.fit(X_train, y_train)

    print("Best settings", grid.best_params_)
    print("Best CV macro F1", grid.best_score_)

    model = grid.best_estimator_
    y_pred = model.predict(X_test)

    print("Accuracy", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, digits=4))
    print(confusion_matrix(y_test, y_pred))

    save_model(model, X_train)


if __name__ == "__main__":
    train()
