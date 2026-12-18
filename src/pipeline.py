"""Feature encoding and the two models being compared."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X) -> ColumnTransformer:
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_steps, numeric),
        ("cat", categorical_steps, categorical),
    ])


def make_models(seed: int = 42, class_weight=None) -> dict:
    """class_weight="balanced" makes rare positive cases count more during training."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed, class_weight=class_weight),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1,
                                                class_weight=class_weight),
    }


def build_pipeline(model, X) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(X)), ("model", model)])
