import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, matthews_corrcoef
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


def split_data(X, y, test_size=0.2, seed=42):
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def train_ensemble_detectors(X_train, y_train, l1_ratio=0.5, alpha=1.0, seed=42):
    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, class_weight="balanced", random_state=seed
        ),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            reg_alpha=alpha, reg_lambda=1 - l1_ratio,
            eval_metric="logloss", random_state=seed
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            reg_alpha=alpha, reg_lambda=1 - l1_ratio,
            random_state=seed, verbosity=-1
        ),
        "catboost": CatBoostClassifier(
            iterations=300, depth=6, learning_rate=0.05,
            l2_leaf_reg=1 - l1_ratio, random_seed=seed, verbose=False
        ),
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
    return models


def train_isolation_forest_baseline(X_train, contamination=0.02, seed=42):
    model = IsolationForest(contamination=contamination, random_state=seed)
    model.fit(X_train)
    return model


def evaluate_classifier(model, X_test, y_test):
    preds = model.predict(X_test)
    return {
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "mcc": matthews_corrcoef(y_test, preds),
    }


def evaluate_isolation_forest(model, X_test, y_test):
    raw_preds = model.predict(X_test)
    preds = np.where(raw_preds == -1, 1, 0)
    return {
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "mcc": matthews_corrcoef(y_test, preds),
    }


def evaluate_all(models, iso_model, X_test, y_test):
    results = {name: evaluate_classifier(m, X_test, y_test) for name, m in models.items()}
    results["isolation_forest"] = evaluate_isolation_forest(iso_model, X_test, y_test)
    return results
