"""
train.py — Retrain and save the best dropout prediction model.
Saves artifacts to models/dropout_model.pkl.
"""
import sys
import pickle
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.loader import load_data, prepare_data, get_stats
from src.models import DropoutClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "dropout_model.pkl"


def train_and_save():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load and prepare data
    df = load_data()
    df = prepare_data(df)
    stats = get_stats(df)
    logger.info(f"Loaded {stats['n_students']} students, {stats['n_features']} features")

    # Train and compare models
    classifier = DropoutClassifier()
    best_f1, best_model, best_result = 0, None, None

    for name in ["random_forest", "lightgbm"]:
        result = classifier.train(df, model_name=name)
        logger.info(
            f"[{name}] Accuracy={result['accuracy']:.1%}  "
            f"F1(macro)={result['f1_macro']:.1%}  "
            f"F1(weighted)={result['f1_weighted']:.1%}"
        )
        if result["f1_macro"] > best_f1:
            best_f1, best_model, best_result = result["f1_macro"], name, result

    logger.info(f"Best model: {best_model} (F1={best_f1:.1%})")

    # Retrain best model on full data for final save
    classifier.train(df, model_name=best_model)

    feature_cols = [c for c in df.columns if c not in ["outcome", "label", "G3"]]

    # Save model + scaler + feature columns
    obj = {
        "model": classifier.model,
        "scaler": classifier.scaler,
        "feature_cols": feature_cols,
        "best_model": best_model,
        "metrics": {
            "accuracy": best_result["accuracy"],
            "f1_macro": best_result["f1_macro"],
            "f1_weighted": best_result["f1_weighted"],
        },
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(obj, f)

    logger.info(f"Saved model to {MODEL_PATH}")
    return best_model, best_result


if __name__ == "__main__":
    model, result = train_and_save()
    print(f"\n{'=' * 50}")
    print(f"  Training complete — best model: {model}")
    print(f"  Accuracy   : {result['accuracy']:.1%}")
    print(f"  F1 (macro) : {result['f1_macro']:.1%}")
    print(f"  F1 (wt'd)  : {result['f1_weighted']:.1%}")
    print(f"  Saved to   : {MODEL_PATH}")
    print(f"{'=' * 50}")
