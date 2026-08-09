"""
src/pipeline.py — Student Dropout Prediction Pipeline
"""
from .loader import load_data, prepare_data, get_stats
from .models import DropoutClassifier


class DropoutPipeline:
    def __init__(self):
        self.classifier = DropoutClassifier()

    def run(self) -> dict:
        df = load_data()
        df = prepare_data(df)
        stats = get_stats(df)

        print(f"\n{'─' * 50}")
        print("  Training dropout prediction classifiers...")
        print(f"{'─' * 50}")

        best_f1, best_model, best_result = 0, None, None
        for name in ["random_forest", "lightgbm"]:
            r = self.classifier.train(df, model_name=name)
            print(f"  {name:<22} Acc={r['accuracy']:.1%} "
                  f"F1={r['f1_macro']:.1%}")
            if r["f1_macro"] > best_f1:
                best_f1, best_model, best_result = r["f1_macro"], name, r

        print(f"{'─' * 50}")
        print(f"  Best: {best_model} (F1={best_f1:.1%})")
        self.classifier.train(df, model_name=best_model)

        return {"n_students": stats["n_students"], "best_model": best_model,
                 "best_result": best_result, "stats": stats}
