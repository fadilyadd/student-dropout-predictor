#!/usr/bin/env python3
"""demo.py — Student Dropout Risk Predictor"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import DropoutPipeline


def main():
    print("=" * 52)
    print("  STUDENT DROPOUT RISK PREDICTOR")
    print("  Portuguese School — 649 students")
    print("=" * 52)

    pipeline = DropoutPipeline()
    result = pipeline.run()

    r = result["best_result"]
    s = result["stats"]
    print(f"\n[Best Model — {result['best_model']}]")
    print(f"  Students    : {s['n_students']}")
    print(f"  Accuracy    : {r['accuracy']:.1%}")
    print(f"  F1 (macro)  : {r['f1_macro']:.1%}")
    print(f"\n[Per-Class Performance]")
    for cls in ["dropout", "at_risk", "graduate"]:
        rep = r["report"].get(cls, {})
        if rep:
            print(f"  {cls:<10} P={rep['precision']:.1%}  R={rep['recall']:.1%}  F1={rep['f1-score']:.1%}  n={int(rep['support'])}")
    print(f"\n{'=' * 52}")


if __name__ == "__main__":
    main()
