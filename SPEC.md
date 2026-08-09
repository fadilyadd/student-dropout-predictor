# Student Dropout Risk Predictor

## Overview

Predict which students are at risk of dropping out based on demographic, social, and academic factors. Multi-class classification into dropout/warning/success categories.

## Dataset

**Source**: [UCI Student Performance (Portuguese)](https://archive.ics.uci.edu/dataset/337)
- 649 students from a Portuguese secondary school
- 30 features: demographics, family background, study habits, grades
- Target: binary dropout (from G3 grade) or multi-class (pass/warning/fail)
- Grades G1, G2, G3 (period 1, 2, 3 — predict at G1/G2 to prevent dropout)

## Objective

- Multi-class classification: dropout / graduate / enrolled
- Feature importance: identify key risk factors for dropout
- Early warning system: predict using only G1 data (before student fails)
- Deploy as API for student advisors

## Tech Stack

- Python 3.11, scikit-learn, pandas, numpy
- lightgbm, xgboost, random_forest
- matplotlib, seaborn
- FastAPI

## Run

```bash
pip install -r requirements.txt
python demo.py
```
