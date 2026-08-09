# Student Dropout Risk Predictor

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0-green.svg)](https://lightgbm.readthedocs.io/)

> Predict which students are at risk of dropping out based on demographic, social, and academic factors. Multi-class classification into dropout / at-risk / graduate.

## Dataset

**Source**: [UCI Student Performance (Portuguese)](https://archive.ics.uci.edu/dataset/337) — via Kaggle
- 649 students from a Portuguese secondary school
- 30 features: demographics, family background, study habits, grades
- **Multi-class target**: dropout (G3=0), at-risk (G3<10), graduate (G3>=10)
- Distribution: 84.6% graduate, 13.1% at-risk, 2.3% dropout

## Quick Start

```bash
pip install -r requirements.txt
python demo.py
```

## Results

```
Model              Accuracy    F1 (macro)
-----------------------------------------
Random Forest         89.2%      67.6%
LightGBM ★            89.2%      68.5%

Best: LightGBM  Acc=89.2%, F1=68.5%
```

## Key Risk Factors

- G1/G2 grades — most predictive of dropout
- Number of past failures
- Study time vs free time ratio
- Parental education level (Medu, Fedu)
- Internet access at home

## Project Structure

```
student-dropout-predictor/
├── demo.py
├── requirements.txt
├── src/
│   ├── loader.py
│   ├── models.py
│   └── pipeline.py
└── data/
    └── student-por.csv
```

## License

MIT
