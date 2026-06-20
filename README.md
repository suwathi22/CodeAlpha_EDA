# CodeAlpha_EDA — Task 2: Exploratory Data Analysis

## Dataset
Synthetic Titanic dataset (891 passengers) generated with realistic survival probabilities.

## What it does
- Shape, types, missing value audit
- Univariate stats (survival rate, sex, class, age, fare, embarkation)
- Bivariate & multivariate analysis (Class×Sex heatmap, family size)
- Feature engineering: AgeGroup, FamilySize, IsAlone, FareBand
- Correlation matrix

## Run
```bash
python task2_eda.py
```

## Key Insights
- Women survived at 74% vs 36% for men
- 1st class: 74% survival | 3rd class: 39%
- Children had the highest survival probability
- Higher fare → significantly higher survival rate
