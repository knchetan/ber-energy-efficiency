# Energy Efficiency of Irish Homes

**Which Irish homes waste the most energy, and why?** An analysis of 1.34 million Building Energy Ratings (BERs) from SEAI's national register, using Python, pandas, SciPy and scikit-learn.

Ireland plans to upgrade 500,000 homes to a B2 rating by 2030. This project looks at where that work would make the most difference.

![Energy use by construction era](figures/05_construction_era.png)

## Key findings

| Question | Finding |
|---|---|
| Does construction era matter? | The median pre-1919 home uses **342 kWh/m²/yr (E)**; a home built since 2021 uses **37 (A)**, about 9× less. Only 5.5% of homes built 2001–2010 are A-rated, against 87.5% of those built 2011–2020, in line with the 2011 building regulations. |
| Which building features matter? | An engineered feature, fabric heat loss per m², has the strongest link to energy use (**Spearman ρ = 0.82**). Heat-pump homes have a median of **42**; solid-fuel homes **394**. |
| Do counties differ? | Meath (152) to Mayo (208): a 56-point spread, small next to the 305-point spread between construction eras. |
| Can PCA compress the data? | 8 components keep 80% of the variance and **97.4%** of the predictive performance of the 18 original features. |
| Can a model predict the B2 target? | A Random Forest reaches **macro-F1 0.914** and finds **96%** of homes below B2 on 30,000 test homes. |

![Fabric heat loss vs energy use](figures/07_fabric_heat_loss_hexbin.png)

## The data problems that shaped the results

The raw file has 1,437,664 assessments × 252 columns (1.5 GB). Three problems would each have given wrong answers if the data had been taken at face value:

1. **Hidden missing values.** Placeholder text such as "Please select" and "Unknown" that pandas counts as real data: 74,511 in one column alone.
2. **Two rating scales in one column.** SEAI introduced a new A0–G scale in May 2026. One consistent band was rebuilt from the numeric rating, matching SEAI's own labels 99.98% of the time.
3. **Zeros that aren't missing.** A roof area of 0 means an apartment, not a gap in the data.

Outliers were trimmed at the 99.9th percentile instead of with z-scores, because the data is strongly right-skewed (skewness 2.15). After cleaning, 1,340,017 homes remain (6.8% removed), and every removal is logged in the notebook.

![Missing-values pattern](figures/01_missing_values.png)

## Methods

- **Loading:** `pd.read_csv` with `usecols` (35 of 252 columns), tab-separated, latin-1 encoding.
- **Cleaning:** hidden missing values, scale reconciliation with `pd.cut`, structural zeros, percentile trimming.
- **Feature engineering:** `FabricHeatLossPerM2` = Σ(U-value × area) for walls, roof, floor, windows and doors ÷ total floor area; heat pumps identified as electric systems with efficiency above 100%.
- **Statistics:** medians and IQR (skewed data), Spearman correlation, Kruskal–Wallis test.
- **PCA:** `StandardScaler`, then PCA on 18 numeric features; 8 components for 80% of the variance.
- **Models:** Decision Tree, Random Forest and linear SVM (`LinearSVC`) in a `Pipeline`, tuned with `GridSearchCV` (3-fold `StratifiedKFold`, macro-F1) on a stratified 150,000-home sample (80/20 split) with `class_weight='balanced'`.

| Model | Accuracy | Macro-F1 | Train–test gap |
|---|---|---|---|
| Random Forest | 0.934 | 0.914 | 0.056 |
| Linear SVM | 0.913 | 0.892 | 0.006 |
| Decision Tree | 0.910 | 0.889 | 0.021 |

![Random Forest feature importance](figures/14_feature_importance.png)

**Caveat:** a BER is calculated by SEAI's DEAP software from many of the same inputs the models use, so high scores are expected. The value of the models is in what they rely on: window U-value, fabric heat loss and heating efficiency matter most, and county adds almost nothing (0.6%).

## Limitations

- Assessed homes only: a BER is issued when a home is built, sold, rented or upgraded with a grant, so not every home is covered.
- A BER is calculated under standard conditions, not measured from actual energy use.
- Feature importance shows association, not cause.

## Repository structure

```
ber-energy-efficiency/
├── notebooks/
│   └── ber_energy_efficiency_analysis.ipynb   # full analysis, with outputs
├── figures/                                   # all 15 figures from the notebook
├── report/                                    # written report (PDF)
├── presentation/                              # slides (PDF)
├── requirements.txt
└── README.md
```

## How to run

1. Register for the [SEAI National BER Research Tool](https://ndber.seai.ie/BERResearchTool/) and download the full dataset (`BERPublicsearch.txt`). The data is not included here because of its size (1.5 GB).
2. Install the requirements: `pip install -r requirements.txt`
3. The notebook was written for Google Colab and reads the data from Google Drive. To run it locally, remove the `drive.mount` cells and set `PROJECT_DIR` to the folder that holds the data file.

The notebook's saved outputs mean you can read every result without running it.

## Data source and licence

Data: Sustainable Energy Authority of Ireland (SEAI), National BER Research Tool, released under [Creative Commons Attribution 4.0](https://data.gov.ie/dataset/ber-research-tool).

## About

Built by **Chetan Koppula Naga** for the Programming for Data Analysis module (MSc Data Analytics, Dublin Business School, December 2026).
