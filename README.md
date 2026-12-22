# Industrial Predictive Maintenance

This project predicts machine failure risk from sensor data, so that maintenance can be planned before a breakdown. It is built with scikit-learn and has a Streamlit dashboard. One shared pipeline is used to train a separate model for each dataset.

## 1. Datasets

| Dataset           | Data type |  Rows  | Inputs | Target            | Positive class |
|:------------------|:---------:|:------:|:------:|:------------------|:--------------:|
| AI4I 2020         | Synthetic | 10,000 |   6    | Machine failure   |     3.39%      |
| AI4I failure type | Synthetic |  306   |   6    | HDF, OSF, PWF, TWF |   4 classes    |
| SCANIA trucks     |   Real    | 11,775 |  113   | Component repair  |      9.6%      |
| Food tunnel       | Simulated | 38,879 |   3    | Tunnel failure    |     13.9%      |

**Sources:** [AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) | [SCANIA Component X](https://researchdata.se/en/catalogue/dataset/2024-34) | [Food Manufacturing](https://data.mendeley.com/datasets/vp5dxpm3s4/1)

For SCANIA, a 50% stratified sample of trucks is used, with the last sensor readout of each truck.

Columns that reveal the answer are removed to prevent target leakage, such as the failure type columns in AI4I and `time_step` in SCANIA.

## 2. Preprocessing

The data is split into 80% train and 20% test, stratified by the target. All preprocessing is inside the Pipeline, so it learns only from training data.

| Column type | Missing values | Transformation   |
|:------------|:--------------:|:----------------:|
| Numeric     |     Median     | `StandardScaler` |
| Text        | Most frequent  | `OneHotEncoder`  |

The failure type model also uses three new features: power, temperature difference and strain.

## 3. Model comparison

Four models were compared with 5-fold stratified cross-validation on the training data. The scores are F1 (macro F1 for failure type), and the best score for each dataset is in bold.

| Model               |   AI4I    | Failure type |  SCANIA   |   Food    |
|:--------------------|:---------:|:------------:|:---------:|:---------:|
| Dummy baseline      |   0.000   |    0.129     |   0.000   |   0.000   |
| Logistic Regression |   0.235   |    0.942     | **0.252** |   0.261   |
| Decision Tree       |   0.621   |    0.944     |   0.165   |   0.997   |
| Random Forest       | **0.660** |  **0.976**   |   0.104   | **0.998** |

Random Forest was best on three of the four tasks, so it was selected for tuning.

## 4. Hyperparameter tuning

`GridSearchCV` tested 36 combinations with 5 folds, which is 180 fits per dataset. The best settings were:

| Hyperparameter     |   AI4I   | Failure type |  SCANIA  |   Food   |
|:-------------------|:--------:|:------------:|:--------:|:--------:|
| `n_estimators`     |   300    |     300      |   200    |   300    |
| `max_depth`        |   None   |     None     |    10    |   None   |
| `min_samples_leaf` |    1     |      1       |    3     |    1     |
| `class_weight`     | balanced |   balanced   | balanced | balanced |

Tuning helped most on SCANIA, where Random Forest improved from 0.104 to 0.279.

## 5. Final results

The best model was selected by F1, not accuracy. In AI4I, always predicting "no failure" gives 96.6% accuracy but finds no failures.

| Dataset      | CV F1 |  Test F1  | Test precision | Test recall |
|:-------------|:-----:|:---------:|:--------------:|:-----------:|
| AI4I         | 0.672 | **0.677** |     0.710      |    0.647    |
| Failure type | 0.987 | **0.965** |     0.964      |    0.969    |
| SCANIA       | 0.279 | **0.306** |     0.249      |    0.396    |
| Food         | 0.998 | **0.998** |     0.997      |    0.998    |

The CV and test scores are close, so there is no clear sign of overfitting.

## 6. Conclusion

The same pipeline worked on four different tasks. Scores are high on synthetic and simulated data because the patterns are clean. SCANIA is real data and much harder, so its score is the most realistic one.

**Limitations:** each model works only for its own type of machine, and SCANIA uses half of the trucks.

**Future work:** use all SCANIA trucks, add features that show change over time, and tune the decision threshold.

## 7. How to run

```
pip install -r requirements.txt
streamlit run app.py
```

The trained models are included. To train one again, download the raw data into `data/raw/` and run:

```
python -m src.train ai4i
```

The other names are `ai4i_failure_type`, `scania` and `food`.
