# Wisconsin Breast Cancer – ML experiments

Jupyter notebooks that apply several machine learning methods to the two UCI Wisconsin Breast Cancer datasets:

- **Diagnostic (WDBC):** classifies a breast mass as **malignant (M)** or **benign (B)**.
- **Prognostic (WPBC):** predicts whether a cancer **recurs (R)** or not (N), and for recurring cases, the **time to recurrence**.

The repo also includes `wbc.pptx`, an introductory talk on machine learning for a clinical audience. It covers what ML is, how a feed-forward neural network and backpropagation work, the WDBC dataset, the model built in the neural network notebook and how to read a confusion matrix.

## Notebooks

| Notebook | Dataset | Task | Method |
|---|---|---|---|
| [WBCD neural network.ipynb](WBCD%20neural%20network.ipynb) | Diagnostic | M / B classification | Keras feed-forward network |
| [WBCD random forest.ipynb](WBCD%20random%20forest.ipynb) | Diagnostic | M / B classification | Decision tree (visualised), then random forest |
| [WBCP svm.ipynb](WBCP%20svm.ipynb) | Prognostic | Recurrence classification (N / R) | KNN imputation + RBF SVM |
| [WBCP regression.ipynb](WBCP%20regression.ipynb) | Prognostic | Time to recurrence (months) | OLS, XGBoost, k-means target smoothing |

### WBCD neural network
- Uses all 30 features (mean, standard error and "worst" values of 10 nuclear measurements), with robust scaling.
- Splits the data 75/25 into 426 training rows and 143 test rows (`random_state=1`).
- Tries two architectures:
  1. 30 → 20 → 10 → 1 (ReLU, sigmoid output), SGD with MSE loss, 200 epochs
  2. 30 → 20 → 10 → 10 → 10 → 1, Adam with binary cross-entropy, 200 epochs

### WBCD random forest
- First fits a single decision tree to the full dataset and draws it with Graphviz.
- Then fits a random forest (250 trees, `max_depth=5`) on the same robust-scaled 75/25 split as the neural network.

### WBCP svm
- Fills in missing lymph-node values with `KNNImputer` (k=2), then applies robust scaling.
- Splits the data 75/25 (50 test rows) and fits an RBF SVM (`gamma=0.15`).

### WBCP regression
- Keeps only the 47 recurring cases and uses the 10 mean features plus tumour size and lymph-node status.
- Fits a baseline OLS regression (in-sample R² ≈ 0.39) and an XGBoost regressor (1000 trees, 10×3 repeated k-fold CV, MAE ≈ 17 months).
- Then tries a different target: it groups the patients with k-means (k=4, chosen with the elbow method) and replaces each recurrence time with its cluster's mean. Both models are refitted on this target.

## Results (as saved in the notebooks)

Malignant is the positive class. The test set has 143 rows: 88 benign, 55 malignant.

| Model | Confusion matrix `[[TN, FP], [FN, TP]]` | Accuracy | Precision | Recall |
|---|---|---|---|---|
| NN 1 (SGD / MSE) | `[[87, 1], [3, 52]]` | 0.972 | 0.981 | 0.945 |
| NN 2 (Adam / BCE) | `[[88, 0], [5, 50]]` | 0.965 | 1.000 | 0.909 |
| Random forest | `[[87, 1], [5, 50]]` | 0.958 | 0.980 | 0.909 |

These precision and recall figures come from the confusion matrices. The values printed in the notebooks are swapped; see the caveats below.

## Caveats and known issues

These come from reading the notebooks. Fix them before reusing the code or quoting its results:

1. **Precision and recall are swapped in the printouts.** The metric cells call `precision_score(y_pred, y_test)` instead of `precision_score(y_test, y_pred)`, so the "Precision" line actually shows recall and vice versa. The table above uses the corrected values.
2. **The SVM is trained on its test set.** `svc.fit(X_test, y_test)` is followed by `svc.predict(X_test)`, so its 96% accuracy is an in-sample score. It should be `svc.fit(X_train, y_train)`.
3. **The clustered regression target leaks information.** The cluster labels come from the same features the models use as inputs, so predicting the cluster-mean time is close to circular. That explains the jump to R² ≈ 0.88 and MAE ≈ 0.28. The XGBoost cells also add the CV mean MAE to every prediction, which is not a valid correction.
4. **The splits are not stratified**, despite the code comments. All splits use `stratify=None`.
5. **Only one random split is used** (except the XGBoost CV). With 143 test rows, one misclassification changes accuracy by about 0.7 points, so the differences between models are within noise.
6. **The prognostic sample is very small:** 198 rows, and only 47 recurrences for the regression.
7. **Some cells are out of order.** In the neural network notebook, the metric cell appears above the cell that computes `y_pred`, and the last cell is unfinished.

## Data

The notebooks read the raw data files directly from the UCI ML Repository, so you don't need to download anything. The raw files have no header row, so each notebook sets its own column names.

| Notebooks | UCI dataset | File read | Shape |
|---|---|---|---|
| WBCD neural network, WBCD random forest | [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) | [`wdbc.data`](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data) | 569 × 32 |
| WBCP svm, WBCP regression | [Breast Cancer Wisconsin (Prognostic)](https://archive.ics.uci.edu/dataset/16/breast+cancer+wisconsin+prognostic) | [`wpbc.data`](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wpbc.data) | 198 × 35 |

The prognostic file marks 4 missing lymph-node values with `?`, and the notebooks read them as NaN:
- The SVM notebook robust-scales the features first, then fills the gaps with `KNNImputer`.
- The regression notebook fills the one missing value among the recurring cases with the median.

The diagnostic set is also bundled with scikit-learn as `sklearn.datasets.load_breast_cancer()`, which works offline. Note that it encodes the target the other way round: 0 = malignant, 1 = benign.

## Setup

The notebooks were originally run on Python 3.7. `requirements.txt` pins a newer stack for **Python 3.10**:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
pip install jupyter pydot       # notebook server, and tree plotting in the random forest notebook
```

You also need the [Graphviz](https://graphviz.org/download/) binaries on your `PATH` to draw the decision tree.

`requirements.txt` is compiled from `requirements.in` with `pip-compile`. To change dependencies, edit `requirements.in` and re-run `pip-compile requirements.in`.

## Repository contents

```
WBCD neural network.ipynb   # diagnostic – Keras neural network
WBCD random forest.ipynb    # diagnostic – decision tree / random forest
WBCP svm.ipynb              # prognostic – recurrence classification (SVM)
WBCP regression.ipynb       # prognostic – time-to-recurrence regression
wbc.pptx                    # presentation: ML and neural networks for breast cancer diagnosis
requirements.in / .txt      # dependencies
```

## References

- Street, Wolberg & Mangasarian (1993), *Nuclear feature extraction for breast tumor diagnosis*, the source of the WDBC features.
- [UCI ML Repository: Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- [UCI ML Repository: Breast Cancer Wisconsin (Prognostic)](https://archive.ics.uci.edu/dataset/16/breast+cancer+wisconsin+prognostic)
