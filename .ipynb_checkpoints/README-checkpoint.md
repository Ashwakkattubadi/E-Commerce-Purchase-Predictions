# Shop Smart – E-Commerce Purchase Prediction

Shop Smart is a machine learning project that predicts whether an e-commerce website session will result in a purchase. It uses session-level browsing and behaviour information and a Decision Tree classifier built with scikit-learn.

## Project objective

The objective is to predict the `Revenue` target:

- `1` (`True`): the session resulted in a purchase.
- `0` (`False`): the session did not result in a purchase.

This is a binary classification problem. The project uses a preprocessing pipeline, class-imbalance handling, hyperparameter tuning, cost-complexity pruning, and model evaluation.

## Dataset

The notebook loads `shop_smart_ecommerce.csv` from the same directory.

- **Rows:** 12,330 sessions
- **Columns:** 18
- **Input features:** 17
- **Target:** `Revenue`

The features describe customer session activity and context, including page counts and durations, bounce and exit rates, page values, month, operating system, browser, region, traffic type, visitor type, weekend, and special-day information.

## Workflow

1. **Load the dataset** using pandas.
2. **Separate features and target:** `Revenue` is converted to integer values and used as `y`.
3. **Identify feature types:** numerical and categorical columns are selected based on their data types.
4. **Split the data:** 80% training and 20% test data using `train_test_split`, with `stratify=y` and `random_state=42`.
5. **Preprocess the features** with a `ColumnTransformer`:
   - `StandardScaler` for numerical features.
   - `OneHotEncoder(handle_unknown="ignore")` for categorical features.
6. **Build a model pipeline** with preprocessing followed by `DecisionTreeClassifier`.
7. **Address class imbalance** using `class_weight="balanced"`.
8. **Tune hyperparameters** with `GridSearchCV` using 5-fold cross-validation and F1 scoring. The search tests:
   - `max_depth`: 4, 6, 8
   - `min_samples_leaf`: 20, 30, 50
   - `ccp_alpha`: 20 values sampled across the cost-complexity pruning alpha range (excluding the final alpha).
9. **Evaluate the best model** on the held-out test set using F1-score, a classification report, and a confusion matrix.
10. **Visualize the fitted decision tree** using scikit-learn's `plot_tree`.

## Results

The following results are recorded in the current notebook.

### Best hyperparameters

| Parameter | Selected value |
|---|---:|
| `max_depth` | 4 |
| `min_samples_leaf` | 20 |
| `ccp_alpha` | 0.0092096476 |

### Model performance

| Metric | Result |
|---|---:|
| Best cross-validation F1-score | 0.6667 |
| Test F1-score | 0.6485 |
| Test accuracy | 0.87 |
| Purchase precision (class 1) | 0.55 |
| Purchase recall (class 1) | 0.78 |
| Purchase F1-score (class 1) | 0.65 |

### Confusion matrix

```text
[[1845, 239],
 [  84, 298]]
```

The model correctly identifies 298 purchase sessions and 1,845 non-purchase sessions in the test set. It also produces 239 false positives and 84 false negatives. Purchase recall of approximately 78% means it identifies a substantial share of actual purchase sessions, while purchase precision of approximately 55% indicates that some predicted purchases are false positives.

## Repository structure

```text
shop-smart/
├── shop_smart.ipynb
├── shop_smart_ecommerce.csv
├── requirements.txt
└── README.md
```

## Getting started

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. (Recommended) Create a virtual environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the notebook

```bash
jupyter notebook
```

Open `shop_smart.ipynb` and run the cells in order. Keep `shop_smart_ecommerce.csv` in the project directory so the notebook can load it using its current relative path.

## Technologies used

- Python
- Jupyter Notebook
- NumPy
- pandas
- scikit-learn
- Matplotlib

## Notes

- The reported scores are the results currently saved in the notebook; they may change if the data, split, preprocessing, or parameter search is modified.
- The pruning alpha candidates are generated from the preprocessed training data. GridSearchCV then fits the complete pipeline within each cross-validation fold.
- The test set is used for final evaluation after model selection, not for hyperparameter tuning.
