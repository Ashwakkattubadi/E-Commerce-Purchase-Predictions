# 🛒 E-Commerce Purchase Prediction System

A machine learning project that predicts whether a customer visiting an e-commerce website will make a purchase or not based on their browsing behaviour, session activity, and other website interaction features.

The project explores the dataset through Exploratory Data Analysis (EDA), performs data preprocessing and feature transformation, trains a Decision Tree classification model, and optimizes its performance using GridSearchCV and Cost-Complexity Pruning.

## 📌 Project Overview

Customer purchase decisions on e-commerce websites can depend on several factors, such as:

- Administrative page visits
- Administrative page duration
- Informational page visits
- Informational page duration
- Product-related page visits
- Product-related page duration
- Bounce rate
- Exit rate
- Page value
- Special day
- Month
- Operating system
- Browser
- Region
- Traffic type
- Visitor type
- Weekend activity

This project uses these session-level attributes to build a classification system for predicting the `Revenue` target.

## 🎯 Objective

The main objectives of this project are:

- Analyze the e-commerce customer session dataset.
- Perform Exploratory Data Analysis to understand customer behaviour.
- Identify patterns associated with purchase decisions.
- Handle numerical and categorical features.
- Scale numerical features.
- Encode categorical variables.
- Build a machine learning classification pipeline.
- Handle class imbalance.
- Train and optimize a Decision Tree classifier.
- Apply Cost-Complexity Pruning to control tree complexity.
- Evaluate model performance using classification metrics.
- Visualize the trained decision tree.

## 📊 Dataset

The dataset contains **12,330 customer sessions and 18 columns**, including 17 input features and one target variable.

Dataset: `shop_smart_ecommerce.csv`

### Main Features

| Feature | Description |
|---|---|
| Administrative | Number of administrative pages visited |
| Administrative_Duration | Time spent on administrative pages |
| Informational | Number of informational pages visited |
| Informational_Duration | Time spent on informational pages |
| ProductRelated | Number of product-related pages visited |
| ProductRelated_Duration | Time spent on product-related pages |
| BounceRates | Average bounce rate of the pages visited |
| ExitRates | Average exit rate of the pages visited |
| PageValues | Average page value |
| SpecialDay | Closeness of the browsing date to a special day |
| Month | Month of the session |
| OperatingSystems | Operating system used by the visitor |
| Browser | Browser used by the visitor |
| Region | Geographic region of the visitor |
| TrafficType | Traffic source category |
| VisitorType | Type of visitor, such as returning or new visitor |
| Weekend | Whether the session occurred on a weekend |
| Revenue | Target variable indicating whether a purchase occurred |

## 🛠️ Technologies & Libraries

The project is implemented in Python using:

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## 🤖 Machine Learning Algorithm

The following classification algorithm is used:

**Decision Tree Classifier**

The model is configured with:

- `class_weight="balanced"` to handle class imbalance.
- `random_state=42` for reproducibility.

Hyperparameters are optimized using `GridSearchCV`.

The parameters tuned include:

- `max_depth`
- `min_samples_leaf`
- `ccp_alpha`

## 🔄 Machine Learning Workflow

```text
Dataset
   ↓
Data Inspection
   ↓
Exploratory Data Analysis (EDA)
   ↓
Feature and Target Separation
   ↓
Identify Numerical and Categorical Features
   ↓
Train-Test Split
   ↓
ColumnTransformer
   ↓
StandardScaler for Numerical Features
   ↓
One-Hot Encoding for Categorical Features
   ↓
Decision Tree Classification Pipeline
   ↓
Handle Class Imbalance
   ↓
Cost-Complexity Pruning
   ↓
GridSearchCV Hyperparameter Tuning
   ↓
Best Model Selection
   ↓
Model Evaluation
   ↓
Decision Tree Visualization
```

## 🧹 Data Preprocessing

### Feature and Target Separation

The `Revenue` column is selected as the target variable, while the remaining columns are used as input features.

- `X`: Input features
- `y`: Target variable (`Revenue`)

### Train-Test Split

The dataset is divided into:

- 80% training data
- 20% testing data

Using:

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

The `stratify=y` parameter maintains approximately the same class distribution in both training and testing datasets.

### ColumnTransformer

Different preprocessing techniques are applied to numerical and categorical features using `ColumnTransformer`.

**Numerical Features**

StandardScaler is used to standardize numerical features:

```python
StandardScaler()
```

**Categorical Features**

OneHotEncoder converts categorical features into numerical binary columns:

```python
OneHotEncoder(
    handle_unknown="ignore"
)
```

The `handle_unknown="ignore"` parameter prevents errors when unseen categories appear during prediction.

### Machine Learning Pipeline

A Scikit-learn Pipeline combines preprocessing and model training.

The pipeline contains:

1. `preprocess` – ColumnTransformer for feature preprocessing.
2. `model` – DecisionTreeClassifier.

This ensures that preprocessing is fitted within each cross-validation training fold and helps prevent data leakage.

## 🌳 Decision Tree Optimization

### Class Imbalance Handling

The dataset contains more non-purchase sessions than purchase sessions.

To address this imbalance, the Decision Tree classifier uses:

```python
DecisionTreeClassifier(
    class_weight="balanced",
    random_state=42
)
```

This assigns higher weights to the minority class during training.

### Cost-Complexity Pruning

Cost-Complexity Pruning is used to control the complexity of the Decision Tree and reduce overfitting.

The pruning path is calculated using:

```python
path = dt.cost_complexity_pruning_path(
    X_train_processed,
    y_train
)
```

The `ccp_alphas` values represent different pruning strengths.

A higher `ccp_alpha` generally produces a smaller and simpler tree.

### Hyperparameter Tuning

GridSearchCV is used to identify the best Decision Tree hyperparameters.

The search considers:

```python
param_grid = {
    "model__max_depth": [4, 6, 8],
    "model__min_samples_leaf": [20, 30, 50],
    "model__ccp_alpha": ccp
}
```

GridSearchCV configuration:

```python
GridSearchCV(
    pipe,
    param_grid,
    scoring="f1",
    cv=5,
    n_jobs=-1
)
```

- `scoring="f1"`: Optimizes the F1-score.
- `cv=5`: Performs 5-fold cross-validation.
- `n_jobs=-1`: Uses all available CPU cores.

## 📈 Model Performance

The optimized Decision Tree model achieved the following results:

| Metric | Score |
|---|---:|
| Accuracy | 87% |
| Precision (Purchase) | 55% |
| Recall (Purchase) | 78% |
| F1 Score (Purchase) | 64.85% |
| Best Cross-Validation F1 | 66.67% |

### Best Hyperparameters

| Parameter | Best Value |
|---|---:|
| max_depth | 4 |
| min_samples_leaf | 20 |
| ccp_alpha | 0.0092096476 |

### Confusion Matrix

```text
[[1845  239]
 [  84  298]]
```

The confusion matrix represents:

- True Negatives: 1,845
- False Positives: 239
- False Negatives: 84
- True Positives: 298

The model correctly identifies a substantial proportion of actual purchase sessions, achieving approximately 78% recall for the purchase class.

## 🏆 Final Model

**Decision Tree Classifier**

The Decision Tree Classifier was selected as the final model after hyperparameter optimization using GridSearchCV.

The optimized model achieved:

- Accuracy: 87%
- Purchase Precision: 55%
- Purchase Recall: 78%
- Purchase F1 Score: 64.85%

The model provides a balance between identifying potential purchases and controlling false purchase predictions.

## 📊 Decision Tree Visualization

The final optimized Decision Tree is visualized using Scikit-learn's `plot_tree()` function.

The visualization displays:

- Decision conditions at each node.
- Feature names.
- Gini impurity.
- Number of samples.
- Class distribution.
- Predicted class at each node.

The visualization helps understand how the model makes purchase predictions based on customer session features.

## 📁 Project Structure

```text
Shop-Smart-E-Commerce-Purchase-Prediction/
│
├── shop_smart.ipynb
├── shop_smart_ecommerce.csv
├── README.md
└── requirements.txt
```

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd Shop-Smart-E-Commerce-Purchase-Prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 4. Open the notebook

Open:

```text
shop_smart.ipynb
```

Run the cells sequentially to reproduce the data analysis, preprocessing, model training, hyperparameter tuning, and evaluation.

## 📦 Requirements

Create a `requirements.txt` file containing:

```text
numpy
pandas
matplotlib
seaborn
scikit-learn
jupyter
```

## 📌 Key Takeaways

- Analyzed 12,330 e-commerce customer sessions.
- Explored customer browsing behaviour through EDA.
- Applied StandardScaler to numerical features.
- Used OneHotEncoder for categorical features.
- Built a preprocessing and classification Pipeline.
- Handled class imbalance using `class_weight="balanced"`.
- Applied Cost-Complexity Pruning to control tree complexity.
- Tuned Decision Tree hyperparameters using GridSearchCV.
- Achieved 87% test accuracy.
- Achieved approximately 65% purchase-class F1-score.
- Visualized the final optimized Decision Tree.

## 🔮 Future Improvements

Possible future improvements include:

- Comparing Decision Tree with Random Forest, XGBoost, Logistic Regression, and SVM.
- Applying advanced feature engineering.
- Experimenting with different classification thresholds.
- Improving purchase-class precision while maintaining recall.
- Performing more extensive hyperparameter optimization.
- Building an interactive purchase prediction interface using Streamlit or Flask.
- Deploying the trained model as a web application.
- Adding customer purchase probability predictions.

## 👨‍💻 Author

**Ashwak Kattubadi**

GitHub Profile: [Ashwakkattubadi](https://github.com/Ashwakkattubadi)