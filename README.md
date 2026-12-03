# Breast Cancer Detection Project

A binary classification machine learning project using **Logistic Regression** on the **Breast Cancer Wisconsin (Diagnostic)** dataset to predict whether a tumor is **Malignant** (`0`) or **Benign** (`1`) based on digitized fine needle aspirate (FNA) cell nucleus measurements.

## Dataset Overview
- **Source:** `sklearn.datasets.load_breast_cancer()` (Breast Cancer Wisconsin Diagnostic Dataset)
- **Shape:** `569` samples and `30` numeric (`float64`) features (with `0` missing values)
- **Target Classes:**
  - `0`: Malignant
  - `1`: Benign
- **Feature Groups:** Mean, standard error (`error`), and worst (`worst`) values across 10 cell nucleus characteristics (such as radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension).

## Workflow & Key Steps
1. **Exploratory Data Analysis (EDA):**
   - Inspected dataset dimensions (`.shape`), info (`.info()`), summary statistics (`.describe()`), column names, and data types.
   - Plotted a correlation heatmap (`df.corr()`) highlighting strong positive correlations among size-related features (e.g., radius, perimeter, and area).
   - Visualized `mean radius` distribution (histogram with KDE), `mean radius` vs. `mean perimeter` scatter plot by target class, and a `mean concavity` boxplot across tumor types.
   - Inspected top influential features based on absolute Logistic Regression coefficients (`np.abs(clf.coef_[0])`).
2. **Train-Test Split & Preprocessing:**
   - Split the dataset using `train_test_split(..., test_size=0.2, random_state=42)` (`455` training samples and `114` test samples).
   - Standardized features using `StandardScaler` (`fit_transform` on `X_train`, `transform` on `X_test`) to prevent data leakage.
3. **Model Training & Evaluation:**
   - Trained a `LogisticRegression(max_iter=1000, random_state=0)` classifier (`clf`) on scaled training data.
   - Evaluated on the held-out test set (`114` samples) and ran 5-fold stratified cross-validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) using a `Pipeline` of `StandardScaler` and `LogisticRegression`.
4. **Model Persistence:**
   - Saved the model artifact to `Breast_Cancer_detection-prj.sav` using `joblib`.

## Results & Model Performance

### Hold-Out Test Set (`test_size = 0.2`, 114 samples)
- **Test Accuracy:** **97.37%**

#### Confusion Matrix
| Actual \ Predicted | Malignant (`0`) | Benign (`1`) |
| :--- | :---: | :---: |
| **Malignant (`0`)** | `41` (True Negative) | `2` (False Positive) |
| **Benign (`1`)** | `1` (False Negative) | `70` (True Positive) |

#### Classification Report
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Malignant (`0`)** | `0.98` | `0.95` | `0.96` | `43` |
| **Benign (`1`)** | `0.97` | `0.99` | `0.98` | `71` |
| **Accuracy** | | | `0.97` | `114` |
| **Macro Avg** | `0.97` | `0.97` | `0.97` | `114` |
| **Weighted Avg** | `0.97` | `0.97` | `0.97` | `114` |

### 5-Fold Stratified Cross-Validation (`Pipeline`: `StandardScaler` + `LogisticRegression`)
- **Fold Accuracies:** `[0.97368421, 0.94736842, 0.96491228, 0.99122807, 0.99115044]`
- **Mean CV Accuracy:** **0.9737** (`97.37%`)
- **Standard Deviation:** **0.0166**

## Tech Stack
- **Language:** Python 3
- **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`
