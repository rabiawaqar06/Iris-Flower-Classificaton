# Iris Flower Classification

## Project Overview

This project implements a **K-Nearest Neighbors (KNN)** classifier to predict iris flower species based on physical measurements. It demonstrates fundamental machine learning concepts including data exploration, train-test splitting, model training, evaluation, and inference.

**Dataset:** UCI Machine Learning Iris Dataset  
**Algorithm:** K-Nearest Neighbors (KNN)  
**Task:** Multi-class Classification (3 classes)  
**Language:** Python with scikit-learn

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Dataset Description](#dataset-description)
3. [Code Walkthrough](#code-walkthrough)
4. [Model Explanation](#model-explanation)
5. [Evaluation Metrics](#evaluation-metrics)
6. [Results & Interpretation](#results--interpretation)
7. [How to Run](#how-to-run)
8. [Viva Questions & Answers](#viva-questions--answers)
9. [Future Enhancements](#future-enhancements)

---

## Project Structure

```
IrisFlowerClassfication/
├── Iris Flower Classification.ipynb   # Main Jupyter notebook
└── README.md                          # This file
```

---

## Dataset Description

### Source
- **URL:** https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data
- **Samples:** 150 iris flowers
- **Features:** 4 numeric attributes
- **Classes:** 3 iris species

### Features (Input Variables)

| Feature | Description | Unit |
|---------|-------------|------|
| `sepal_length` | Length of the sepal | cm |
| `sepal_width` | Width of the sepal | cm |
| `petal_length` | Length of the petal | cm |
| `petal_width` | Width of the petal | cm |

### Target Variable

| Class | Species | Count |
|-------|---------|-------|
| 0 | Iris-setosa | 50 |
| 1 | Iris-versicolor | 50 |
| 2 | Iris-virginica | 50 |

---

## Code Walkthrough

### 1. **Importing Libraries**

```python
import pandas as pd                                    # Data manipulation
import matplotlib.pyplot as plt                        # Visualization
import numpy as np                                     # Numerical operations
import seaborn as sns                                  # Advanced plotting
from sklearn.model_selection import train_test_split  # Train-test split
from sklearn.neighbors import KNeighborsClassifier    # KNN model
from sklearn.metrics import classification_report, accuracy_score  # Evaluation
```

**Purpose:** Load dependencies for data processing, visualization, and ML modeling.

---

### 2. **Loading the Dataset**

```python
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
column_names = ["sepal_length", "sepal_width", "petal_length", "petal_width", "class"]
iris_data = pd.read_csv(url, names=column_names)
```

**Explanation:**
- Fetches iris dataset from UCI ML repository
- Assigns custom column names since the raw CSV has no headers
- Stores in pandas DataFrame for easy manipulation

---

### 3. **Exploratory Data Analysis (EDA)**

#### 3.1 Display First Rows
```python
iris_data.head()
```

**Output:** Shows first 5 rows to verify data structure.

#### 3.2 Statistical Summary
```python
iris_data.describe()
```

**Output:** Mean, std, min, max, quartiles for each numeric column.

#### 3.3 Pairwise Relationship Visualization
```python
sns.pairplot(iris_data, hue="class")
plt.show()
```

**What it shows:**
- Scatter plots of all feature pairs colored by iris species
- Reveals how well species can be visually separated
- Helps identify feature importance and multicollinearity

---

### 4. **Feature-Target Separation**

```python
X = iris_data.drop("class", axis=1)  # Features (4 columns)
y = iris_data["class"]                # Target (1 column)
```

**Why:** Sklearn models expect features (X) and labels (y) separately.

---

### 5. **Train-Test Split**

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.3,        # 30% for testing, 70% for training
    random_state=42       # Fixed seed for reproducibility
)
```

**Why:**
- **test_size=0.3:** Allocates 45 samples (~30%) for testing, 105 (~70%) for training
- **random_state=42:** Ensures same split every run for reproducible results
- Prevents model overfitting by evaluating on unseen data

---

### 6. **Model Initialization & Training**

```python
knn = KNeighborsClassifier(n_neighbors=3)  # Create KNN with k=3
knn.fit(X_train, y_train)                   # Train on training data
```

**Parameter Explanation:**
- **n_neighbors=3:** The model looks at 3 nearest neighbors to classify
- **fit():** Learns patterns from training data (though KNN is "lazy" — it memorizes)

---

### 7. **Making Predictions**

```python
y_pred = knn.predict(X_test)  # Predict classes for test features
```

**Process:**
1. Takes each test sample
2. Finds 3 nearest training samples in feature space
3. Returns majority class among those 3 neighbors

---

### 8. **Model Evaluation**

#### 8.1 Accuracy Score
```python
print("Accuracy:", accuracy_score(y_test, y_pred))
```

**Formula:**
$$\text{Accuracy} = \frac{\text{Correct Predictions}}{\text{Total Predictions}} = \frac{TP + TN}{TP + TN + FP + FN}$$

#### 8.2 Detailed Classification Report
```python
print(classification_report(y_test, y_pred))
```

**Outputs:**
- **Precision** (per class)
- **Recall** (per class)
- **F1-Score** (per class)
- **Support** (number of samples per class)

---

### 9. **Evaluation Metrics Explained**

#### Precision
$$\text{Precision} = \frac{\text{TP}}{\text{TP + FP}}$$

- **Meaning:** "Of all flowers I predicted as Species A, how many were actually A?"
- **Use case:** When false positives are costly

#### Recall (Sensitivity)
$$\text{Recall} = \frac{\text{TP}}{\text{TP + FN}}$$

- **Meaning:** "Of all actual Species A flowers, how many did I identify?"
- **Use case:** When false negatives are costly

#### F1-Score
$$\text{F1} = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

- **Meaning:** Harmonic mean balancing precision & recall
- **Use case:** When both matter equally; ranges [0, 1]

---

### 10. **Inference on New Data**

```python
new_data = pd.DataFrame({
    "sepal_length": [6.7],
    "sepal_width": [6.5],
    "petal_length": [3.4],
    "petal_width": [2.9]
})
prediction = knn.predict(new_data)
print(prediction[0])  # Outputs: species class (0, 1, or 2)
```

**What happens:**
1. New flower measurements stored in DataFrame with same column order
2. Model compares to 3 nearest training flowers in feature space
3. Predicts the majority class among those 3 neighbors

---

## Model Explanation

### Why K-Nearest Neighbors?

**KNN Algorithm:**
1. Store all training data
2. For a new sample, calculate distance to all training points
3. Find k nearest neighbors
4. Assign the majority class of those k neighbors

**Distance Metric (Default: Euclidean)**
$$d = \sqrt{(x_1 - x_1')^2 + (x_2 - x_2')^2 + ... + (x_n - x_n')^2}$$

**Advantages:**
- Simple, interpretable, no training phase
- Good baseline for classification tasks
- Works well with small datasets (~150 samples)

**Disadvantages:**
- Slow prediction (compares to all training points)
- Sensitive to feature scaling (not done here)
- Struggles with high-dimensional data

### Hyperparameter: k (n_neighbors)

- **k=1:** Model fits training data perfectly (may overfit)
- **k=3:** Moderate complexity (current setting)
- **k=5+:** Smoother decision boundaries (may underfit)

---

## Results & Interpretation

### Expected Output

```
Accuracy: 0.96  (approximately)

              precision    recall  f1-score   support
    
           0       1.00      1.00      1.00        15
           1       0.93      0.93      0.93        15
           2       0.93      0.93      0.93        15

    accuracy                           0.96        45
   macro avg       0.95      0.95      0.95        45
weighted avg       0.95      0.95      0.95        45
```

### Interpretation

- **~96% accuracy:** Model correctly classifies 43/45 test flowers
- **Class 0 (Setosa):** Perfect classification (100%)
- **Classes 1 & 2:** ~93% each (likely confused with each other)
- **Balanced performance:** Macro avg ≈ 0.95 shows no bias toward any class

### Why Setosa is 100%?
Setosa flowers have distinctly smaller petals → linearly separable from others

---

## How to Run

### Prerequisites
```bash
pip install pandas matplotlib numpy seaborn scikit-learn
```

### Execute Notebook
1. Open Jupyter:
   ```bash
   jupyter notebook "Iris Flower Classification.ipynb"
   ```

2. Run cells sequentially (Shift + Enter)

3. Or run all cells:
   - Menu → Cell → Run All

---

## Viva Questions & Answers

### Q1: What is the difference between Precision and Recall?

**A:** 
- **Precision:** "Of predicted positives, how many are correct?" (TP / (TP+FP))
- **Recall:** "Of actual positives, how many did we find?" (TP / (TP+FN))
- **Example:** In medical diagnosis, recall (catching all diseases) matters more than precision

---

### Q2: Why did we split data into train and test?

**A:**
- **Training set:** Teaches the model patterns
- **Test set:** Evaluates on unseen data to measure real-world performance
- **Prevents overfitting:** High training accuracy but low test accuracy signals memorization

---

### Q3: What does random_state=42 do?

**A:**
- Fixes the random seed for reproducibility
- Same split & results every run despite randomness
- Essential for scientific experiments and debugging

---

### Q4: Why is k=3 chosen for KNN?

**A:**
- Odd number avoids tie-breaking issues
- Balances underfitting (high k) vs. overfitting (k=1)
- Empirically works well for iris (150 samples)
- Could optimize via cross-validation

---

### Q5: How would you improve this model?

**A:**
- **Feature scaling:** Normalize features (KNN is distance-sensitive)
- **Hyperparameter tuning:** Test k=[1, 3, 5, 7, 9] via cross-validation
- **Cross-validation:** 5-fold CV instead of single train-test split
- **Feature engineering:** PCA for visualization or dimensionality reduction
- **Ensemble methods:** Use multiple classifiers (Random Forest, SVM) for comparison

---

### Q6: What are False Positives and False Negatives?

**A:**
- **False Positive (FP):** Predicted positive, actually negative (Type I error)
- **False Negative (FN):** Predicted negative, actually positive (Type II error)
- **True Positive (TP):** Predicted positive, actually positive ✓
- **True Negative (TN):** Predicted negative, actually negative ✓

---

## Future Enhancements

### 1. Feature Scaling
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
knn.fit(X_train_scaled, y_train)
```

---

### 2. Hyperparameter Tuning with GridSearchCV
```python
from sklearn.model_selection import GridSearchCV
param_grid = {'n_neighbors': [1, 3, 5, 7, 9, 11]}
grid_search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5)
grid_search.fit(X_train, y_train)
print(f"Best k: {grid_search.best_params_}")
```

---

### 3. Cross-Validation
```python
from sklearn.model_selection import cross_val_score
scores = cross_val_score(knn, X_train, y_train, cv=5, scoring='accuracy')
print(f"CV Accuracy: {scores.mean():.3f} ± {scores.std():.3f}")
```

---

### 4. Compare Multiple Models
```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

models = {
    'KNN': KNeighborsClassifier(n_neighbors=3),
    'RF': RandomForestClassifier(),
    'SVM': SVC()
}

for name, model in models.items():
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    print(f"{name}: {acc:.3f}")
```

---

### 5. Confusion Matrix Visualization
```python
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.ylabel('True')
plt.xlabel('Predicted')
plt.show()
```

---

## Metrics Summary

| Metric | Formula | Interpretation |
|--------|---------|-----------------|
| Accuracy | (TP+TN)/(TP+TN+FP+FN) | Overall correctness |
| Precision | TP/(TP+FP) | Reliability of positive predictions |
| Recall | TP/(TP+FN) | Coverage of actual positives |
| F1-Score | 2×(P×R)/(P+R) | Balance of precision & recall |

---

## References

- [Iris Dataset UCI](https://archive.ics.uci.edu/ml/datasets/iris)
- [scikit-learn KNN Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)
- [Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)

---

## Author & Date

**Project:** Iris Flower Classification  
**Date:** April 2026  
**Organization:** ArcTechnologies Month 2
