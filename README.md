# ML-kNN-Classification-Study
# Analysis of k-Nearest Neighbors (k-NN) on Structured and Unstructured Data

## 📌 Project Overview
This repository contains the implementation of **k-Nearest Neighbors (k-NN)** classifiers applied to two distinct types of data:
1.  **Structured Data:** Predicting income levels using demographic census data.
2.  **Unstructured Data:** Image classification using raw pixel data.

The goal of this project was to explore the strengths and limitations of distance-based algorithms like k-NN, specifically analyzing the impact of **data standardization**, **feature selection**, and the **curse of dimensionality** on model performance.

---

## 📂 Repository Structure

### 1. Part A: Classification of Structured Data (`Irfan_Gazi_assignment1a.ipynb`)
**Dataset:** [UCI Adult Income Dataset](https://archive.ics.uci.edu/ml/datasets/adult)  
**Objective:** Predict whether an individual's income exceeds $50,000/year based on 14 attributes (e.g., age, education, hours-per-week).

**Key Experiments & Techniques:**
* **Data Preprocessing:** Handling missing values, One-Hot Encoding for categorical variables, and standardization using `MinMaxScaler`.
* **Baseline Modeling:** Training k-NN on the full dataset.
* **Feature Selection:** Implementation of `SequentialFeatureSelector` to identify the top 10 most predictive features (e.g., *capital-gain*, *education-num*, *marital-status*).
* **Hyperparameter Tuning:** Using `GridSearchCV` to optimize `n_neighbors` (k), `p` (distance metric), and `weights`.

**Key Finding:** Feature selection significantly reduced dimensionality while maintaining competitive accuracy compared to the full model, highlighting the redundancy in demographic data.

### 2. Part B: Classification of Unstructured Data (`Irfan_Gazi_assignment1b.ipynb`)
**Dataset:** [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)  
**Objective:** Classify 32x32 color images into 10 classes (airplanes, cars, birds, etc.).

**Key Experiments & Techniques:**
* **Data Handling:** Flattening 3D image arrays (32x32x3) into 1D feature vectors.
* **Performance Evaluation:** Analyzing the limitations of Euclidean distance in high-dimensional pixel space.
* **Hardware Benchmarking:** Experiments were conducted on an AMD Ryzen 7 7745HX to benchmark training times.

**Key Finding:** The "Curse of Dimensionality" severely impacts k-NN performance on raw image pixels. Without feature extraction (like that found in CNNs), k-NN struggles to distinguish complex visual patterns, yielding an accuracy significantly lower than modern deep learning benchmarks but higher than random guessing (~10%).

---

## 🛠️ Technology Stack
* **Language:** Python 3.x
* **Libraries:** * `scikit-learn` (Model building, GridSearch, Preprocessing)
    * `pandas` & `numpy` (Data manipulation)
    * `matplotlib` & `seaborn` (Visualization)
* **Environment:** Jupyter Notebook

## 📊 Results Summary
* **Structured Data (Adult Income):** Achieved robust classification results; standardization was critical for distance-based convergence.
* **Unstructured Data (CIFAR-10):** Demonstrated the bottleneck of using raw pixel intensity for classification, motivating the need for feature-extraction-based models (like CNNs) for image tasks.
