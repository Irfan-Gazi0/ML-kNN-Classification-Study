# ML-kNN-Classification-Study
# Analysis of k-Nearest Neighbors (k-NN) on Structured and Unstructured Data

This project explores the performance, optimization, and limitations of the k-NN algorithm using two different types of datasets: structured census data (UCI Adult Income) and unstructured image data (CIFAR-10).

## Project Overview
- **Part A (Structured Data):** Binary classification to predict if an individual's income exceeds $50k. This section covers data standardization, hyperparameter tuning, and Sequential Feature Selection.
- **Part B (Unstructured Data):** Image classification using CIFAR-10 to demonstrate the "Curse of Dimensionality" and the limitations of k-NN on high-dimensional raw pixel data.

## Key Findings
- **Feature Selection:** Using a Sequential Feature Selector (SFS), we identified 10 key features (like age, education-num, and capital-gain) that maintain high accuracy while reducing model complexity.
- **Performance:** While k-NN performs well on structured data with proper scaling, its accuracy drops significantly on complex image data (CIFAR-10) compared to simpler image sets like MNIST.

## Setup & Requirements
To run the notebooks, install the following dependencies:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn tensorflow
