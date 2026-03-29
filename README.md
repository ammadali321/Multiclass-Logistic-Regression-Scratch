# Multiclass Logistic Regression from Scratch

This project implements a fully functional **Multiclass Logistic Regression** classifier built entirely from scratch using Python and NumPy. It utilizes a **One-vs-All (OvA)** strategy to predict student grades (A-E) based on behavioral and demographic data.

## Key Features

- **Custom Optimization Suite**: Includes implementations of:
  - **Adam** (with Bias Correction)
  - **RMSProp**
  - **Momentum**
  - Standard Stochastic Gradient Descent (**SGD**)
- **Regularization Techniques**: Supports **L1 (Lasso)**, **L2 (Ridge)**, and **Elastic Net** to prevent overfitting.
- **One-vs-All Strategy**: Manages multiclass classification by training 5 separate binary classifiers.
- **Comprehensive Visualization**: Includes loss convergence plots for each grade and a comparison of optimizer performance.

## Performance
- **Accuracy**: > 60%
- **Macro F1-Score**: > 0.59
- **Validation**: Verified against Scikit-Learn's `LogisticRegression` implementation for mathematical consistency.

## Tech Stack
- **Languages**: Python
- **Libraries**: NumPy, Pandas, Matplotlib, Scikit-learn (only for scaling and evaluation metrics).

## Insights
The project includes a "Stress Test" comparing regularization types and a performance benchmark showing that the **Adam optimizer** significantly outperforms standard SGD in terms of convergence speed and stability on this dataset.

## 📂 Project Structure
- `Multiclass Logistic Regression.ipynb`: Main source code and analysis.
- `students_data.csv`: Dataset containing student metrics and target grades.
