# T4: Optimize the selected model using appropriate validation and tuning techniques

- **Intern:** Krishnan S
- **Domain:** Data Science with Python (26T-M2-DSP)
- **Project:** 26T-M2-DSP-P02, Lead Conversion Prediction
- **Main output:** Optimized ML model (best_model.pkl)

## Goal
Tune the chosen Gradient Boosting model with cross-validation to get the best settings.

## What was done
- Used RandomizedSearchCV with 20 combinations and 5-fold cross-validation, scoring by AUC.
- Searched learning_rate, max_iter, max_leaf_nodes, min_samples_leaf and l2_regularization.
- Evaluated the best model on the held-out test set.
- Saved the model as best_model.pkl.

## Dataset
Public [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) data (bank-additional-full.csv) from a Portuguese bank's phone campaigns. It is not company data.

## Results
Best settings: learning_rate 0.01, max_iter 300, max_leaf_nodes 31, min_samples_leaf 20, l2_regularization 0.1.

| Model | CV AUC | Test AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|
| Gradient Boosting (default) | 0.798 | 0.813 | 0.654 | 0.401 | 0.497 |
| Tuned Gradient Boosting | 0.800 | 0.816 | 0.649 | 0.404 | 0.498 |

The improvement from tuning was small (test AUC 0.813 to 0.816). This suggests the default model was already close to what this data can give.

Search space: learning_rate [0.01, 0.03, 0.05, 0.1], max_iter [100, 200, 300], max_leaf_nodes [7, 15, 31], min_samples_leaf [20, 50, 100], l2_regularization [0, 0.1, 1.0].

## Files
- `T4_Model_Optimization.ipynb`
- `T4_Report.pdf`
- `requirements.txt`

Data files that are not stored here: features.csv (input) and best_model.pkl (output), both from the Colab file panel.

## How to run
1. Open the notebook in Google Colab (or Jupyter).
2. Run all cells from top to bottom. The Setup cell rebuilds the files from earlier tasks if they are missing, and downloads the dataset if needed.
3. Install the packages in `requirements.txt` first if you run it on your own computer: `pip install -r requirements.txt`.

## Notes
- Everything is for learning and the internship; the model should support decisions, not make them alone.
- The data is from 2008 to 2010, so a real use would need retraining on current company data.
