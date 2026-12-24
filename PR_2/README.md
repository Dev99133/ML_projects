# 🏠 Robust Regression Engine – House Price Prediction

A complete supervised-learning project that predicts **house prices (INR)** and shows how to control overfitting using
**regularization**, **cross-validation** and a comparison of **linear vs non-linear regressors**.

> 🔗 **Live Streamlit app:** `<paste your deployed Streamlit URL here>`
> 🎥 **Video explanation:** `<paste your Google Drive / YouTube-unlisted link here>`

## Dataset
`data/Advanced_Regression_HousePrice_Dataset_3800.xlsx` – 3,800 properties, 12 columns, no missing values.
Target: `house_price_inr`. Features: `area_sqft, bedrooms, bathrooms, location_score, property_age, distance_city_km,
near_school, near_metro, crime_rate_index` + `sale_year`, `sale_month` (derived from `sale_date`). `property_id` is dropped.

## Project structure
```
├── House_Price_Robust_Regression.ipynb   # full analysis (Parts A–H), already executed
├── app.py                                # Streamlit app
├── Theory_Concepts.pdf                   # theory & definitions (Part A)
├── requirements.txt
├── data/                                 # dataset
├── models/best_model.joblib, meta.json   # saved best model + metadata
├── outputs/model_comparison.csv          # evaluation table
└── plots/                                # all charts / screenshots of results
```

## What was done
| Part | Content |
|---|---|
| B | Feature/target selection, 80/20 split, `StandardScaler` inside Pipelines (no leakage) |
| C | Ridge & Lasso, α tuned with 5-fold CV, train vs validation error, coefficient comparison, Lasso path |
| D | K-Fold, Stratified K-Fold (binned target), LOOCV, Time Series Split (by `sale_date`) |
| E | Decision Tree (overfit vs tuned) and Random Forest (RandomizedSearchCV), feature importance |
| F | SVR – linear and RBF kernels, tuning C, γ, ε |
| G | MSE, MAE, RMSE, R² for all models; overfitting/underfitting diagnosis |
| H | Best model selection (lowest CV RMSE), final report, model saved for Streamlit |

## Results (test set)
| Model | Test R² | Test RMSE (₹) | Test MAE (₹) |
|---|---|---|---|
| **SVR – RBF (C=3, γ=0.02, ε=0.1)** 🏆 | **0.937** | **22.6 lakh** | **16.6 lakh** |
| Random Forest (tuned) | 0.930 | 23.8 lakh | 17.3 lakh |
| Ridge / Lasso / Linear / Linear-SVR | ≈ 0.920 | ≈ 25.4 lakh | ≈ 19.5 lakh |
| Decision Tree (tuned) | 0.907 | 27.3 lakh | 20.2 lakh |
| Decision Tree (unrestricted) | 0.866 | 32.9 lakh | 24.0 lakh |

Key insights: area is the strongest price driver, then location score and bedrooms; older properties are cheaper;
the unrestricted tree overfits (train R² = 1.00); non-linear models beat linear ones by ≈ 11% RMSE.

## Run locally
```bash
pip install -r requirements.txt
jupyter notebook House_Price_Robust_Regression.ipynb   # Kernel → Restart & Run All
streamlit run app.py
```
`models/best_model.joblib` was trained with scikit-learn 1.9.1 – keep the version in `requirements.txt`, or re-run the notebook
to regenerate the model with your version.

## Deploy on Streamlit Community Cloud
1. Push this folder to a **public** GitHub repo. 2. Go to share.streamlit.io → *New app* → pick the repo, main file `app.py`.
3. Copy the app URL into this README.
