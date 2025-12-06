# Forest_fire_project

📌 Project Overview

Forest fires pose a major threat to biodiversity, human life, and the environment.
This project uses Machine Learning techniques to predict the likelihood or severity of a forest fire based on environmental and meteorological features.

The goal is to build a predictive model that can assist in early detection and risk assessment to enable timely preventive actions.

🧠 Problem Statement

Given environmental parameters such as temperature, humidity, wind speed, rainfall, and other indices, the model predicts:
Whether a fire will occur (classification)
or
The Fire Weather Index (FWI) value (regression)

🎯 Objectives

Perform data cleaning and preprocessing
Analyze patterns influencing forest fires
Train and evaluate multiple ML models
Select the best-performing algorithm
Provide a prediction system for real-world use

📂 Dataset

The dataset typically includes columns such as:
Temperature
Relative Humidity
Wind Speed
Rainfall
ISI (Initial Spread Index)
DMC, DC, FFMC values
Area burned / Fire index

If you used the UCI Forest Fire Dataset, mention here:
Dataset source:
https://archive.ics.uci.edu/ml/datasets/forest+fires

🛠️ Technologies & Tools Used

Python
NumPy & Pandas
Matplotlib / Seaborn
Scikit-learn
Jupyter Notebook / Google Colab

🔍 Data Preprocessing Steps
Handling missing values
Normalization / Standardization
Feature selection
Data splitting (Train/Test)

📊 Exploratory Data Analysis (EDA)

Key insights identified through visualizations:
Relationship between temp, wind, humidity, and fire likelihood
Impact of weather and seasonal patterns
Feature correlations
Fire spread factors

Include plots such as:
Heatmaps
Scatter plots
Distribution plots

🤖 Machine Learning Models Used

Models trained and compared:
Linear Regression / Logistic Regression
Decision Tree
Random Forest
Support Vector Machine (SVM)
K-Nearest Neighbors (KNN)
XGBoost (optional)

The final model is able to predict:
Probability of fire occurrence
Estimated fire index / burned area
