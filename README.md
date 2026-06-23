# 🏏 IPL Winner Predictor

An end-to-end Machine Learning project that predicts IPL match winners using historical IPL data.

## 📌 Project Overview

This project uses historical IPL match data to predict the winner between two teams based on:

* Team 1
* Team 2
* Venue
* Team Win Rate
* Toss Advantage

The project covers the complete Machine Learning workflow:

* Data Cleaning
* Exploratory Data Analysis (EDA)
* Feature Engineering
* Model Building
* Model Evaluation
* Streamlit Deployment

## 📂 Project Structure

```text
ipl-win-predictor/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── ipl_model.pkl
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   └── 04_model_building.ipynb
│
├── images/
├── requirements.txt
└── README.md
```


## ⚙️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* Streamlit


## 🤖 Machine Learning Models

* Logistic Regression
* Random Forest Classifier


## 📊 Features Used

* Team 1
* Team 2
* Venue
* Team 1 Win Rate
* Team 2 Win Rate
* Toss Advantage


## 🌐 Streamlit App

The application allows users to:

* Select Team 1
* Select Team 2
* Select Venue
* Select Toss Winner
* Predict Match Winner


## 🚀 Run Locally

pip install -r requirements.txt

cd app

python -m streamlit run app.py



## 📈 Future Improvements

* Live Match Prediction
* Win Probability
* Team Logos
* More Features
* Better Accuracy


## 👨‍💻 Author
ASLIF HAKKANI 