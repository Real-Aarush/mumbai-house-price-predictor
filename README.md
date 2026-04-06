# Mumbai House Price Predictor

> A machine learning web application that estimates residential property prices across Mumbai using location, size, and amenity features — built with Scikit-learn and Streamlit.

---

## Overview

Mumbai's real estate market is one of the most complex in the world — prices vary dramatically across localities, from affordable suburbs like Mira Road and Thane to premium areas like Bandra, Worli, and South Mumbai. This tool analyzes 71,938 real property listings across 408 Mumbai localities and predicts estimated market value based on area, bedroom count, bathroom count, and location.

---

## Features

| Feature | Description |
|---|---|
| Price Prediction | Estimated property value in INR based on user inputs |
| Location Selector | Dropdown across all 408 Mumbai localities |
| Interactive Sliders | Adjust area, bedrooms, and bathrooms in real time |
| Price by Locality | Bar chart of top 20 localities by average price |
| Correlation Heatmap | Feature relationships across all numeric property attributes |
| Dataset Explorer | Browse and filter all 71,938 property listings |
| Model Performance | Live R² score and MAE displayed in app |

---

## ML Technique

| Technique | Purpose | Result |
|---|---|---|
| Linear Regression | Property price prediction | R² Score: 0.5151 |
| Label Encoding | Converting 408 locality names to numeric values | MAE: ₹1,14,47,618 |

---

## Tech Stack
Python · Scikit-learn · Streamlit · Plotly · Pandas · NumPy

---

## Project Structure
mumbai_house_price_predictor/
│
├── data/
│   └── mumbai-house-price-data-cleaned.csv
├── utils/
│   ├── model.py                 # Model training and evaluation
│   └── locality_encoder.pkl     # Saved Label Encoder
└── app.py                       # Streamlit web application
---

## How to Run
```bash
git clone https://github.com/YOURUSERNAME/mumbai-house-price-predictor
cd mumbai-house-price-predictor
pip install -r requirements.txt
streamlit run app.py
```

---

## Dataset

Real Mumbai residential property listings covering 71,938 properties across 408 localities. Features include area in square feet, bedroom count, bathroom count, balcony count, property age, total floors, furnished status, price per square foot, and GPS coordinates.

| Stat | Value |
|---|---|
| Total listings | 71,938 |
| Unique localities | 408 |
| Price range | ₹32,000 – ₹214,74,83,647 |
| Average price | ₹1,95,12,718 |

---

## Model Performance

| Metric | Value |
|---|---|
| R² Score | 0.5151 |
| Mean Absolute Error | ₹1,14,47,618 |

**Note on R² Score:** A score of 0.51 is reasonable for Mumbai real estate given the extreme price variance in the dataset — the range spans from ₹32,000 to over ₹2.1 billion. Linear Regression captures the general trend well but the outliers at the ultra-premium end naturally pull the error up. A more advanced model like XGBoost or Random Forest would improve this significantly and is a planned next version.

---

## Key Insights

- Top 20 premium localities command prices 8–12x the Mumbai average
- Area is the strongest predictor of price followed by locality
- Bathroom count correlates more strongly with price than bedroom count
- Suburbs show tight price clustering while South Mumbai shows extreme variance