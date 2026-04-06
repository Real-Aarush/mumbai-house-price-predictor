import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import pickle
import os


def train_model():
    df = pd.read_csv("data/mumbai-house-price-data-cleaned.csv")
    df = df[["area", "bedroom_num", "bathroom_num", "price", "locality"]]
    df = df.dropna()

    le = LabelEncoder()
    df["locality_encoded"] = le.fit_transform(df["locality"])
    os.makedirs("utils", exist_ok=True)
    with open("utils/locality_encoder.pkl", "wb") as f:
        pickle.dump(le, f)

    X = df[["area", "bedroom_num", "bathroom_num", "locality_encoded"]]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=36
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_predict = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_predict)
    r2 = r2_score(y_test, y_predict)

    return model, mae, r2, le

