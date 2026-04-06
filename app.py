import pandas as pd
import streamlit as st
import plotly.express as px
from utils.model import train_model

st.set_page_config(page_title="House price predictor", layout="wide")

st.title("House Price Predictor")
st.subheader("Predict house prices using Machine Learning")

st.caption("Mumbai's housing market is known for its steep prices, driven by high demand,"
           " limited land availability, and its status as India's financial hub. Prime areas like South Mumbai,"
           " Bandra, and Worli command premium pricing, while suburbs such as Thane, Navi Mumbai, and Mira Road"
           " offer relatively more affordable options. Price growth has been steady, fueled by infrastructure"
           " projects like the Mumbai Metro expansion and coastal road, which are enhancing connectivity and"
           " boosting real estate value. Despite the high costs, Mumbai remains a top choice for both end-users"
           " and investors due to its strong rental yields and long-term appreciation potential.")

st.caption("This model uses a curated database of property prices from Mumbai to estimate the value "
           "of a house based on the inputs provided. By analyzing patterns in factors such as location"
           ", size, and amenities, it calculates an approximate market price using machine learning techniques."
           " The prediction reflects prevailing trends in the Mumbai real estate market, offering a quick and"
           " data-driven estimate for the selected property.")

df = pd.read_csv("data/mumbai-house-price-data-cleaned.csv")
df = df[["area", "bedroom_num", "bathroom_num",
         "price", "locality", "price_per_sqft",
         "balcony_num", "total_floors", "age"]].dropna()

localities = sorted(df["locality"].unique().tolist())

st.divider()

model, mae, r2, le = train_model()

area = st.slider("Area in Square Feet", 250, 5000, step=1)

column1, column2 = st.columns(2)
with column1:
    bathroom = st.slider("Number of Bathrooms", 1, 16)
with column2:
    bedroom = st.slider("Number of Bedrooms", 1, 16)

location = st.selectbox(label="Locality", options=localities)

if st.button("Predict Price"):
    location_encoded = le.transform([location])[0]

    price_prediction = model.predict([[area, bedroom, bathroom, location_encoded]])[0]

    st.metric(
        label="Estimated Price",
        value=f"₹ {price_prediction:,.0f}"
    )

tab1, tab2, tab3 = st.tabs(["Data and Statistics", "Model Performance", "Other Insights"])

with tab1:
    st.subheader("Dataset Preview")
    st.dataframe(df.head(100))
    st.subheader("Basic Statistics")
    st.write(df.describe())

with tab2:
    st.metric(label="Model R² Score", value=f"{r2:.4f}")
    st.metric(label="Mean Absolute Error", value=f"₹ {mae:,.0f}")

with tab3:
    st.subheader("Other Insights")

    st.markdown("#### Average Price by Locality")

    locality_avg = (
        df.groupby("locality")["price"]
        .mean()
        .reset_index()
        .sort_values("price", ascending=False)
        .head(20)
    )

    fig_locality = px.bar(
        locality_avg,
        x="locality",
        y="price",
        title="Top 20 Localities by Average Property Price",
        labels={"price": "Average Price (₹)", "locality": "Locality"},
        color="price",
        color_continuous_scale="Reds",
    )

    fig_locality.update_layout(
        xaxis_tickangle=-45,
        coloraxis_showscale=False,
        height=500,
    )

    st.plotly_chart(fig_locality, use_container_width=True)

    st.divider()

    st.markdown("#### Feature Correlation Heatmap")
    st.caption("Shows how strongly each numeric feature relates to every other feature. "
               "Values close to 1 mean strong positive correlation, close to -1 mean strong negative correlation, "
               "and close to 0 mean little to no relationship.")

    import plotly.figure_factory as ff

    numeric_cols = ["price", "area", "price_per_sqft", "bedroom_num",
                    "bathroom_num", "balcony_num", "total_floors", "age"]

    corr_matrix = df[numeric_cols].corr().round(2)

    z = corr_matrix.values.tolist()
    x = numeric_cols
    y = numeric_cols

    fig_corr = ff.create_annotated_heatmap(
        z=z,
        x=x,
        y=y,
        annotation_text=corr_matrix.values.round(2).astype(str).tolist(),
        colorscale="RdBu",
        reversescale=True,
        showscale=True,
    )

    fig_corr.update_layout(
        title="Correlation Matrix of Property Features",
        height=550,
        xaxis_tickangle=-45,
    )

    st.plotly_chart(fig_corr, use_container_width=True)