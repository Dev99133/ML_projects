import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")

@st.cache_resource
def load():
    model = joblib.load("models/best_model.joblib")
    meta = json.load(open("models/meta.json"))
    return model, meta

model, meta = load()
FEATURES = meta["features"]

st.title("🏠 Robust Regression Engine – House Price Predictor")
st.caption(f"Model in use: **{meta['best_model']}**  |  Test R² = {meta['test_r2']:.3f}  |  "
           f"Test MAE ≈ ₹{meta['test_mae']/1e5:.1f} lakh")

tab1, tab2, tab3 = st.tabs(["🔮 Predict price", "📊 Model comparison", "🖼️ Plots"])

with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Property")
        area = st.number_input("Area (sqft)", 500, 4000, 1700, step=50)
        bed = st.slider("Bedrooms", 1, 7, 3)
        bath = st.slider("Bathrooms", 1, 6, 3)
        age = st.slider("Property age (years)", 1, 80, 20)
    with c2:
        st.subheader("Location")
        loc = st.slider("Location score (1–10)", 1.0, 10.0, 6.5, step=0.1)
        dist = st.slider("Distance to city (km)", 1.0, 40.0, 13.0, step=0.5)
        crime = st.slider("Crime rate index", 0.5, 12.0, 4.2, step=0.1)
    with c3:
        st.subheader("Extras")
        school = st.checkbox("Near school", value=True)
        metro = st.checkbox("Near metro", value=False)
        year = st.slider("Sale year", 2010, 2030, 2024)
        month = st.slider("Sale month", 1, 12, 6)

    row = pd.DataFrame([{
        "area_sqft": area, "bedrooms": bed, "bathrooms": bath, "location_score": loc,
        "property_age": age, "distance_city_km": dist, "near_school": int(school),
        "near_metro": int(metro), "crime_rate_index": crime, "sale_year": year, "sale_month": month,
    }])[FEATURES]

    if st.button("Predict price", type="primary"):
        price = float(model.predict(row)[0])
        mae = meta["test_mae"]
        st.success(f"### Estimated price: ₹ {price:,.0f}  (≈ ₹ {price/1e7:.2f} crore)")
        st.info(f"Typical error of this model ≈ ± ₹ {mae/1e5:.1f} lakh, so a reasonable range is "
                f"₹ {(price-mae)/1e5:,.1f} – {(price+mae)/1e5:,.1f} lakh.")
        if year > 2023:
            st.warning("Training data covers 2010–2023; later years are an extrapolation.")
    with st.expander("Show the input row sent to the model"):
        st.dataframe(row)

with tab2:
    comp = pd.read_csv("outputs/model_comparison.csv")
    st.dataframe(comp.round(3), width="stretch")
    st.bar_chart(comp.set_index("Model")["Test_R2"])

with tab3:
    import glob
    for p in sorted(glob.glob("plots/*.png")):
        st.image(p, caption=p.split("/")[-1], width="stretch")
