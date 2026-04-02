import streamlit as st
import pandas as pd
import xgboost as xgb
import plotly.express as px

# Page Config
st.set_page_config(page_title="Retail Revenue Optimizer", layout="wide")

@st.cache_resource
def load_model():
    model = xgb.XGBRegressor()
    try:
        model.load_model('model/retail_xgb.json')
    except:
        st.error("Model not found. Run model_trainer.py first.")
    return model

model = load_model()

st.title("🛒 Retail Demand & Revenue Optimizer")
st.markdown("Simulate 'What-If' promotional scenarios to optimize inventory and revenue.")

# Sidebar Inputs
st.sidebar.header("Simulation Parameters")
month = st.sidebar.slider("Forecast Month (1-12)", 1, 12, 6)
day_of_week = st.sidebar.selectbox("Day of Week", [0, 1, 2, 3, 4, 5, 6], format_func=lambda x: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][x])
promo_depth = st.sidebar.slider("Promotion Discount (%)", 0, 50, 15, step=5)

# Inference
input_data = pd.DataFrame({'DayOfWeek': [day_of_week], 'Month': [month], 'Promo_Depth': [promo_depth]})
predicted_sales = model.predict(input_data)[0]

# Financials
avg_unit_price = 50.0 # Base price
discounted_price = avg_unit_price * (1 - (promo_depth / 100))
projected_revenue = predicted_sales * discounted_price

# Dashboard Layout
col1, col2, col3 = st.columns(3)
col1.metric("Predicted Unit Sales", f"{int(predicted_sales):,}")
col2.metric("Projected Revenue", f"${projected_revenue:,.2f}")
col3.metric("Inventory Risk Level", "High" if predicted_sales > 7000 else "Low")

# Visualization
st.subheader("Revenue Impact Simulation")
sim_data = []
for p in range(0, 55, 5):
    sim_sales = model.predict(pd.DataFrame({'DayOfWeek': [day_of_week], 'Month': [month], 'Promo_Depth': [p]}))[0]
    sim_rev = sim_sales * (avg_unit_price * (1 - (p / 100)))
    sim_data.append({'Discount %': p, 'Revenue': sim_rev, 'Units Sold': sim_sales})

df_sim = pd.DataFrame(sim_data)
fig = px.line(df_sim, x='Discount %', y='Revenue', title="Revenue vs. Promotion Depth")
fig.add_vline(x=promo_depth, line_dash="dash", line_color="red", annotation_text="Current Selection")
st.plotly_chart(fig, use_container_width=True)
