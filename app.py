
import streamlit as st
import pandas as pd
import joblib

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Mobile Price Prediction",
    page_icon="📱",
    layout="wide"
)

# --------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load("mobile_price_model.pkl")


model = load_model()

# --------------------------------
# 3. APPLICATION TITLE
# --------------------------------

st.title("📱 Mobile Price Prediction")

st.write(
    "Discover the estimated price segment of your smartphone "
    "based on its hardware specifications."
)

st.divider()

# --------------------------------
# 4. MOBILE SPECIFICATIONS
# --------------------------------

st.header("Enter Mobile Specifications")

col1, col2 = st.columns(2)

with col1:

    battery_power = st.number_input(
        "Battery Power (mAh)", 501, 1998, 1200
    )

    ram = st.number_input(
        "RAM (MB)", 256, 3998, 2000
    )

    int_memory = st.number_input(
        "Internal Memory (GB)", 2, 64, 32
    )

    mobile_wt = st.number_input(
        "Mobile Weight (g)", 80, 200, 150
    )


with col2:

    px_width = st.number_input(
        "Pixel Width", 500, 1998, 1200
    )

    px_height = st.number_input(
        "Pixel Height", 0, 1960, 800
    )

    pc = st.number_input(
        "Primary Camera (MP)", 0, 20, 10
    )

# --------------------------------
# 5. PREDICTION
# --------------------------------

if st.button("Predict Price", type="primary"):

    input_data = pd.DataFrame([{

        "battery_power": battery_power,
        "blue": 0,
        "clock_speed": 1.5,
        "dual_sim": 1,
        "fc": 3,
        "four_g": 1,
        "int_memory": int_memory,
        "m_dep": 0.5,
        "mobile_wt": mobile_wt,
        "n_cores": 4,
        "pc": pc,
        "px_height": px_height,
        "px_width": px_width,
        "ram": ram,
        "sc_h": 12,
        "sc_w": 5,
        "talk_time": 11,
        "three_g": 1,
        "touch_screen": 1,
        "wifi": 1

    }])

    # Predict using trained model

    prediction = int(model.predict(input_data)[0])

    # --------------------------------
    # 6. DISPLAY RESULT
    # --------------------------------

    price_categories = {
        0: "Low Cost",
        1: "Medium Cost",
        2: "High Cost",
        3: "Very High Cost"
    }

    st.divider()
    st.subheader("Prediction Result")

    st.success(
        f"Predicted Price Level: {price_categories[prediction]}"
    )

    # --------------------------------
    # 7. INPUT SUMMARY
    # --------------------------------

    with st.expander("View Entered Specifications"):

        st.dataframe(
            pd.DataFrame({
                "Feature": list(input_data.columns),
                "Value": list(input_data.iloc[0])
            }),
            use_container_width=True
        )

