# ============================================================
# 🌿 GREEN AMMONIA DIGITAL TWIN DASHBOARD
# Author: Tanish Dhavale
# ------------------------------------------------------------
# Streamlit app to visualize AI Twin predictions for NH3
# synthesis based on Aspen Plus simulation data.
# ============================================================

import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ✅ 1️⃣ PAGE CONFIG — must be first Streamlit command
st.set_page_config(page_title="Green Ammonia AI Twin", page_icon="🌿", layout="centered")

# ------------------------------------------------------------
# 2️⃣ LOAD MODEL
# ------------------------------------------------------------
try:
    model_path = os.path.join(os.path.dirname(__file__), "Green_Ammonia_Twin_Final.pkl")
    model = joblib.load(model_path)
    st.success("✅ AI Twin model loaded successfully!")
except Exception as e:
    st.error("❌ Error loading model file. Make sure Green_Ammonia_Twin_Final.pkl is in the same folder.")
    st.stop()

# ------------------------------------------------------------
# 3️⃣ PAGE HEADER
# ------------------------------------------------------------
st.title("🌿 Green Ammonia Digital Twin Dashboard")
st.write("Predict ammonia yield from H₂/N₂ feed rates using the trained AI twin model (R²train=0.981, R²val=0.900).")
st.divider()

# ------------------------------------------------------------
# 4️⃣ USER INPUTS
# ------------------------------------------------------------
st.subheader("⚙️ Input Feed Conditions")

col1, col2 = st.columns(2)
with col1:
    h2_feed = st.slider("H₂ Feed (kmol/hr)", min_value=700, max_value=800, value=750, step=5)
with col2:
    n2_feed = st.slider("N₂ Feed (kmol/hr)", min_value=230, max_value=270, value=250, step=5)

ratio = h2_feed / n2_feed
st.caption(f"Stoichiometric Ratio (H₂/N₂): {ratio:.2f}")

# ------------------------------------------------------------
# 5️⃣ MODEL PREDICTION
# ------------------------------------------------------------
input_df = pd.DataFrame([[h2_feed, n2_feed, ratio]], columns=["H2FEED", "N2FEED", "H2_to_N2"])
nh3_pred = model.predict(input_df)[0]

st.subheader("📊 Predicted Results")
st.metric(label="NH₃ Production", value=f"{nh3_pred:.2f} kmol/hr")
st.divider()

# ------------------------------------------------------------
# 6️⃣ VISUALIZATION — 3D surface
# ------------------------------------------------------------
st.subheader("📈 Trend Visualization")

# Create grid for visualization
H2_vals = np.linspace(700, 800, 25)
N2_vals = np.linspace(230, 270, 25)
H2_grid, N2_grid = np.meshgrid(H2_vals, N2_vals)
ratio_grid = H2_grid / N2_grid

# Predict over grid
X_pred = pd.DataFrame({
    "H2FEED": H2_grid.ravel(),
    "N2FEED": N2_grid.ravel(),
    "H2_to_N2": ratio_grid.ravel()
})
Y_pred = model.predict(X_pred).flatten()
Y_grid = Y_pred.reshape(H2_grid.shape)

# Plot 3D surface
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(H2_grid, N2_grid, Y_grid, cmap="viridis", alpha=0.9)

# Dynamic red marker for current operating point
ax.scatter(h2_feed, n2_feed, nh3_pred, color="red", s=80, label="Current Operating Point")
ax.legend()

# Labeling
ax.set_xlabel("H₂ Feed (kmol/hr)", labelpad=15)
ax.set_ylabel("N₂ Feed (kmol/hr)", labelpad=15)
ax.set_zlabel("NH₃ Conversion (kmol/hr)", labelpad=15)
ax.set_title("AI-Predicted NH₃ Yield Surface", pad=20)

# ✅ Fix cropping / layout issues
fig.tight_layout(pad=3.0)
st.pyplot(fig, use_container_width=True)

# ------------------------------------------------------------
# 7️⃣ FOOTER
# ------------------------------------------------------------
st.divider()
st.caption("Developed using Aspen Plus data + Machine Learning (Polynomial Regression, degree = 3).")
st.caption("© 2025 — Green Ammonia AI Twin | Powered by Streamlit + Scikit-learn")
