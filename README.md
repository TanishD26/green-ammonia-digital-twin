# 🌿 Green Ammonia AI Twin

An AI-powered **digital twin of a green ammonia synthesis reactor**, built using Aspen Plus simulation data and machine learning.

---

## ⚙️ Features
- Predicts **NH₃ yield** from H₂/N₂ feed rates in real time  
- Interactive 3D visualization built in **Streamlit**  
- Trained on Aspen Plus sensitivity data (Polynomial Regression, degree = 3)  
- Shows the reactor's predicted surface and dynamic operating point  

---

## 🧠 Tech Stack
- **Aspen Plus** — process simulation and data generation  
- **Python** — pandas, numpy, scikit-learn, joblib  
- **Streamlit** — interactive web dashboard  
- **matplotlib** — 3D visualization  

---

## 🚀 How to Run Locally

Clone this repository and install dependencies:

```bash
git clone https://github.com/YOURUSERNAME/green-ammonia-digital-twin.git
cd green-ammonia-digital-twin
pip install -r requirements.txt

Then start the dashboard: streamlit run streamlit_app.py
Open your browser at http://localhost:8501 to interact with the AI Twin.


📊 Model Performance

Training R² = 0.981
Validation R² = 0.900
Correlation verified against Aspen Plus data


## 📜 License
MIT License © 2025 — **Tanish Dhavale**

