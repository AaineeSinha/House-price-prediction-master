🏠 House Price Prediction AnalysisA machine learning-based housing market analysis tool built using Python, scikit-learn, and Gradient Boosting algorithms.This application predicts real estate prices in King County based on historical data, comparing simple linear models against advanced ensemble learning.

🚀 This project was developed as part of an internship second task.

✨ Features📊
Data Exploration – Visual analysis of housing trends and price distributions.
🧹 Automated Preprocessing – Handles date conversions and feature engineering for model readiness.
📉 Linear Regression Baseline – Establishes a standard predictive baseline (~73% accuracy).
🌲 Gradient Boosting Regressor – Implements an advanced ensemble model for high precision (~92% accuracy).
🔍 Feature Importance Analysis – Identifies the top drivers of house value (Location, Sqft, Grade).
📈 Visual Evaluation – Generates scatter plots and importance charts for model verification.

🛠️ Tech Stack
Python 3.13pandas – Data manipulation and CSV handling
scikit-learn – Machine learning models and evaluation metricsmatplotlib 
seaborn – Data visualization and statistical plotting

📁 Project StructurePlaintexthouse-price-prediction-master/
│── main.py            # Core script for training and evaluation
│── kc_house_data.csv  # King County Housing Dataset
│── requirements.txt   # List of dependencies
│── README.md          # Project documentation

📦 Installation
1️⃣ Clone or Download the ProjectBashgit clone <repository-url>
cd "house-price-prediction-master"
2️⃣ Install DependenciesBashpip install -r requirements.txt
▶️ UsageRun the application using:Bashpython main.py

🧭 How It Works
Data Loading: The script reads the kc_house_data.csv containing over 21,000 records.
Preprocessing: Features like date are sanitized, and non-contributing columns like id are removed.Model 
Training: The data is split (90% training / 10% testing) and passed through two different algorithms.
Ensemble Learning: The Gradient Boosting model builds 400 sequential decision trees, where each tree corrects the errors of the previous one.
Visualization: The script outputs a regression plot and a feature importance bar chart.
🧠 Model ComparisonAlgorithmR² Score (Accuracy)Logic TypeLinear Regression~73.3%Line of Best FitGradient Boosting~92.1%Sequential Error Correction

🚀 Future Improvements🗺️ Map Integration – Add interactive maps to visualize price by coordinates.
🏠 User Input Interface – Allow users to input custom house specs to get a real-time price estimate.
☁️ Web Deployment – Deploy the model using Streamlit or Flask for web access.

👤 AuthorAainee Sinha Internship Project – House Price Prediction

✅ Status 
✔ Completed 
✔ Tested 
✔ Internship-ready
