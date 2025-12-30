import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import ensemble

# 1. LOAD DATA
data = pd.read_csv("kc_house_data.csv")

# 2. DATA CLEANING & PREPROCESSING
# Simplify date to check if sale was in 2014
data['date'] = [1 if '2014' in str(date_val) else 0 for date_val in data.date]

# Prepare features (X) and target variable (y)
X = data.drop(['id', 'price'], axis=1)
y = data['price']

# Split: 90% Training, 10% Testing
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=2)

print("--- Project Execution ---")
print(f"Training on {len(x_train)} houses...")
print(f"Testing on {len(x_test)} houses...\n")

# 3. MODEL 1: LINEAR REGRESSION (Baseline)
reg = LinearRegression()
reg.fit(x_train, y_train)
lr_score = reg.score(x_test, y_test)
print(f"Linear Regression R^2: {lr_score:.4f}")

# 4. MODEL 2: GRADIENT BOOSTING (Advanced)
params = {
    'n_estimators': 400, 
    'max_depth': 5, 
    'min_samples_split': 2,
    'learning_rate': 0.1, 
    'loss': 'squared_error' 
}
clf = ensemble.GradientBoostingRegressor(**params)
clf.fit(x_train, y_train)
gb_score = clf.score(x_test, y_test)
print(f"Gradient Boosting R^2: {gb_score:.4f}")

# 5. ANALYSIS: WHAT MATTERS MOST? (Feature Importance)
# This calculates which features had the biggest impact on the prediction
feature_importance = clf.feature_importances_
sorted_idx = np.argsort(feature_importance)
pos = np.arange(sorted_idx.shape[0]) + .5

# 6. VISUALIZATION
plt.figure(figsize=(12, 12))

# Subplot 1: Actual vs Predicted
plt.subplot(2, 1, 1)
y_pred = clf.predict(x_test)
plt.scatter(y_test, y_pred, color='blue', alpha=0.3)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Price ($)')
plt.ylabel('Predicted Price ($)')
plt.title(f'Actual vs Predicted Prices (Accuracy: {gb_score:.2%})')

# Subplot 2: Feature Importance
plt.subplot(2, 1, 2)
plt.barh(pos, feature_importance[sorted_idx], align='center', color='skyblue')
plt.yticks(pos, np.array(X.columns)[sorted_idx])
plt.title('Which Features Predict Price Best?')
plt.xlabel('Importance Score')

plt.tight_layout()
print("\nSuccess! Displaying the analysis. Close the window to finish.")
plt.show()