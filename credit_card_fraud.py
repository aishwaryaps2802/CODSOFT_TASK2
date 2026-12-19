
# CODSOFT TASK 2 - CREDIT CARD FRAUD DETECTION

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, confusion_matrix

# 1. Load Dataset
print("Loading dataset...")

train_df = pd.read_csv("fraudTrain.csv")
test_df = pd.read_csv("fraudTest.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", train_df.shape)

# 2. Select Important Columns
columns = ['amt', 'lat', 'long', 'city_pop',
           'merch_lat', 'merch_long', 'is_fraud']

train_df = train_df[columns].copy()
test_df = test_df[columns].copy()

# 3. Separate Features and Target
X_train = train_df.drop('is_fraud', axis=1)
y_train = train_df['is_fraud']

X_test = test_df.drop('is_fraud', axis=1)
y_test = test_df['is_fraud']

# 4. Feature Scaling
print("Scaling data...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Logistic Regression
print("Training Logistic Regression...")

lr_model = LogisticRegression(
    class_weight='balanced',
    max_iter=500
)

lr_model.fit(X_train_scaled, y_train)

lr_pred = lr_model.predict(X_test_scaled)

print("\nLOGISTIC REGRESSION RESULTS")
print("Accuracy:", accuracy_score(y_test, lr_pred))
print(classification_report(y_test, lr_pred))

# 6. Random Forest
print("Training Random Forest...")

rf_model = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

# 7. Fraud Prediction
print("Predicting transactions...")

fraud_probability = rf_model.predict_proba(X_test)[:, 1]

threshold = 0.05

rf_pred = (fraud_probability >= threshold).astype(int)

print("\nRANDOM FOREST RESULTS")
print("Threshold:", threshold)
print("Accuracy:", accuracy_score(y_test, rf_pred))
print(classification_report(y_test, rf_pred))

# 8. Confusion Matrix
cm = confusion_matrix(y_test, rf_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

plt.title("Credit Card Fraud Detection")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

# 9. Feature Importance
importance = pd.Series(
    rf_model.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)

plt.figure(figsize=(8, 4))
importance.plot(kind='bar')

plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

# 10. Sample Transaction
sample = pd.DataFrame([{
    'amt': 100.0,
    'lat': 40.7,
    'long': -73.9,
    'city_pop': 50000,
    'merch_lat': 40.8,
    'merch_long': -73.8
}])

sample_probability = rf_model.predict_proba(sample)[0][1]

print("\nSAMPLE TRANSACTION")
print("Fraud Probability:", sample_probability)

if sample_probability >= threshold:
    print("Prediction: FRAUDULENT")
else:
    print("Prediction: LEGITIMATE")

# 11. Save Models
joblib.dump(rf_model, "fraud_detection_model.pkl")
joblib.dump(lr_model, "logistic_regression_model.pkl")
joblib.dump(scaler, "fraud_scaler.pkl")
joblib.dump(threshold, "fraud_threshold.pkl")

print("\nAll Models Saved Successfully!")