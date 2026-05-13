import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
df = pd.read_csv('app/Dataset/final-v1.csv')

print("Columns:", df.columns)  # 👈 IMPORTANT

# 👉 CHANGE THESE based on your dataset
X = df[['edge_followed_by', 'edge_follow']]
y = df['is_fake']  # or 'label'

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)

# Save model
joblib.dump(model, 'fraud_detection_model.joblib')

print("✅ Model trained & saved")