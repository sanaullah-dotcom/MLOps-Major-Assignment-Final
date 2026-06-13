from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load Olivetti Faces Dataset
print("Loading dataset...")

data = fetch_olivetti_faces()

X = data.data
y = data.target

print(f"Dataset Shape: {X.shape}")
print(f"Number of Classes: {len(set(y))}")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print("Training model...")

# Train Decision Tree Model
model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=15,
    min_samples_split=5,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate Model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")
print(f"Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "savedmodel.pth")

print("\nModel saved successfully as savedmodel.pth")