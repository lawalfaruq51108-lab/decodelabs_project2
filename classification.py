import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# PHASE 1: The Input (Data & Preprocessing)
# ---------------------------------------------------------
print("Loading dataset...")
iris = load_iris()

X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target 

# Split 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the measurements to have a mean of 0 and variance of 1
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# PHASE 2: The Process (Training & Logic)
# ---------------------------------------------------------
print("Initializing the AI model...")
knn_model = KNeighborsClassifier(n_neighbors=3)

# Train the AI on the scaled data
knn_model.fit(X_train_scaled, y_train)
print("Model training complete!")

# Ask the AI to predict the species of the test data
y_pred = knn_model.predict(X_test_scaled)
print("Predictions generated for the test data.")

# ---------------------------------------------------------
# PHASE 3: The Output (Validation & Diagnostics)
# ---------------------------------------------------------
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

print("\nGenerating Confusion Matrix chart...")
print("(NOTE: Close the chart window to end the program)")
cm = confusion_matrix(y_test, y_pred)

# Draw the heatmap visualization
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d", 
            xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.title("AI Model Predictions: Actual vs. Predicted")
plt.xlabel("What the AI Guessed")
plt.ylabel("The Actual True Species")
plt.tight_layout()

# Display the chart on screen
plt.show()