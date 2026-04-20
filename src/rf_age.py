import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import plot_tree

# Load data
df = pd.read_csv("assignTTSWING (1).csv")  # Use your file name
print(df.head())  # Check first few rows

# Select features and target
features = ['ax_mean', 'ay_mean', 'az_mean', 'gx_mean', 'gy_mean', 'gz_mean']
X = df[features]
y = df['age']

# Remove unknowns
valid_rows = y != "???"
X = X[valid_rows]
y = y[valid_rows]

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Standard scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split into train/test sets
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42
)

# Train Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Predictions
y_pred_rf = rf.predict(X_test)

# Evaluation metrics
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
print("Classification Report:\n", classification_report(y_test, y_pred_rf, target_names=le.classes_))

# Feature Importance
importances = rf.feature_importances_
plt.figure(figsize=(8, 5))
plt.barh(features, importances)
plt.xlabel("Feature Importance")
plt.title("Which Features Matter Most?")
plt.tight_layout()
plt.show()

# Confusion Matrix Heatmap
conf_matrix = confusion_matrix(y_test, y_pred_rf)
present_labels = np.unique(np.concatenate([y_test, y_pred_rf]))
present_class_names = le.inverse_transform(present_labels)

plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=present_class_names, yticklabels=present_class_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix (Heatmap)')
plt.show()

# Classification Report Heatmap
report = classification_report(y_test, y_pred_rf, target_names=present_class_names, output_dict=True)
report_df = pd.DataFrame(report).transpose()

plt.figure(figsize=(8, 4))
sns.heatmap(report_df.iloc[:-1, :-1], annot=True, cmap="YlGnBu")
plt.title("Precision, Recall, F1-Score per Class")
plt.show()

# Sorted Feature Importance
plt.figure(figsize=(8, 5))
indices = np.argsort(importances)
plt.barh(np.array(features)[indices], importances[indices], color='skyblue')
plt.xlabel("Feature Importance Score")
plt.title("Sorted Feature Importance")
plt.tight_layout()
plt.show()

# Prediction Probabilities
probas = rf.predict_proba(X_test)
plt.figure(figsize=(8, 5))

for i, class_label in enumerate(le.classes_):
    if i in present_labels:  # Only plot classes present in test set
        plt.hist(probas[y_test == i, i], bins=20, alpha=0.6, label=class_label)

plt.xlabel("Predicted Probability")
plt.ylabel("Frequency")
plt.title("Distribution of Prediction Probabilities")
plt.legend()
plt.show()

# Misclassified samples
misclassified = y_test != y_pred_rf
misclassified_indices = np.where(misclassified)[0]
print("\nSample Misclassified Rows:")
print(df[valid_rows].iloc[misclassified_indices[:5]])  # show 5 sample mistakes

# Plot one tree from the forest (optional - can be very large)
plt.figure(figsize=(20, 10))
plot_tree(rf.estimators_[0], feature_names=features, 
          class_names=le.classes_, filled=True, rounded=True, 
          max_depth=3)  # Limit depth for readability
plt.title("One Tree from the Random Forest (First 3 Levels)")
plt.show()