import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import LabelEncoder
from sklearn.discriminant_analysis import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import plot_tree
from matplotlib.colors import ListedColormap
from sklearn.model_selection import learning_curve

df = pd.read_csv("assignTTSWING (1).csv")  # Use your file name
df.head()  # Check first few rows

features = ['ax_mean', 'ay_mean', 'az_mean', 'gx_mean', 'gy_mean', 'gz_mean']
X = df[features]
y = df['age']

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Remove unknowns
valid_rows = df['age'] != "???"
df_clean = df[valid_rows].copy()

# Encode labels now
le = LabelEncoder()
y_encoded = le.fit_transform(df_clean['age'])

X = df_clean[features]
y = y_encoded

# Scale inputs (optional for trees, but okay if already done)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42
)

tree = DecisionTreeClassifier(random_state=42)
tree.fit(X_train, y_train)


y_pred_tree = tree.predict(X_test)


from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Accuracy:", accuracy_score(y_test, y_pred_tree))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_tree))
print("Classification Report:\n", classification_report(y_test, y_pred_tree, target_names=le.classes_[:3]))


plt.figure(figsize=(18, 10))
plot_tree(tree, feature_names=features, class_names=le.classes_[:3], filled=True, max_depth=3)
plt.title("Decision Tree (First 3 Levels)")
plt.show()

cm = confusion_matrix(y_test, y_pred_tree)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_,
            yticklabels=le.classes_)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix Heatmap")
plt.show()


report = classification_report(y_test, y_pred_tree, target_names=le.classes_[:3], output_dict=True)
report_df = pd.DataFrame(report).transpose()
report_df


importances = tree.feature_importances_
plt.figure(figsize=(8, 5))
sns.barplot(x=importances, y=features)
plt.title("Feature Importances (Decision Tree)")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.show()

X_vis = X_scaled[:, :2]  # Using ax_mean and ay_mean just for visualization
X_train_vis, X_test_vis = train_test_split(X_vis, test_size=0.2, random_state=42)

tree_2d = DecisionTreeClassifier(random_state=42)
tree_2d.fit(X_train_vis, y_train)

# Plotting
x_min, x_max = X_vis[:, 0].min() - 1, X_vis[:, 0].max() + 1
y_min, y_max = X_vis[:, 1].min() - 1, X_vis[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
                     np.arange(y_min, y_max, 0.01))
Z = tree_2d.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(10, 6))
plt.contourf(xx, yy, Z, alpha=0.4, cmap=ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF']))
sns.scatterplot(x=X_vis[:, 0], y=X_vis[:, 1], hue=le.inverse_transform(y_encoded), palette='Set1', edgecolor='k')
plt.xlabel("ax_mean")
plt.ylabel("ay_mean")
plt.title("Decision Regions (ax_mean vs ay_mean)")
plt.show()


train_sizes, train_scores, test_scores = learning_curve(
    tree, X_scaled, y_encoded, cv=5, scoring='accuracy',
    train_sizes=np.linspace(0.1, 1.0, 10), random_state=42
)

train_mean = train_scores.mean(axis=1)
test_mean = test_scores.mean(axis=1)

plt.plot(train_sizes, train_mean, 'o-', label='Training Accuracy')
plt.plot(train_sizes, test_mean, 'o-', label='Validation Accuracy')
plt.title("Learning Curve - Decision Tree")
plt.xlabel("Training Set Size")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.show()