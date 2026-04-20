from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import ADASYN, RandomOverSampler
import pandas as pd

# Load your dataset
df = pd.read_csv("assignTTSWING (1).csv")

# Encode the target variable
le = LabelEncoder()
df['age_encoded'] = le.fit_transform(df['age'])

# Prepare features and target
X = df.drop(columns=['age', 'age_encoded', 'id'])  # Exclude non-predictive fields
y = df['age_encoded']

print("Class distribution BEFORE SMOTE:")
original_counts = y.value_counts().sort_index()
original_counts.index = le.inverse_transform(original_counts.index)
print(original_counts)

# Convert categorical variables to dummy/indicator variables
X_encoded = pd.get_dummies(X, drop_first=True)

# Count samples per class
class_counts = y.value_counts()

# Keep only classes with at least 6 samples
valid_classes = class_counts[class_counts >= 6].index
X_filtered = X_encoded[y.isin(valid_classes)]
y_filtered = y[y.isin(valid_classes)]

# Apply SMOTE now
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_filtered, y_filtered)

# Check class distribution after resampling
print("\nClass distribution AFTER SMOTE:")
resampled_counts = pd.Series(y_resampled).value_counts().sort_index()
resampled_counts.index = le.inverse_transform(resampled_counts.index)
print(resampled_counts)
