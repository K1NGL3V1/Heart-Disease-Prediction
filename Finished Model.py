import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from scipy import stats

class DecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def fit(self, X, y):
        self.tree = self._grow_tree(X, y)

    def _grow_tree(self, X, y, depth=0):
        num_samples, num_features = X.shape
        if depth < self.max_depth and num_samples >= self.min_samples_split and len(np.unique(y)) > 1:
            best_split = self._best_split(X, y, num_features)
            if best_split:
                left_tree = self._grow_tree(X[best_split['indices_left']], y[best_split['indices_left']], depth + 1)
                right_tree = self._grow_tree(X[best_split['indices_right']], y[best_split['indices_right']], depth + 1)
                return {'feature_index': best_split['feature_index'], 'threshold': best_split['threshold'],
                        'left_tree': left_tree, 'right_tree': right_tree}
        return {'value': np.bincount(y).argmax()}

    def _best_split(self, X, y, num_features):
        best_split = {}
        best_gain = -1
        for feature_index in range(num_features):
            thresholds, gains = self._information_gain(X[:, feature_index], y)
            if gains:
                best_threshold_index = np.argmax(gains)
                if gains[best_threshold_index] > best_gain:
                    best_gain = gains[best_threshold_index]
                    best_split = {'feature_index': feature_index, 'threshold': thresholds[best_threshold_index],
                                  'indices_left': X[:, feature_index] <= thresholds[best_threshold_index],
                                  'indices_right': X[:, feature_index] > thresholds[best_threshold_index]}
        return best_split if best_gain > 0 else None

    def _information_gain(self, feature, y):
        thresholds = np.unique(feature)
        gains = []
        for threshold in thresholds:
            indices_left = feature <= threshold
            indices_right = feature > threshold
            if len(y[indices_left]) > 0 and len(y[indices_right]) > 0:
                gain = self._entropy(y) - (len(y[indices_left]) / len(y) * self._entropy(y[indices_left])
                                           + len(y[indices_right]) / len(y) * self._entropy(y[indices_right]))
                gains.append(gain)
        return thresholds, gains

    def _entropy(self, y):
        proportions = np.bincount(y) / len(y)
        return -np.sum([p * np.log2(p) for p in proportions if p > 0])

    def predict(self, X):
        return np.array([self._predict_input(x, self.tree) for x in X])

    def _predict_input(self, x, tree):
        if 'value' in tree:
            return tree['value']
        feature_value = x[tree['feature_index']]
        if feature_value <= tree['threshold']:
            return self._predict_input(x, tree['left_tree'])
        else:
            return self._predict_input(x, tree['right_tree'])


class RandomForest:
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.trees = []

    def fit(self, X, y):
        for _ in range(self.n_estimators):
            tree = DecisionTree(max_depth=self.max_depth, min_samples_split=self.min_samples_split)
            X_sample, y_sample = self._bootstrap_sample(X, y)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def _bootstrap_sample(self, X, y):
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, n_samples, replace=True)
        return X[indices], y[indices]

    def predict(self, X):
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        return np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=tree_preds)


# Load the dataset and select specified columns
file_path = 'heart.csv'
selected_columns = ['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS', 
                    'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope', 'HeartDisease']
data = pd.read_csv(file_path, usecols=selected_columns)

# Handling Missing Values
numerical_cols = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
for col in numerical_cols:
    median_value = data[col].median()
    data[col].fillna(median_value, inplace=True)

categorical_cols = ['Sex', 'ChestPainType', 'FastingBS', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
for col in categorical_cols:
    most_frequent = data[col].value_counts().idxmax()
    data[col].fillna(most_frequent, inplace=True)

# Handling Outliers
z_scores = stats.zscore(data[numerical_cols])
abs_z_scores = np.abs(z_scores)
filtered_entries = (abs_z_scores < 3).all(axis=1)  # Adjust threshold as needed
data = data[filtered_entries]

# Re-encode categorical columns after handling missing values
data_encoded = pd.get_dummies(data, columns=categorical_cols)

# Separate features and target
X = data_encoded.drop('HeartDisease', axis=1).values
y = data_encoded['HeartDisease'].values

# Scale numerical features
scaler = StandardScaler()
X[:, :len(numerical_cols)] = scaler.fit_transform(X[:, :len(numerical_cols)])

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize the model
random_forest = RandomForest(n_estimators=10, max_depth=10, min_samples_split=2)

# Train the model
random_forest.fit(X_train, y_train)

# Predict using the test set
predictions = random_forest.predict(X_test)

# Evaluate the model
print("Accuracy:", accuracy_score(y_test, predictions))
print("Classification Report:\n", classification_report(y_test, predictions))
print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))
