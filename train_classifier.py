import pickle
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load data
df = pd.read_csv('sign_language_landmarks.csv')

# Extract features and labels
X = df.iloc[:, 1:].values  # Features are all columns except the first
y = df.iloc[:, 0].values   # Labels are the first column

# Split data
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True, stratify=y)

# Initialize MLPClassifier
# Hidden layers: 128 units as suggested
# Activation: relu
# Solver: adam (default)
model = MLPClassifier(hidden_layer_sizes=(128,), activation='relu', max_iter=500, random_state=42)

# Train model
print("Training model...")
model.fit(x_train, y_train)

# Evaluate model
y_predict = model.predict(x_test)
score = accuracy_score(y_predict, y_test)

print(f'{score * 100}% of samples were classified correctly !')

# Save model
with open('models/model.p', 'wb') as f:
    pickle.dump({'model': model}, f)

print("Model saved to models/model.p")
