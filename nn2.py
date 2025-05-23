import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

# Read emails from the file
with open('emails.txt', 'r') as email_file:
    emails = email_file.read().splitlines()

# Read labels from the file
labels = np.loadtxt('labels.txt', dtype=int)

# Preprocessing
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(emails).toarray()
y = np.array(labels)  # Convert to NumPy array for compatibility

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define different model architectures
model_architectures = [
    {
        "layers": [Dense(32, activation='relu'), Dense(16, activation='relu')],
        "name": "Model with 2 hidden layers, ReLU activation"
    },
    {
        "layers": [Dense(64, activation='relu'), Dense(32, activation='relu'), Dense(16, activation='relu')],
        "name": "Model with 3 hidden layers, ReLU activation"
    },
    {
        "layers": [Dense(32, activation='tanh'), Dense(16, activation='tanh')],
        "name": "Model with 2 hidden layers, Tanh activation"
    },
    {
        "layers": [Dense(64, activation='tanh'), Dense(32, activation='tanh'), Dense(16, activation='tanh')],
        "name": "Model with 3 hidden layers, Tanh activation"
    },
]

for arch in model_architectures:
    # Model architecture
    model = Sequential()
    model.add(Input(shape=(X_train.shape[1],)))
    for layer in arch["layers"]:
        model.add(layer)
    model.add(Dense(1, activation='sigmoid'))

    # Compile the model
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # Train the model
    model.fit(X_train, y_train, epochs=50, batch_size=2, validation_data=(X_test, y_test))

    # Evaluate the model
    y_pred = (model.predict(X_test) > 0.5).astype("int32")
    y_pred_prob = model.predict(X_test)

    # Print evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\n{arch['name']}")
    print("Accuracy:", accuracy)
    print("F1 Score:", f1)

# Predict a new email
new_email = ["Hi Dear Here i a reminder that our meeting will be held at 9:00 AM."]
new_email_vector = vectorizer.transform(new_email).toarray()
prediction = (model.predict(new_email_vector) > 0.5).astype("int32")
print("Prediction (1 for spam, 0 for normal):", prediction[0][0])
