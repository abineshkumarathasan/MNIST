import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score
from sklearn.metrics import mean_absolute_error, mean_squared_error

from sklearn.metrics import confusion_matrix, classification_report

import joblib


X = np.load("X_train.npy")
y = np.load("y_train.npy")

X_test = np.load("X_test.npy")
y_test = np.load("y_test.npy")

# Splitter training-data i train og validation
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    shuffle=True,
    stratify=y
)

# Gjør hvert 512x512-bilde om til én lang feature-vektor (Fordi MLP tar inn 1D-vektorer)
X_train = X_train.reshape(X_train.shape[0], -1)
X_val = X_val.reshape(X_val.shape[0], -1)
X_test = X_test.reshape(X_test.shape[0], -1)

# Normaliserer pixelverdiene til å være mellom 0 og 1
X_train = X_train.astype(np.float32) / 255.0
X_val = X_val.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0









model = MLPClassifier(

    # Ett hidden layer med 64 neuroner
    hidden_layer_sizes=(128, 64),

    # Activation function i hidden layer
    activation="relu",

    # Algoritmen som oppdaterer weights
    solver="adam",

    # Regularisering for å redusere overfitting
    alpha=0.0001,

    # Tren på 32 bilder før weights oppdateres
    batch_size=32,

    # Hvor store læringssteg modellen tar
    learning_rate_init=0.001,

    # Maksimalt 50 epochs
    max_iter=50,

    # Gjør resultatet mer reproduserbart
    random_state=42,

    # Vis treningsinformasjon i terminalen
    verbose=True
)

print("Starter trening...")

model.fit(X_train, y_train)

print("Trening ferdig!")



y_val_pred = model.predict(X_val)
y_test_pred = model.predict(X_test)

val_accuracy = accuracy_score(y_val, y_val_pred)
print("Validation accuracy:", val_accuracy)
test_accuracy = accuracy_score(y_test, y_test_pred)
print("Test accuracy:", test_accuracy)



print("Confusion Matrix:")
# [[TN, FP],
#  [FN, TP]]
print(confusion_matrix(y_val, y_val_pred))

print("Classification Report:")
print(classification_report(y_val, y_val_pred))



# Lagre modellen
joblib.dump(model, "model.pkl")
