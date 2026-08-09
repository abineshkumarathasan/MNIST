import joblib
import numpy as np
from PIL import Image, ImageOps

from photoConverting import convert_photo

# Last inn ferdigtrent modell
model = joblib.load("model.pkl")

# Brukerinput for bilde, kan sende inn en sti til et bilde som skal konverteres og predikeres, etter et bilde har blit gjort, kan brukeren gjøre det igjen og igjen, eller avslutte programmet.
while True:
    input_path = input("Enter the path to the image (or 'exit' to quit): ")
    if input_path.lower() == 'exit':
        break

    try:
        # Konverter bildet til pixelverdier
        pixels = convert_photo(input_path)

        # Gjør bildet om til en 1D-vektor og normaliserer
        pixels = pixels.reshape(1, -1).astype(np.float32) / 255.0

        # Predikerer med modellen
        prediction = model.predict(pixels)

        # Skriv ut resultatet
        if prediction[0] == 0:
            print("The model predicts: No tumor detected.")
        else:
            print("The model predicts: Tumor detected.")

    except Exception as e:
        print(f"Could not process the image: {e}")