import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import joblib
import numpy as np

from photoConverting import convert_photo


# Last inn modellen
model = joblib.load("model.pkl")


def choose_image():
    file_path = filedialog.askopenfilename(
        title="Choose CT image",
        filetypes=[
            ("Image files", "*.png *.jpg *.jpeg *.bmp"),
            ("All files", "*.*")
        ]
    )

    if not file_path:
        return

    try:
        # Vis bildet i UI
        image = Image.open(file_path)
        image.thumbnail((350, 350))

        image_tk = ImageTk.PhotoImage(image)

        image_label.config(image=image_tk)
        image_label.image = image_tk

        # Konverter bildet på samme måte som modellen forventer
        pixels = convert_photo(file_path)

        # Flatten + normalisering
        pixels = pixels.reshape(1, -1).astype(np.float32) / 255.0

        # Prediction
        prediction = model.predict(pixels)

        # Probability
        probabilities = model.predict_proba(pixels)

        no_tumor_probability = probabilities[0][0] * 100
        tumor_probability = probabilities[0][1] * 100

        if prediction[0] == 0:
            result_label.config(
                text=f"No tumor detected\n"
                     f"No tumor: {no_tumor_probability:.2f}%\n"
                     f"Tumor: {tumor_probability:.2f}%"
            )

        else:
            result_label.config(
                text=f"Tumor detected\n"
                     f"No tumor: {no_tumor_probability:.2f}%\n"
                     f"Tumor: {tumor_probability:.2f}%"
            )

    except Exception as e:
        result_label.config(
            text=f"Could not process image:\n{e}"
        )


# Lager hovedvindu
root = tk.Tk()
root.title("Brain Tumor CT Classifier")
root.geometry("600x650")


# Tittel
title_label = tk.Label(
    root,
    text="Brain Tumor CT Classifier",
    font=("Arial", 22, "bold")
)

title_label.pack(pady=20)


# Knapp for å velge bilde
select_button = tk.Button(
    root,
    text="Choose CT image",
    font=("Arial", 14),
    command=choose_image
)

select_button.pack(pady=10)


# Her vises bildet
image_label = tk.Label(root)
image_label.pack(pady=20)


# Her vises resultatet
result_label = tk.Label(
    root,
    text="Choose an image to start",
    font=("Arial", 14)
)

result_label.pack(pady=20)


# Start UI
root.mainloop()