# henter bildene fra TUMORS mappa, gi dem navn etter hvilken mappe de ligger i, og lagrer dem i en ny fil med pixelveriene, label (0 for non-tumor, 1 for tumor) og filnavn. Vil ha dette som JSON
import os

from photoConverting import convert_photo

import numpy as np






# Folder containing glioma, meningioma, notumor and pituitary
testing_folder = "TUMORS/Testing"

X = []
y = []
filenames = []


for category in os.listdir(testing_folder):

    category_path = os.path.join(testing_folder, category)

    if not os.path.isdir(category_path):
        continue

    # Label
    if category == "notumor":
        label = 0
    else:
        label = 1

    print(f"---------------- Processing {category}... -----------------")

    for filename in os.listdir(category_path):
        print(f"Processing {filename}...")

        image_path = os.path.join(category_path, filename)

        try:
            pixels = convert_photo(image_path)

            X.append(pixels)
            y.append(label)
            filenames.append(filename)

        except Exception as e:
            print(f"Could not process {filename}: {e}")


# Gjør listene om til NumPy-arrays
X = np.array(X, dtype=np.uint8)
y = np.array(y, dtype=np.uint8)
filenames = np.array(filenames)


# Lagre
np.save("X_test.npy", X)
np.save("y_test.npy", y)
np.save("filenames_test.npy", filenames)


print("Finished!")
print("X shape:", X.shape)
print("y shape:", y.shape)