# skal finne ut bilde størrelser

from PIL import Image
import os
from collections import Counter

folder = "TUMORS/Testing/glioma"

sizes = []

for filename in os.listdir(folder):
    path = os.path.join(folder, filename)

    try:
        with Image.open(path) as image:
            sizes.append(image.size)
    except:
        pass

size_counts = Counter(sizes)

for size, count in size_counts.most_common():
    print(size, count)