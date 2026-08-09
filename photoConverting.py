from PIL import Image, ImageOps
import numpy as np

pixel_verdi_man_vil_ha = 128

def convert_photo(input_path):
    # Open the image
    img = Image.open(input_path)

    # Resize if image is not already the desired size
    if img.size != (pixel_verdi_man_vil_ha, pixel_verdi_man_vil_ha):
        img = photo_rezizing(input_path)
    
    # Ensure the image is in Grayscale mode
    img = img.convert("L")
    
    pixel_values = np.array(img, dtype=np.uint8) # DET DEN GJØR....
    
    """
    uint8 står for unsigned 8-bit integer (usignert 8-bits heltall). 
    Det betyr at hver pikselverdi i matrisen vil være et heltall mellom 0 og 255. 
    Dette er standardformatet for vanlige digitale bilder (hvor 0 er helt sort og 255 
    er helt hvitt).
    """
    
    return pixel_values


def photo_rezizing(input_path):
    image = Image.open(input_path)

    # Convert to grayscale
    image = image.convert("L")

    # Resize while keeping the original aspect ratio
    image.thumbnail((pixel_verdi_man_vil_ha, pixel_verdi_man_vil_ha))

    # Add black padding so final size becomes exactly 512x512
    image = ImageOps.pad(
        image,
        (pixel_verdi_man_vil_ha, pixel_verdi_man_vil_ha),
        color=0
    )

    return image
