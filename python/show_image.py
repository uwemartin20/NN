import sys
import tensorflow as tf
from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from scipy import ndimage
# import os

# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # suppress TensorFlow warnings
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' # disable oneDNN logs

app = Flask(__name__)

def preprocess_digit_image(path_or_pil_image, show=False):
    """
    Load a PNG/JPG (path or PIL Image) and convert it to MNIST-like (1,28,28) float32 array.
    Requires: Pillow, numpy, scipy
    """
    # 1. Load image
    if isinstance(path_or_pil_image, str):
        img = Image.open(path_or_pil_image)
    else:
        img = path_or_pil_image

    # 2. Convert to grayscale
    img = img.convert('L')  # 'L' = 8-bit grayscale

    # 3. Resize larger first to preserve details (optional)
    #    We'll crop & then scale to 20x20, but keep intermediate size to reduce aliasing problems.
    img = img.resize((100, 100), Image.Resampling.LANCZOS)

    # 4. Convert to numpy array
    arr = np.array(img).astype(np.uint8)

    # 5. Auto-invert if background is white (MNIST digits are white on black)
    #    If mean pixel is > 127 we assume background is light -> invert.
    if arr.mean() > 127:
        arr = 255 - arr

    # 6. Threshold to get a binary-ish mask (helps remove shading)
    #    Use adaptive thresholding-like simple threshold at 10% of max
    thresh = max(10, int(arr.max() * 0.10))
    mask = arr > thresh
    if not mask.any():
        # fallback threshold if nothing found
        mask = arr > 10

    # 7. Crop to bounding box of the digit
    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1  # slices are exclusive at the top
    crop = arr[y0:y1, x0:x1]

    # 8. Resize the crop to fit in 20x20 while preserving aspect ratio
    h, w = crop.shape
    if h > w:
        new_h = 20
        new_w = max(1, int(round((w / h) * 20)))
    else:
        new_w = 20
        new_h = max(1, int(round((h / w) * 20)))

    crop_img = Image.fromarray(crop).resize((new_w, new_h), Image.Resampling.LANCZOS)
    crop_arr = np.array(crop_img)

    # 9. Create a 28x28 blank and paste centered
    new_img = np.zeros((28, 28), dtype=np.uint8)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    new_img[top:top+new_h, left:left+new_w] = crop_arr

    # 10. Shift to center of mass (helps matching MNIST centering)
    # convert to float and compute center of mass
    new_img_f = new_img.astype(np.float32)
    cy, cx = ndimage.center_of_mass(new_img_f)
    if np.isnan(cx) or np.isnan(cy):  # if blank image, skip shift
        cx, cy = 14, 14
    shift_x = np.round(14 - cx).astype(int)
    shift_y = np.round(14 - cy).astype(int)
    new_img_f = ndimage.shift(new_img_f, shift=(shift_y, shift_x), mode='constant')

    # 11. Normalize to 0-1 and return shape (1,28,28)
    final = new_img_f / 255.0
    final = final.reshape(1, 28, 28).astype(np.float32)

    if show:
        plt.figure(figsize=(4,2))
        plt.subplot(1,2,1)
        plt.title("Preprocessed 28x28")
        plt.imshow(final[0], cmap='gray')
        plt.axis('off')
        plt.subplot(1,2,2)
        plt.title("Histogram")
        plt.hist(final.flatten(), bins=50)
        plt.show()

    return final

# 1. Parse command line arguments
# parser = argparse.ArgumentParser(description="Predict handwritten digit from PNG image.")
# parser.add_argument("image_path", type=str, help="Path to the image file")
# args = parser.parse_args()

# Get image path from argument
# img_path = sys.argv[1]

# img_arr = preprocess_digit_image(img_path, show=True)

model = load_model("mnist_model.h5")

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    img_arr = preprocess_digit_image(file)
    pred = model.predict(img_arr)
    return jsonify({'prediction': int(np.argmax(pred))})

# prediction = model.predict(img_arr, verbose=0)

# print(int(np.argmax(prediction)))

# Example: Predict first 5 images
# print("Predicted:", np.argmax(prediction), "scores:", prediction[0])