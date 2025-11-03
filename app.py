from flask import Flask, render_template, request
import cv2
import os
import numpy as np
import random

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
PROCESSED_FOLDER = "static/processed"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['image']
    if not file:
        return "No file uploaded", 400

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)
    return render_template('index.html', image_path=filepath)

@app.route('/process/<mode>', methods=['POST'])
def process(mode):
    image_path = request.form['image_path']
    img = cv2.imread(image_path)

    if mode == 'grayscale':
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        output_filename = 'grayscale_' + os.path.basename(image_path)

    elif mode == 'negative':
        img = cv2.bitwise_not(img)
        output_filename = 'negative_' + os.path.basename(image_path)

    elif mode == 'blur':
        img = cv2.blur(img, (51, 51))
        output_filename = 'blur_' + os.path.basename(image_path)

    elif mode == 'saltpepper':
        # Tambahkan noise salt & pepper
        row, col, ch = img.shape
        s_vs_p = 0.7
        amount = 0.07
        out = np.copy(img)

        # Salt
        num_salt = np.ceil(amount * img.size * s_vs_p)
        coords = [np.random.randint(0, i - 1, int(num_salt)) for i in img.shape]
        out[coords[0], coords[1], :] = 255

        # Pepper
        num_pepper = np.ceil(amount * img.size * (1. - s_vs_p))
        coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in img.shape]
        out[coords[0], coords[1], :] = 0

        img = out
        output_filename = 'saltpepper_' + os.path.basename(image_path)

    else:
        return "Mode tidak dikenali", 400

    output_path = os.path.join(PROCESSED_FOLDER, output_filename)
    cv2.imwrite(output_path, img)

    return render_template('index.html', image_path=image_path, filtered_path=output_path)

if __name__ == '__main__':
    app.run(debug=True)
