from flask import Flask, request, redirect, url_for, session, send_from_directory
from sklearn.svm import SVC
from sklearn import datasets
import os
import cv2
import numpy as np
from skimage.feature import hog
from werkzeug.utils import secure_filename
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)
app.secret_key = 'key123'

upload_folder = 'gambar_user'
os.makedirs(upload_folder, exist_ok=True)
app.config["upload_folder"] = upload_folder

def load_data_from_folder(folder_path):
    data = []
    labels = []
    for class_name in os.listdir(folder_path):
        class_dir = os.path.join(folder_path, class_name)
        if not os.path.isdir(class_dir):
            continue
        for image_name in os.listdir(class_dir):
            image_path = os.path.join(class_dir, image_name)
            image = cv2.imread(image_path,0)
            if image is None:
                continue
            image = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
            data.append(image.flatten())  # Ubah jadi vektor 1D
            labels.append(class_name)
    return np.array(data), np.array(labels)

# Ganti path ini dengan lokasi dataset di laptop kamu (harus dalam subfolder per kelas)
dataset_path = "Preprocessing + Cleaning"  # contoh: 'D:/dataset_tanaman/training'
train_data, train_labels = load_data_from_folder("V11AP")


# Latih model SVM
model = SVC(kernel='rbf')
model.fit(X, y_encoded)
target_names = le.classes_  # ['Bayam', 'Kangkung', dst.]

@app.route('/', methods=['GET', 'POST'])
def upload_photo():
    if request.method == 'POST':
        file = request.files['gambar']
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(upload_folder, filename)
            file.save(filepath)
            
            
            # 1. Baca gambar (warna)
            image = cv2.imread(filepath)           
            if image is None:
                print("❌ Gagal membaca gambar.")
                return

            # 2. Konversi ke grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # 3. Resize ke ukuran training
            gray_resized = cv2.resize(gray, (128, 128))

            # 4. Sobel filter (deteksi tepi)
            sobelx = cv2.Sobel(gray_resized, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray_resized, cv2.CV_64F, 0, 1, ksize=3)
            sobel = cv2.magnitude(sobelx, sobely)

            # 5. Normalisasi
            sobel_norm = cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX)
            sobel_uint8 = sobel_norm.astype(np.uint8)

            # 6. Flatten ke bentuk vektor fitur
            feature_vector = sobel_uint8.flatten().reshape(1, -1)

            # 7. Prediksi dengan model
            prediction = model.predict(feature_vector)[0]

            # 8. Tampilkan gambar sobel dan prediksi
            print("📋 Hasil Prediksi:", prediction)  
            
            class_name = target_names[prediction].title()                                

            session['filename'] = filename
            session['class'] = class_name

            return redirect(url_for('hasil'))  

    return '''
    <html>
    <head>
        <title>Upload Photo</title>
        <style>
            body {
                font-family: 'Arial', sans-serif;
                text-align: center;
                padding-top: 80px;
                background-color: #f0f9ff;
            }
            .container {
                background-color: white;
                padding: 40px;
                margin: auto;
                width: 400px;
                border-radius: 15px;
                box-shadow: 0 8px 16px rgba(0, 0, 0, 0.2);
            }
            h2 {
                color: #333;
            }
            input[type="file"] {
                margin-top: 20px;
            }
            input[type="submit"] {
                margin-top: 20px;
                padding: 10px 25px;
                background-color: #4CAF50;
                color: white;
                font-size: 15px;
                border: none;
                border-radius: 5px;
            }
            input[type="submit"]:hover {
                background-color: forestgreen;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h2>Upload Gambar untuk Prediksi</h2>
            <form method="POST" enctype="multipart/form-data">
                <input type="file" name="gambar" required><br>
                <input type="submit" value="Prediksi">
            </form>
        </div>
    </body>
    </html>
    '''

@app.route('/hasil')
def hasil():
    filename = session.get('filename')
    class_name = session.get('class')
    if not filename or not class_name:
        return redirect(url_for('upload_photo'))

    return f'''
    <html>
    <head>
        <title>Hasil Prediksi</title>
        <style>
            body {{
                font-family: 'Segoe UI', sans-serif;
                justify-content: center;
                align-items: center;
                height: 100px;
                margin: 0;
            }}
            .hasil-container {{
                background-color: white;
                padding: 40px;
                border-radius: 15px;
                box-shadow: 0 8px 16px rgba(0, 0, 0, 0.2);
                text-align: center;
                width: 400px;
            }}
            img {{
                max-width: 100%;
                border-radius: 10px;
                margin-bottom: 20px;
            }}
            h2 {{
                color: #333;
            }}
            p {{
                font-size: 18px;
            }}
            a {{
                display: inline-block;
                margin-top: 20px;
                text-decoration: none;
                background-color: #007bff;
                color: white;
                padding: 10px 20px;
                border-radius: 5px;
            }}
            a:hover {{
                background-color: #0056b3;
            }}
        </style>
    </head>
    <body>
        <div class="hasil-container">
            <h2>Hasil Prediksi</h2>
            <img src="/{upload_folder}/{filename}" alt="Gambar User">
            <p><strong>Prediksi Kelas:</strong> {class_name}</p>
            <a href="/">🔄 Upload Gambar Lain</a>
        </div>
    </body>
    </html>
    '''

@app.route(f'/{upload_folder}/<filename>')
def tampilkan_gambar(filename):
    return send_from_directory(upload_folder, filename)

if __name__ == '__main__':
    app.run(debug=True)
