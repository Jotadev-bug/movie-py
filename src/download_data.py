import os
import urllib.request
import zipfile

DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = "data"
ZIP_PATH = os.path.join(DATA_DIR, "ml-latest-small.zip")

def download_and_extract():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    print(f"Descargando dataset desde {DATA_URL}...")
    urllib.request.urlretrieve(DATA_URL, ZIP_PATH)
    print("Descarga completa.")
    
    print("Extrayendo archivo zip...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
        zip_ref.extractall(DATA_DIR)
    print("Extracción completa.")
    
    # Eliminamos el .zip para ahorrar espacio
    os.remove(ZIP_PATH)
    print("Limpieza completa. Los datos están listos en " + os.path.join(DATA_DIR, 'ml-latest-small'))

if __name__ == "__main__":
    download_and_extract()
