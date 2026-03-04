import pandas as pd
import os

def load_data(data_dir="data/ml-latest-small"):
    """
    Carga los datos de películas y calificaciones (ratings) desde el directorio especificado.
    """
    movies_path = os.path.join(data_dir, "movies.csv")
    ratings_path = os.path.join(data_dir, "ratings.csv")
    
    if not os.path.exists(movies_path) or not os.path.exists(ratings_path):
        raise FileNotFoundError(f"No se encontraron los archivos en {data_dir}. Por favor, ejecuta download_data.py primero.")
        
    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)
    
    return movies, ratings

def clean_data(movies, ratings):
    """
    Limpia los datasets eliminando valores nulos y duplicados.
    """
    # Eliminar filas con valores nulos
    movies = movies.dropna()
    ratings = ratings.dropna()
    
    # Eliminar duplicados
    movies = movies.drop_duplicates()
    ratings = ratings.drop_duplicates()
    
    return movies, ratings

def merge_data(movies, ratings):
    """
    Une los datasets de películas y ratings utilizando movieId.
    """
    return pd.merge(ratings, movies, on="movieId", how="inner")

def get_processed_data(data_dir="data/ml-latest-small"):
    """
    Combina los pasos de cargar, limpiar y unir.
    """
    movies, ratings = load_data(data_dir)
    movies, ratings = clean_data(movies, ratings)
    merged_df = merge_data(movies, ratings)
    return merged_df

if __name__ == "__main__":
    df = get_processed_data()
    print(f"Datos procesados exitosamente. Dimensiones: {df.shape}")
    print(df.head())
