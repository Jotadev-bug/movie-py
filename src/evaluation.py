import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from src.data_processing import get_processed_data
from sklearn.metrics.pairwise import cosine_similarity

def evaluate_model(data):
    """
    Evalúa el enfoque básico de filtrado colaborativo basado en ítems usando RMSE.
    Para simplificar, calculamos la similitud en entrenamiento (train) y predecimos en prueba (test).
    """
    print("Dividiendo los datos en conjuntos de prueba y entrenamiento (test and train)...")
    # Dividir el dataset
    train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)
    
    print("Construyendo la matriz de similitud a partir de los datos de entrenamiento...")
    # Construir Matriz Usuario-Ítem
    train_matrix = train_data.pivot_table(index='userId', columns='title', values='rating').fillna(0)
    
    # Calcular similitudes de ítems
    item_sim = cosine_similarity(train_matrix.T)
    item_sim_df = pd.DataFrame(item_sim, index=train_matrix.columns, columns=train_matrix.columns)
    
    print("Evaluando predicciones en los datos de prueba...")
    y_true = []
    y_pred = []
    
    # Pre-calcular calificaciones de usuarios para mayor velocidad
    count = 0
    total = len(test_data)
    
    for idx, row in test_data.iterrows():
        user = row['userId']
        movie = row['title']
        actual_rating = row['rating']
        
        # Solo podemos predecir si tanto el usuario como la película estaban en nuestro conjunto de entrenamiento
        if user in train_matrix.index and movie in item_sim_df.columns:
            sim_scores = item_sim_df[movie]
            user_ratings_for_items = train_matrix.loc[user]
            
            rated_mask = user_ratings_for_items > 0
            
            if rated_mask.sum() > 0:
                weights = sim_scores[rated_mask]
                ratings = user_ratings_for_items[rated_mask]
                
                # Evitar división por cero
                if weights.sum() > 0:
                    pred = np.dot(ratings, weights) / weights.sum()
                    y_true.append(actual_rating)
                    y_pred.append(pred)
                    
        count += 1
        if count % 10000 == 0:
            print(f"Procesadas {count}/{total} muestras de prueba...")
            
    # Calcular RMSE
    if y_true and y_pred:
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        print(f"Evaluación completa. Se evaluaron {len(y_pred)} muestras.")
        print(f"Raíz del Error Cuadrático Medio (RMSE): {rmse:.4f}")
        return rmse
    else:
        print("No se pudo evaluar (no hay suficientes datos superpuestos).")
        return None

if __name__ == "__main__":
    print("Cargando datos preprocesados...")
    df = get_processed_data()
    evaluate_model(df)
