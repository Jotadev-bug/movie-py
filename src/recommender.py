import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class MovieRecommender:
    def __init__(self, data):
        self.data = data
        self.item_sim_df = None
        self.user_item_matrix = None
        self.popularity_df = None
        self.movie_genres = {}
        
        # Construir el estado del recomendador
        self._build_popularity_fallback()
        self._build_item_similarity()
        self._extract_genres()
        
    def _extract_genres(self):
        """
        Extrae y guarda los géneros de cada película para poder filtrar por emoción.
        """
        if 'genres' in self.data.columns:
            # Drop duplicates to keep a single genre string per movie title
            unique_movies = self.data[['title', 'genres']].drop_duplicates()
            self.movie_genres = dict(zip(unique_movies['title'], unique_movies['genres']))
        
    def _build_popularity_fallback(self):
        """
        Crea un mecanismo de respaldo basado en películas populares y bien valoradas.
        Calcula la puntuación promedio y el número de votos de cada película.
        """
        ratings_summary = self.data.groupby('title')['rating'].agg(['mean', 'count']).reset_index()
        # Filtramos películas con al menos un mínimo de votos (ej. 50)
        min_votes = 50
        popular = ratings_summary[ratings_summary['count'] >= min_votes]
        # Ordenamos por calificación y luego por cantidad de votos
        self.popularity_df = popular.sort_values(by=['mean', 'count'], ascending=[False, False])
        
    def _build_item_similarity(self):
        """
        Construye la matriz de similitud ítem-ítem basada en la similitud de cosenos
        de las valoraciones (ratings) de los usuarios.
        """
        # 1. Crear Matriz Usuario-Ítem (User-Item Matrix)
        self.user_item_matrix = self.data.pivot_table(
            index='userId', 
            columns='title', 
            values='rating'
        )
        
        # 2. Manejar la escasez de datos rellenando NaNs con 0
        self.user_item_matrix = self.user_item_matrix.fillna(0)
        
        # 3. Calcular la Similitud de Cosenos Ítem-Ítem
        # Transponemos la matriz porque queremos Similitud Basada en Ítems (columnas como vectores)
        item_sim = cosine_similarity(self.user_item_matrix.T)
        
        # Guardar como DataFrame para facilitar la búsqueda
        self.item_sim_df = pd.DataFrame(
            item_sim, 
            index=self.user_item_matrix.columns, 
            columns=self.user_item_matrix.columns
        )

    def get_recommendations(self, movie_title, n_recommendations=5, emotion="Cualquiera"):
        """
        Retorna las mejores N recomendaciones para una película dada.
        Si se especifica una emoción, filtra las recomendaciones para que coincidan.
        """
        # Limpieza robusta del input y verificación
        if movie_title not in self.item_sim_df.columns:
            # Respaldo de popularidad
            print(f"La película '{movie_title}' no se encontró en los datos de entrenamiento. Retornando películas populares.")
            return self.get_popular_movies(n_recommendations)
            
        # Extraer el vector de similitud para la película objetivo
        sim_scores = self.item_sim_df[movie_title]
        
        # Ordenar en orden descendente
        sim_scores = sim_scores.sort_values(ascending=False)
        
        # Eliminar la película misma de las recomendaciones
        sim_scores = sim_scores.drop(movie_title, errors='ignore')
        
        # Mapa de Emociones a Géneros (Películas recomendadas DEBEN tener uno de estos géneros)
        emotion_map = {
            "Cualquiera": None,
            "Feliz / Divertido": ["Comedy"],
            "Adrenalina / Emocionante": ["Action", "Adventure", "Thriller"],
            "Melancólico / Profundo": ["Drama"],
            "Miedo / Tensión": ["Horror", "Thriller"],
            "Romántico": ["Romance"],
            "Intrigado / Misterioso": ["Mystery", "Sci-Fi", "Fantasy"]
        }
        
        target_genres = emotion_map.get(emotion)
        
        recommendations = []
        for title, score in sim_scores.items():
            if target_genres:
                genres_str = self.movie_genres.get(title, "")
                movie_genres_list = list(genres_str.split('|'))
                
                # Revisar si hay alguna intersección
                has_emotion = any(g in movie_genres_list for g in target_genres)
                if not has_emotion:
                    continue  # Saltar película si no nos transmite la emoción
                    
            recommendations.append({"movie": title, "similarity": round(score, 4)})
            
            # Detenerse cuando tengamos la cantidad solicitada
            if len(recommendations) >= n_recommendations:
                break
                
        # Si no encontramos suficientes, retornamos los que encontramos.
        return recommendations

    def get_popular_movies(self, n_recommendations=5):
        """
        Retorna las mejores N películas populares.
        """
        top_n = self.popularity_df.head(n_recommendations)
        recommendations = [{"movie": row['title'], "average_rating": round(row['mean'], 2), "votes": row['count']} 
                           for _, row in top_n.iterrows()]
        return recommendations

if __name__ == "__main__":
    from src.data_processing import get_processed_data
    
    print("Cargando datos...")
    df = get_processed_data()
    print("Construyendo sistema de recomendación...")
    recommender = MovieRecommender(df)
    
    # Prueba de recomendaciones
    test_movie = "Toy Story (1995)"
    print(f"\nRecomendaciones para '{test_movie}' con emoción 'Adrenalina / Emocionante':")
    recs = recommender.get_recommendations(test_movie, emotion='Adrenalina / Emocionante')
    for rec in recs:
        print(rec)
