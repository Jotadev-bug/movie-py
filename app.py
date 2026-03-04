import streamlit as st
import pandas as pd
import os
from src.data_processing import get_processed_data
from src.recommender import MovieRecommender

st.set_page_config(page_title="Sistema de Recomendación de Películas", layout="centered", page_icon="🎬")

@st.cache_resource
def load_and_prepare_model():
    """
    Carga los datos y el modelo recomendador de manera eficiente usando la caché de Streamlit.
    """
    with st.spinner("Cargando Datos y Construyendo el Motor de Recomendación... Esto tomará un minuto."):
        df = get_processed_data()
        model = MovieRecommender(df)
    return model, df['title'].unique()

def main():
    st.title("🎬 Recomendador de Películas (Filtrado Colaborativo)")
    st.markdown("Descubre tu próxima película favorita basada en la similitud de los usuarios y tus emociones.")

    try:
        model, movies_list = load_and_prepare_model()
        
        st.subheader("Obtener Recomendaciones")
        
        # El usuario busca o selecciona una película
        selected_movie = st.selectbox(
            "Escribe o selecciona una película que te guste (ej. de referencia para el modelo):",
            movies_list,
            index=list(movies_list).index('Toy Story (1995)') if 'Toy Story (1995)' in movies_list else 0
        )
        
        # Emociones disponibles
        emotions = [
            "Cualquiera", 
            "Feliz / Divertido", 
            "Adrenalina / Emocionante", 
            "Melancólico / Profundo", 
            "Miedo / Tensión", 
            "Romántico", 
            "Intrigado / Misterioso"
        ]
        selected_emotion = st.selectbox("¿Qué emoción buscas sentir al ver la película?", emotions)
        
        num_recs = st.slider("Número de recomendaciones:", min_value=1, max_value=20, value=5)
        
        if st.button("Recomendar Películas"):
            with st.spinner("Buscando películas similares..."):
                recommendations = model.get_recommendations(selected_movie, n_recommendations=num_recs, emotion=selected_emotion)
                
                if recommendations and "similarity" in recommendations[0]:
                    emotion_text = "" if selected_emotion == "Cualquiera" else f" con vibra **{selected_emotion}**"
                    st.success(f"Top {len(recommendations)} películas similares a **{selected_movie}**{emotion_text}:")
                    
                    # Create columns for cards
                    cols = st.columns(min(3, len(recommendations)))
                    
                    for i, rec in enumerate(recommendations):
                        col = cols[i % 3]
                        with col:
                            st.markdown(f"**{i+1}. {rec['movie']}**")
                            # Convert dot product similarity to a % for better UX comprehension
                            sim_pct = min(100, max(0, int(rec['similarity'] * 100)))
                            st.caption(f"Similitud: {sim_pct}%")
                            st.divider()
                elif recommendations and "average_rating" in recommendations[0]:
                    st.warning(f"No tenemos suficientes datos para **{selected_movie}**. Aquí tienes algunas películas populares:")
                    for i, rec in enumerate(recommendations):
                        st.markdown(f"- **{rec['movie']}** (Calificación: {rec['average_rating']}, Votos: {rec['votes']})")
                else:
                    if selected_emotion != "Cualquiera":
                        st.error(f"No se han encontrado recomendaciones que encajen estrictamente con la emoción '{selected_emotion}'. ¡Prueba con otra película u otra emoción!")
                    else:
                        st.error("No se encontraron recomendaciones.")
                    
    except Exception as e:
        st.error(f"Error al cargar el sistema: {e}")
        if "No se encontraron los archivos" in str(e) or isinstance(e, FileNotFoundError):
            st.info("Asegúrate de haber ejecutado `python src/download_data.py` para obtener el dataset.")

if __name__ == "__main__":
    main()
