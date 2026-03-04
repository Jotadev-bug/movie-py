# Sistema de Recomendación de Películas

Este proyecto es un sistema de recomendación basado en filtrado colaborativo, construido en Python (Pandas y scikit-learn) utilizando el dataset de MovieLens. Está diseñado para ofrecer recomendaciones personalizadas basadas en las valoraciones de los usuarios y ahora cuenta con un **Filtro de Emociones**.

> **🌟 Contexto del Proyecto:**  
> Este proyecto surgió en las últimas semanas de mi periodo de prácticas en Win Innovación. Todo empezó intentando formatear un Excel complejo de más de 200 productos para un catálogo PunchOut conectado a SAP usando WooCommerce. Descubrí que usar Python en Google Colab me permitía automatizar horas de trabajo en segundos. Esa automatización tan sencilla despertó mi curiosidad por el lenguaje, lo que me llevó a pasar mis tardes investigando sobre análisis de datos y machine learning. Tras 3 semanas de dedicación intensa, el resultado es este sistema de recomendación.
> 
> 🔗 **Conecta conmigo en LinkedIn:** [Jesús David Cosano Domínguez](https://www.linkedin.com/in/jesús-david-cosano-domínguez/)

## Metodología

El sistema utiliza **Filtrado Colaborativo Basado en Ítems**:
1. Construye una **Matriz Usuario-Ítem** multidimensional donde las filas representan a los usuarios, las columnas a las películas, y los valores las calificaciones que les han dado.
2. Calcula la **Similitud Coseno** entre los vectores de las películas para encontrar cuáles tienen patrones de calificación similares.
3. Cuando un usuario solicita recomendaciones basadas en una película, el sistema devuelve las *N* mejores películas que tienen mayor similitud coseno con la original.

### Integración de Emociones
Se ha añadido la capacidad de filtrar por emociones:
- A las películas en el dataset se les extrajo una lista de géneros (Action, Comedy, Romance, etc.).
- Las opciones que el usuario elige (ej. "Feliz / Divertido", "Adrenalina / Emocionante") se mapean directamente a estos géneros.
- El sistema busca las películas más similares y filtra hasta encontrar aquellas que además pertenecen a géneros con ese tono "emocional".

### Lidiando con el "Cold Start" (Inicio en Frío)
Si el usuario busca una película desconocida para el entrenamiento, el sistema tiene un **Recomendador Basado en Popularidad** que devuelve, a modo de respaldo, aquellas películas con mejor calificación general que hayan superado un umbral mínimo de votos.

---

## Estructura del Proyecto

- `data/`: Contiene el dataset de MovieLens Small (se descarga automáticamente).
- `src/`: Módulos base en Python para carga de datos (`data_processing.py`), la lógica de similitud y recomendación (`recommender.py`), y pruebas matemáticas (`evaluation.py`).
- `notebooks/`: Espacio si se desea explorar los datos interactivamente en Jupyter (por hacer).
- `app.py`: Interfaz de usuario web construida en Streamlit.
- `requirements.txt`: Dependencias de Python necesarias.

## Instalación y Configuración

1. **Crear y activar un entorno virtual**:
   ```bash
   python -m venv venv
   # En Windows
   .\venv\Scripts\activate
   # En Mac/Linux
   source venv/bin/activate
   ```

2. **Instalar dependencias**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Descargar los datos**:
   ```bash
   python src/download_data.py
   ```

## Iniciar la Web App

Inicia la interfaz gráfica en Streamlit para obtener las recomendaciones:
```bash
streamlit run app.py
```
