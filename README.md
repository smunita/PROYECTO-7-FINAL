# 🧠 Proyecto Final – Clasificación de Sentimientos en Reseñas de Google Play

## 🎯 Objetivo
Desarrollar un modelo de *Machine Learning* capaz de identificar automáticamente si una reseña de usuario en Google Play Store tiene un **sentimiento positivo o negativo**.  
El proyecto aplica limpieza de datos, EDA, TF-IDF, modelado (Naive Bayes y Regresión Logística), tuning y despliegue de una API REST con Flask.

---

## 📊 Dataset
**Fuente:** Google Play Store User Reviews (Kaggle)  
Archivo: `googleplaystore_user_reviews.csv`

---

## ⚙️ Metodología (resumen)
1) **EDA y limpieza**: se eliminan nulos y duplicados; se usan solo clases *Positive* y *Negative*; se crea `y` (1=Positive, 0=Negative).  
2) **Vectorización TF-IDF** (unigramas y bigramas).  
3) **Modelos**: Naive Bayes y Regresión Logística, con **GridSearchCV** para tuning.  
4) **Métricas** (ejemplo real): Regresión Logística Tuned ≈ **Accuracy 0.91**, **F1 0.91**, **ROC-AUC 0.96**.  
5) **API REST** con Flask para predicciones.

---

## 🌐 API REST
**Endpoints:**
- `GET /health` → estado del servicio  
- `POST /predict` → recibe reseñas y devuelve `prediction` (0/1) + `confidence` (probabilidad)

**Ejemplo de request:**
```json
{"text": "This application provides an excellent user experience and performs flawlessly."}
