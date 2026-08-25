# Detector de texto: Humano vs IA

Inspirado en el paper StoryScope, pero usando el enfoque que el mismo paper demuestra
que detecta mejor en la práctica: **features estilométricas + TF-IDF + XGBoost**
(99%+ macro-F1 en el paper, vs. 93.2% del enfoque narrativo puro que requiere LLMs caros).

## Estructura

```
storyscope-detector/
├── common/
│   └── feature_extraction.py   # features estilométricas (compartido notebook + backend)
├── notebook/
│   └── 01_entrenamiento.ipynb  # ABRIR EN JUPYTERLAB — entrena y exporta el modelo
├── backend/
│   ├── app.py                  # FastAPI: sirve la página web Y el modelo, todo en un servidor
│   ├── static/
│   │   └── index.html          # la página web (frontend), servida por el mismo FastAPI
│   └── requirements.txt
├── data/
│   └── train.csv               # (tú lo agregas) dataset humano/IA etiquetado
└── model/                      # (se genera al correr el notebook)
```

**Ya no hay backend y frontend separados.** Un solo servidor (FastAPI) sirve la página web
y responde las predicciones. Es una sola app web, un solo comando, un solo puerto.

## Paso 1 — JupyterLab: entrenar el modelo

1. Consigue un dataset humano vs IA (ver opciones dentro del notebook, sección 1):
   - DAIGT-V2 en Kaggle
   - HC3 en Hugging Face
   - Tu propio corpus de cuentos etiquetados
2. Guárdalo como `data/train.csv` con columnas `text` y `label` (0=humano, 1=IA).
3. Abre `notebook/01_entrenamiento.ipynb` en JupyterLab y corre todas las celdas.
4. Al final se generan 4 archivos en `model/`:
   - `xgb_model.json`
   - `tfidf_vectorizer.pkl`
   - `scaler.pkl`
   - `feature_names.json`

## Paso 2 — VS Code: levantar la web (un solo comando)

```bash
cd backend
python -m venv venv
source venv/bin/activate        # en Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Abre el navegador en **`http://localhost:8000`** — ahí está la página completa (subir
archivo, pegar texto, ver resultado). No hay que abrir ningún otro archivo ni levantar
nada más; `/health` sigue disponible en `http://localhost:8000/health` para verificar
que el modelo cargó bien.

## Notas para la sustentación académica

- El notebook imprime `classification_report`, matriz de confusión y las features
  más importantes (`feature_importances_` de XGBoost) — todo eso te sirve como evidencia
  de que el modelo "detecta bien" y por qué.
- Si quieres agregar la capa narrativa inspirada en StoryScope (usar un LLM para sacar
  features como "explicitud temática" o "linealidad de la trama"), se puede sumar como
  columnas extra al vector de features antes de entrenar — el pipeline ya está preparado
  para eso (`common/feature_extraction.py` es el lugar donde agregarías esas features).
- El paper deja claro que el estilo (em-dashes, vocabulario, etc.) es "fugaz" — un modelo
  fine-tuneado puede imitarlo. Si en algún momento notas que el detector falla mucho con
  textos reescritos/parafraseados, esa es la señal de que conviene sumar la capa narrativa.
