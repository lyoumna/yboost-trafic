import streamlit as st
import joblib
import numpy as np

# Chargement du modèle et encodeurs
model = joblib.load('model.pkl')
le_reseau = joblib.load('encoder_reseau.pkl')
le_ville = joblib.load('encoder_ville.pkl')
model_info = joblib.load('model_info.pkl')

# Config page
st.set_page_config(page_title="Prédiction Trafic RATP", page_icon="🚇", layout="centered")

st.title("🚇 Prédiction du Trafic RATP")
st.markdown("### Estimez l'affluence d'une station en 2021")
st.divider()

col1, col2 = st.columns(2)

with col1:
    reseau = st.selectbox("Réseau", le_reseau.classes_)
    ville = st.selectbox("Ville", le_ville.classes_)
    arrondissement = st.number_input("Arrondissement (Paris = 1-20, autre = 0)", min_value=0, max_value=20, value=0)

with col2:
    nb_correspondances = st.slider("Nombre de correspondances", 0, 5, 1)
    ligne_principale = st.number_input("Numéro de ligne principale", min_value=1, max_value=20, value=1)
    zone = st.selectbox("Zone", ["Paris", "Banlieue"])

st.divider()

if st.button("🔮 Prédire l'affluence", use_container_width=True):

    reseau_enc = le_reseau.transform([reseau])[0]
    ville_enc = le_ville.transform([ville])[0]
    zone_enc = 1 if zone == "Banlieue" else 0

    X = np.array([[arrondissement, nb_correspondances, ligne_principale,
                   reseau_enc, ville_enc, zone_enc]])

    prediction_log = model.predict(X)[0]
    prediction = int(np.expm1(prediction_log))

    st.success(f"### 👥 Affluence estimée : **{prediction:,} voyageurs**")

    pct = min(prediction / 34_000_000, 1.0)
    if pct < 0.3:
        niveau = "🟢 Faible affluence"
    elif pct < 0.6:
        niveau = "🟡 Affluence modérée"
    else:
        niveau = "🔴 Forte affluence"

    st.progress(pct, text=niveau)
    st.divider()
    st.caption(f"Modèle : Random Forest optimisé | R² = {model_info['r2_test']} | MAE = {model_info['mae']:,} voyageurs")
