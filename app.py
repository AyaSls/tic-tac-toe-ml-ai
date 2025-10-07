# ============================================================
# 🎮 Tic-Tac-Toe — Serveur Flask pour IA et Modèles ML
# Auteur : Aya Slassi
# Description :
#   Cette application Flask fournit une API permettant de :
#     ✅ Charger les modèles de Machine Learning entraînés
#     ✅ Recevoir un état de plateau Tic-Tac-Toe (liste de 9 cases)
#     ✅ Prédire le meilleur coup à jouer selon le modèle choisi
#   L’interface web (index.html) permet d’interagir avec l’IA.
# ============================================================

import os
import glob
import joblib
import numpy as np
from flask import Flask, request, jsonify, render_template

# ============================================================
# 📁 1. Initialisation de l’application Flask
# ============================================================

# Détermine le répertoire racine du projet (chemin absolu)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Création de l’application Flask
# Le dossier 'templates' contient les fichiers HTML (interface utilisateur)
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, 'templates'))

# ============================================================
# ⚙️ 2. Chargement du scaler et des modèles ML entraînés
# ============================================================

# 🔹 Chargement du scaler (normalisation utilisée pendant l’entraînement)
scaler_path = os.path.join(BASE_DIR, 'models', 'scaler_move.pkl')
scaler = joblib.load(scaler_path)

# 🔹 Chargement dynamique de tous les modèles présents dans /models
models = {}

# Recherche de tous les fichiers commençant par 'model_move_'
pattern = os.path.join(BASE_DIR, 'models', 'model_move_*.pkl')

for filepath in glob.glob(pattern):
    # Exemple : model_move_Decision_Tree.pkl → "Decision Tree"
    filename = os.path.basename(filepath)
    key_raw = filename.replace('model_move_', '').replace('.pkl', '')
    model_name = key_raw.replace('_', ' ')

    # Chargement du modèle
    models[model_name] = joblib.load(filepath)


# ============================================================
# 🌐 3. Routes principales de l’application
# ============================================================

@app.route('/')
def home():
    """
    Route principale : affiche la page d’accueil du jeu.
    Le fichier 'index.html' doit être dans le dossier /templates.
    """
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Route API pour prédire le meilleur coup à jouer.
    Reçoit en JSON :
        {
            "board": [état du plateau],
            "model": "nom du modèle à utiliser"
        }
    Retourne en JSON :
        {
            "move": position prédite par le modèle (0–8)
        }
    """
    # Récupère les données envoyées par la requête POST
    data = request.json
    board = data.get('board', [])
    model_name = data.get('model')

    # Convertit le plateau en vecteur NumPy et applique la normalisation
    X = np.array(board).reshape(1, -1)
    Xs = scaler.transform(X)

    # Sélectionne le modèle demandé
    model = models.get(model_name)

    # Prédit le coup optimal
    move = int(model.predict(Xs)[0])

    # Retourne la réponse JSON
    return jsonify({'move': move})


# ============================================================
# 🚀 4. Exécution du serveur Flask en mode debug
# ============================================================
if __name__ == '__main__':
    # Démarre le serveur local sur http://127.0.0.1:5000/
    app.run(debug=True)
