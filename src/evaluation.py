# ============================================================
# 🧠 Évaluation des Modèles ML — Tic-Tac-Toe AI
# Auteur : Aya Slassi
# Description :
#   Ce script charge les modèles entraînés (KNN, SVM, Decision Tree, Random Forest)
#   puis :
#     ✅ Évalue leurs performances sur le jeu de test
#     ✅ Calcule plusieurs métriques (Précision, Rappel, F1-score, Exactitude)
#     ✅ Mesure le temps moyen de prédiction
#     ✅ Génère deux visualisations :
#           - Comparaison des scores de performance
#           - Temps de prédiction par modèle
# ============================================================

import pandas as pd
import time
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score


# ============================================================
# 📂 1. Chargement du dataset et des modèles sauvegardés
# ============================================================

# Chargement du dataset généré précédemment (états du jeu + meilleur coup)
df = pd.read_csv('C:/Users/aya/PycharmProjects/ML_TP/ML_Projet_Correct/src/tictactoe_moves.csv')

# Séparation des variables explicatives (X) et de la cible (y)
X = df.drop('best_move', axis=1)
y = df['best_move']

# Division en ensembles d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Chargement du scaler (normalisation)
scaler = joblib.load('C:/Users/aya/PycharmProjects/ML_TP/ML_Projet_Correct/models/scaler_move.pkl')
X_test_s = scaler.transform(X_test)

# Dictionnaire contenant les noms des modèles et leurs fichiers
models = {
    'K-Nearest Neighbors': 'model_move_K-Nearest_Neighbors.pkl',
    'Support Vector Machine': 'model_move_Support_Vector_Machine.pkl',
    'Decision Tree': 'model_move_Decision_Tree.pkl',
    'Random Forest': 'model_move_Random_Forest.pkl'
}


# ============================================================
# 📊 2. Structure de stockage des résultats
# ============================================================
metrics = {
    'Modèle': [],
    'Précision': [],
    'Rappel': [],
    'F1-score': [],
    'Exactitude': [],
    'Temps de prédiction (ms)': []
}


# ============================================================
# 🧪 3. Évaluation de chaque modèle
# ============================================================

for model_name, model_file in models.items():
    # Chargement du modèle sauvegardé
    model = joblib.load(f'C:/Users/aya/PycharmProjects/ML_TP/ML_Projet_Correct/models/{model_file}')

    # Mesure du temps de prédiction
    start_time = time.time()
    y_pred = model.predict(X_test_s)
    prediction_time = time.time() - start_time

    # Calcul des métriques de performance
    metrics['Modèle'].append(model_name)
    metrics['Précision'].append(precision_score(y_test, y_pred, average='weighted'))
    metrics['Rappel'].append(recall_score(y_test, y_pred, average='weighted'))
    metrics['F1-score'].append(f1_score(y_test, y_pred, average='weighted'))
    metrics['Exactitude'].append(accuracy_score(y_test, y_pred))
    metrics['Temps de prédiction (ms)'].append(prediction_time * 1000)  # Conversion en ms


# Conversion des résultats en DataFrame Pandas
results_df = pd.DataFrame(metrics)


# ============================================================
# 📈 4. Visualisation des performances
# ============================================================

# --- 4.1 Graphique en barres : Comparaison des métriques (Précision, Rappel, F1, Exactitude)
plt.figure(figsize=(12, 6))
sns.set_theme(style="whitegrid")

# Transformation du DataFrame pour affichage avec seaborn
ax = sns.barplot(
    x='Modèle',
    y='value',
    hue='variable',
    data=pd.melt(results_df, id_vars=['Modèle'], value_vars=['Précision', 'Rappel', 'F1-score', 'Exactitude'])
)

plt.title('📊 Comparaison des métriques de performance', fontsize=14)
plt.ylabel('Score')
plt.ylim(0.4, 1.0)
plt.legend(loc='lower right')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('performance_metrics.png', dpi=300)
plt.close()


# --- 4.2 Graphique en ligne : Temps de prédiction par modèle
plt.figure(figsize=(10, 5))
sns.lineplot(
    x='Modèle',
    y='Temps de prédiction (ms)',
    data=results_df,
    marker='o',
    linewidth=2.5,
    markersize=10
)

plt.title('⏱️ Temps de prédiction moyen par modèle', fontsize=14)
plt.xticks(rotation=45)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('prediction_time.png', dpi=300)
plt.close()

print("✅ Visualisations générées : 'performance_metrics.png' et 'prediction_time.png'")


# ============================================================
# 💾 5. Sauvegarde des résultats d’évaluation
# ============================================================
results_df.to_csv(
    'C:/Users/aya/PycharmProjects/ML_TP/ML_Projet_Correct/models/model_evaluation_results.csv',
    index=False
)

print("📁 Résultats enregistrés dans 'model_evaluation_results.csv'")
