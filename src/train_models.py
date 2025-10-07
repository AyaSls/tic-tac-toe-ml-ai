# ============================================================
# 🎮 Tic-Tac-Toe — Génération de Dataset + Entraînement de Modèles ML
# Auteur : Aya Slassi
# Description :
#   Ce script :
#     1️⃣ Génère un dataset d'états de jeu Tic-Tac-Toe à partir de l'algorithme Minimax.
#     2️⃣ Entraîne plusieurs modèles de Machine Learning (KNN, SVM, Arbre, Forêt) 
#         pour prédire le meilleur coup à jouer pour l’IA.
#     3️⃣ Sauvegarde le scaler et les modèles entraînés dans un dossier `/models`.
# ============================================================

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import os


# ============================================================
# 🔢 Définition des combinaisons gagnantes (patterns)
# ============================================================
WIN_PATTERNS = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),   # Lignes
    (0, 3, 6), (1, 4, 7), (2, 5, 8),   # Colonnes
    (0, 4, 8), (2, 4, 6)               # Diagonales
]

# Convention :
#   0 = joueur humain (X)
#   1 = IA (O)
#  -1 = case vide


# ============================================================
# 🏁 Fonction : Vérifie si un joueur a gagné
# ============================================================
def check_winner(board):
    for a, b, c in WIN_PATTERNS:
        if board[a] != -1 and board[a] == board[b] == board[c]:
            return board[a]   # Retourne 0 ou 1 si gagnant trouvé
    return None               # Aucun gagnant


# ============================================================
# 🧠 Algorithme Minimax (sans profondeur)
#   Permet de trouver le meilleur coup pour l'IA
# ============================================================
def minimax(board, player):
    # Vérifie si la partie est terminée
    winner = check_winner(board)
    if winner is not None:
        return (1, None) if winner == 1 else (-1, None)  # 1 si IA gagne, -1 sinon

    # Si le plateau est plein -> match nul
    if all(cell != -1 for cell in board):
        return (0, None)

    # Initialisation du meilleur score selon le joueur
    best_score = -2 if player == 1 else 2
    best_move = None

    # Parcours de chaque case libre
    for i in range(9):
        if board[i] == -1:
            board[i] = player  # Joue le coup
            score, _ = minimax(board, 1 - player)  # Évalue le résultat
            board[i] = -1      # Annule le coup (backtracking)

            # Maximisation (IA) ou minimisation (humain)
            if (player == 1 and score > best_score) or (player == 0 and score < best_score):
                best_score, best_move = score, i

    return best_score, best_move


# ============================================================
# 🧩 Fonction : Génération du dataset d’entraînement
# ============================================================
def generate_dataset():
    rows = []

    def recurse(board, turn):
        # Condition d’arrêt : fin de partie
        if check_winner(board) is not None or all(c != -1 for c in board):
            return

        # Si c’est le tour de l’IA -> enregistre état + meilleur coup Minimax
        if turn == 1:
            _, move = minimax(board[:], 1)
            rows.append(board[:] + [move])

        # Explore tous les coups possibles (recherche exhaustive)
        for i in range(9):
            if board[i] == -1:
                board[i] = turn
                recurse(board, 1 - turn)
                board[i] = -1  # Annule le coup

    # Démarre à partir d’un plateau vide
    recurse([-1] * 9, 0)

    # Conversion en DataFrame Pandas
    df = pd.DataFrame(rows, columns=[f'c{i}' for i in range(9)] + ['best_move'])
    df.to_csv('tictactoe_moves.csv', index=False)
    print(f"✅ Dataset généré : {len(df)} états de jeu enregistrés.")
    return df


# ============================================================
# 🚀 Programme principal
# ============================================================
if __name__ == '__main__':
    # 1️⃣ Génération du dataset
    df = generate_dataset()
    print(df.head())
    print(df.isnull().sum())

    # Séparation des features (X) et de la cible (y)
    X = df.drop('best_move', axis=1)
    y = df['best_move']

    # 2️⃣ Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3️⃣ Standardisation des données
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # 4️⃣ Définition des modèles à tester
    models = {
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=3),
        'Support Vector Machine': SVC(probability=False),
        'Decision Tree': DecisionTreeClassifier(max_depth=5),
        'Random Forest': RandomForestClassifier(n_estimators=100)
    }

    # 5️⃣ Entraînement + Évaluation + Sauvegarde
    os.makedirs('../models', exist_ok=True)
    joblib.dump(scaler, '../models/scaler_move.pkl')

    for name, model in models.items():
        model.fit(X_train_s, y_train)
        acc = model.score(X_test_s, y_test)
        print(f"{name} - Précision test : {acc:.3f}")
        filename = f"../models/model_move_{name.replace(' ', '_')}.pkl"
        joblib.dump(model, filename)

    print("🎉 Entraînement terminé et modèles sauvegardés dans /models !")
