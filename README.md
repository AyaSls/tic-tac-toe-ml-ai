# 🎮 Tic-Tac-Toe AI — Machine Learning Project

**Auteur·e(s) :** Aya Slassi, Bouthaina Tricha, Amina Douiri  
**Technologies :** Python, scikit-learn, Flask, HTML/CSS, JavaScript  

---

## Description

Ce projet consiste à créer une **IA capable de jouer au Tic-Tac-Toe** en utilisant **des modèles de Machine Learning**.  

- Le dataset est généré à partir de l’algorithme **Minimax**, mais l’IA apprend ensuite à prédire le meilleur coup via l’apprentissage supervisé.  
- Les modèles testés sont :
  - **K-Nearest Neighbors (KNN)**
  - **Support Vector Machine (SVM)**
  - **Decision Tree**
  - **Random Forest**

- Une **interface web interactive** permet de jouer contre l’IA et de comparer les modèles en temps réel.  
- Un **serveur Flask** expose une API pour effectuer les prédictions.

---

## Pipeline du projet

1. **Génération du dataset** (`train_models.py`)  
   - Exploration de tous les états possibles d’un plateau vide  
   - Calcul du meilleur coup pour l’IA avec Minimax  

2. **Entraînement des modèles ML** (`train_models.py`)  
   - Séparation en jeu d’entraînement et test  
   - Standardisation des données  
   - Entraînement de KNN, SVM, Decision Tree et Random Forest  
   - Sauvegarde des modèles et du scaler dans `/models`  

3. **Évaluation des modèles** (`evaluation.py`)  
   - Calcul des métriques : précision, rappel, F1-score, exactitude  
   - Mesure du temps moyen de prédiction  
   - Visualisation des performances et des temps de prédiction  

4. **Déploiement de l’IA** (`app.py`)  
   - Serveur Flask pour prédire le meilleur coup selon le modèle choisi  
   - Interface web interactive (`index.html`)  

---

## Résultats

| Modèle           | Précision |
|-----------------|-----------|
| Random Forest    | ~99%      |
| KNN              | ~99%      |
| SVM              | ~98%      |
| Decision Tree    | ~65%      |

> ⚡ La Random Forest et KNN offrent un très bon compromis précision/rapidité.  
> SVM est précis mais plus lent.  
> Decision Tree est rapide mais moins précis.




