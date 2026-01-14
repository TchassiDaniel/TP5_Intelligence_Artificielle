# 🧠 TP5: Sequence Modeling & Attention Mechanisms

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12-orange.svg)](https://tensorflow.org/)
[![MLflow](https://img.shields.io/badge/MLflow-2.10-blue.svg)](https://mlflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**École Nationale Supérieure Polytechnique de Yaoundé (ENSPY)**  
Département de Génie Informatique - 5GI  
**Matière :** Intelligence Artificielle  
**Instructeur :** Dr. Louis Fippo Fitime

**Auteur :** TCHASSI DANIEL  
**Matricule :** 21P073

---

## 🎯 Objectifs d'Apprentissage

Ce projet met en œuvre des architectures de deep learning avancées pour le traitement de séquences, en se concentrant sur les mécanismes d'attention et les modèles à espace latent temporel. Les objectifs sont :

- **Implémenter** et visualiser un mécanisme d'attention simple (Scaled Dot-Product).
- **Construire** un modèle Séquence-à-Séquence (Seq2Seq) hybride avec un encodeur Bi-LSTM et un décodeur utilisant la Cross-Attention (Bahdanau).
- **Explorer** des architectures de recherche pour améliorer la gestion des dépendances temporelles à long terme dans les modèles vidéo.
- **Structurer** un projet de Machine Learning de manière modulaire et reproductible.
- **Maîtriser** le suivi d'expériences avec MLflow dans des scénarios complexes.

---

## 📁 Structure du Projet

```text
.
├── .github/workflows/
│   └── sequence-training.yml  # Workflow CI/CD pour lancer les entraînements
├── exercises/
│   ├── exercise_1_attention_layer.py   # Script pour l'Exercice 1 (Attention simple)
│   ├── exercise_2_seq2seq.py           # Script pour l'Exercice 2 (Seq2Seq avec Attention)
│   └── exercise_3_tap_improvement.py   # Script pour l'Exercice 3 (Challenge de recherche)
├── src/
│   ├── data/
│   │   └── synthetic.py              # Fonctions de génération de données
│   ├── layers/
│   │   └── attention.py              # Couches d'attention personnalisées
│   ├── models/
│   │   ├── seq2seq.py                # Modèle Seq2Seq (Encoder, Decoder)
│   │   └── tap_architectures.py      # Modèles pour le challenge de recherche
│   └── utils/
│       ├── analysis.py               # Fonctions d'analyse (ex: attention span)
│       ├── mlflow_utils.py           # Configuration MLflow
│       └── visualize.py              # Fonctions de visualisation
├── .dockerignore
├── .gitignore
├── Dockerfile
├── LICENSE
├── README.md
├── requirements.txt
└── main.py                          # Point d'entrée central pour exécuter les exercices
```

---

## 🚀 Contenu des Exercices du TP

### Exercice 1 : Maîtrise de l'Attention de Base

- **Fichier :** `exercises/exercise_1_attention_layer.py`
- **Objectif :** Implémenter une couche d'attention simple et l'intégrer à un GRU pour une tâche de classification de séquences. Cela permet de visualiser comment le modèle "se concentre" sur les parties pertinentes d'une séquence.
- **Expérience MLflow :** `TP5-Exercise1-BasicAttention`

### Exercice 2 : Séquence-à-Séquence avec Mémoire

- **Fichier :** `exercises/exercise_2_seq2seq.py`
- **Objectif :** Construire un modèle encodeur-décodeur pour la prédiction de séries temporelles. L'encodeur est un Bi-LSTM et le décodeur utilise une attention de type Bahdanau pour inspecter les états de l'encodeur à chaque étape.
- **Expérience MLflow :** `TP5-Exercise2-LSTM-Attention-Seq2Seq`

### Exercice 3 : Challenge de Recherche - Amélioration de l'Architecture TAP

- **Fichier :** `exercises/exercise_3_tap_improvement.py`
- **Objectif :** Proposer et implémenter une architecture innovante pour améliorer la modélisation des dépendances à long terme dans les séquences vidéo. Ce modèle combine un encodeur hiérarchique, un transformeur temporel et un module de mémoire externe.
- **Expérience MLflow :** `TP5-Exercise3-ImprovedTAP`

---

## 🛠️ Installation et Utilisation

### 1. Prérequis

- Python 3.10+
- Un environnement virtuel (`venv` est recommandé)
- Accès à un serveur MLflow (local ou distant) pour le suivi des expériences.

### 2. Installation

```bash
# 1. Clonez le dépôt et naviguez dans le dossier
git clone <votre-url-de-repo>
cd TP5_Intelligence_Artificielle

# 2. Créez et activez un environnement virtuel
python3 -m venv venv
source venv/bin/activate

# 3. Installez les dépendances
pip install -r requirements.txt
```

### 3. Configuration de l'Environnement (`.env`)

Avant de lancer un exercice, vous devez configurer la connexion à votre serveur MLflow. Créez un fichier nommé `.env` à la racine du projet et remplissez-le avec vos informations.

**Exemple de fichier `.env` :**

```env
# Adresse de votre serveur MLflow (obligatoire)
MLFLOW_TRACKING_URI=http://localhost:5000

# ----- Authentification (si votre serveur MLflow est protégé) -----
# MLFLOW_TRACKING_USERNAME=votre_nom_utilisateur
# MLFLOW_TRACKING_PASSWORD=votre_mot_de_passe

# ----- Stockage des artefacts sur S3/MinIO (optionnel) -----
# MLFLOW_S3_ENDPOINT_URL=http://localhost:9000
# AWS_ACCESS_KEY_ID=minioadmin
# AWS_SECRET_ACCESS_KEY=minioadmin
```

### 4. Exécution des Exercices

Le script `main.py` est le point d'entrée central pour toutes les expériences.

- **Lancer l'Exercice 1 (Attention Simple) :**
  ```bash
  python main.py --exercise 1
  ```
- **Lancer l'Exercice 2 (Seq2Seq) :**
  ```bash
  python main.py --exercise 2
  ```
- **Lancer l'Exercice 3 (Challenge de Recherche) :**
  ```bash
  python main.py --exercise 3
  ```
- **Lancer l'analyse théorique :**
  ```bash
  python main.py --exercise theory
  ```

---

## 📊 Suivi des Expériences avec MLflow

Chaque exécution d'un exercice est enregistrée comme une "run" dans une expérience MLflow dédiée. Vous pouvez y visualiser :

- Les **paramètres** utilisés (nombre d'époques, taille du batch, `latent_dim`...).
- Les **métriques** d'entraînement et de validation (`loss`, `accuracy`, `mae`...).
- Les **artefacts** générés, comme les visualisations des poids d'attention, les résumés de modèle, et le modèle entraîné lui-même.

---

## 🤖 Intégration Continue (CI/CD)

Le workflow situé dans `.github/workflows/sequence-training.yml` est configuré pour :

- Se déclencher à chaque `push` sur la branche `main`.
- Lancer les 3 exercices en parallèle en utilisant une stratégie de matrice.
- Enregistrer les logs et les artefacts de chaque exercice.
- Générer un rapport de synthèse des résultats.

---

## ⚖️ Licence

Ce projet est distribué sous la licence MIT. Voir le fichier [LICENSE](LICENSE) pour plus d'informations.
