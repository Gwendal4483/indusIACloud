from pathlib import Path
import joblib
import pandas as pd
import os
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
import mlflow
import mlflow.sklearn
import time
import hashlib

DATA = Path("data/livraisons.csv")
ARTIFACTS = Path("artifacts")


# Préparation commune aux données d'entraînement et de prédiction
def preparer_entrees(demandes):

    demandes = demandes.copy()

    for col in ["date_demande", "creneau_debut", "creneau_fin"]:
        demandes[col] = pd.to_datetime(demandes[col], utc=True)

    demandes["heure_demande"] = demandes["date_demande"].dt.hour
    demandes["jour_semaine"] = demandes["date_demande"].dt.dayofweek
    demandes["mois"] = demandes["date_demande"].dt.month
    demandes["heure_creneau"] = demandes["creneau_debut"].dt.hour

    demandes["duree_creneau"] = (
        demandes["creneau_fin"] - demandes["creneau_debut"]
    ).dt.total_seconds() / 3600

    return demandes.drop(columns=[
        "colis_id",
        "date_demande",
        "creneau_debut",
        "creneau_fin",
        "actual_delivery_at",
        "is_late"
    ], errors="ignore")


# Construction du pipeline de prétraitement et du modèle
def construire_pipeline(modele):

    numeriques = [
        "poids_kg", "distance_km", "indice_congestion",
        "charge_depot_pct", "heure_demande", "jour_semaine",
        "mois", "heure_creneau", "duree_creneau"
    ]

    categorielles = [
        "depot_id", "code_postal", "meteo_zone"
    ]

    preprocessing = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeriques),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorielles)
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("modele", modele)
    ])


if __name__ == "__main__":

    # 1. Chargement et préparation des données
    demandes = pd.read_csv(DATA, dtype={"code_postal": "string"})
    demandes = demandes.sort_values("date_demande").reset_index(drop=True)

    y = demandes["is_late"]
    X = preparer_entrees(demandes)

    # 2. Découpage chronologique 60/20/20
    n = len(demandes)
    limite_train = int(n * 0.60)
    limite_val = int(n * 0.80)

    X_train = X.iloc[:limite_train]
    X_val = X.iloc[limite_train:limite_val]
    X_test = X.iloc[limite_val:]

    y_train = y.iloc[:limite_train]
    y_val = y.iloc[limite_train:limite_val]
    y_test = y.iloc[limite_val:]

    print("Train :", len(X_train))
    print("Validation :", len(X_val))
    print("Test :", len(X_test))

    # 3. Informations de reproductibilité
    empreinte = hashlib.sha256(DATA.read_bytes()).hexdigest()

    date_train_debut = demandes["date_demande"].iloc[0]
    date_train_fin = demandes["date_demande"].iloc[limite_train - 1]
    date_val_debut = demandes["date_demande"].iloc[limite_train]
    date_val_fin = demandes["date_demande"].iloc[limite_val - 1]
    date_test_debut = demandes["date_demande"].iloc[limite_val]
    date_test_fin = demandes["date_demande"].iloc[-1]

    # 4. Définition des 10 configurations
    configurations = [
        {
            "nom": "Baseline",
            "famille": "Dummy",
            "parametres": {"strategy": "most_frequent"},
            "modele": DummyClassifier(strategy="most_frequent")
        },

        {
            "nom": "Logistic_C_0.1",
            "famille": "LogisticRegression",
            "parametres": {"C": 0.1, "class_weight": "balanced"},
            "modele": LogisticRegression(
                C=0.1, max_iter=1000,
                class_weight="balanced", random_state=42
            )
        },
        {
            "nom": "Logistic_C_1",
            "famille": "LogisticRegression",
            "parametres": {"C": 1, "class_weight": "balanced"},
            "modele": LogisticRegression(
                C=1, max_iter=1000,
                class_weight="balanced", random_state=42
            )
        },
        {
            "nom": "Logistic_C_10",
            "famille": "LogisticRegression",
            "parametres": {"C": 10, "class_weight": "balanced"},
            "modele": LogisticRegression(
                C=10, max_iter=1000,
                class_weight="balanced", random_state=42
            )
        },

        {
            "nom": "RandomForest_depth_8",
            "famille": "RandomForest",
            "parametres": {"n_estimators": 100, "max_depth": 8},
            "modele": RandomForestClassifier(
                n_estimators=100, max_depth=8,
                class_weight="balanced", random_state=42, n_jobs=-1
            )
        },
        {
            "nom": "RandomForest_depth_12",
            "famille": "RandomForest",
            "parametres": {"n_estimators": 200, "max_depth": 12},
            "modele": RandomForestClassifier(
                n_estimators=200, max_depth=12,
                class_weight="balanced", random_state=42, n_jobs=-1
            )
        },
        {
            "nom": "RandomForest_depth_16",
            "famille": "RandomForest",
            "parametres": {"n_estimators": 200, "max_depth": 16},
            "modele": RandomForestClassifier(
                n_estimators=200, max_depth=16,
                class_weight="balanced", random_state=42, n_jobs=-1
            )
        },

        {
            "nom": "GradientBoosting_100",
            "famille": "GradientBoosting",
            "parametres": {"n_estimators": 100, "learning_rate": 0.05},
            "modele": GradientBoostingClassifier(
                n_estimators=100, learning_rate=0.05,
                max_depth=3, random_state=42
            )
        },
        {
            "nom": "GradientBoosting_150",
            "famille": "GradientBoosting",
            "parametres": {"n_estimators": 150, "learning_rate": 0.05},
            "modele": GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.05,
                max_depth=3, random_state=42
            )
        },
        {
            "nom": "GradientBoosting_200",
            "famille": "GradientBoosting",
            "parametres": {"n_estimators": 200, "learning_rate": 0.05},
            "modele": GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.05,
                max_depth=3, random_state=42
            )
        }
    ]

    # 5. Connexion à MLflow
    mlflow.set_tracking_uri(
        os.environ.get(
            "MLFLOW_TRACKING_URI",
            "http://127.0.0.1:5000"
        )
    )
    mlflow.set_experiment("Colisphere")

    ARTIFACTS.mkdir(exist_ok=True)
    dossier_modeles = ARTIFACTS / "modeles"
    dossier_modeles.mkdir(exist_ok=True)
    modeles_entraines = {}
    dossier_matrices = ARTIFACTS / "matrices_confusion"
    dossier_matrices.mkdir(exist_ok=True)

    resultats = []

    # 6. Un run MLflow par configuration
    for config in configurations:

        nom = config["nom"]
        modele = construire_pipeline(config["modele"])

        print(f"\nEntraînement : {nom}")

        with mlflow.start_run(run_name=nom) as run:

            # Enregistrement des paramètres
            mlflow.log_params(config["parametres"])
            mlflow.log_param("famille", config["famille"])
            mlflow.log_param("random_state", 42)
            mlflow.log_param("seuil_decision", 0.5)

            # Informations sur les données et le découpage
            mlflow.log_param("empreinte_sha256", empreinte)
            mlflow.log_param("nombre_lignes", n)
            mlflow.log_param("train_effectif", len(X_train))
            mlflow.log_param("validation_effectif", len(X_val))
            mlflow.log_param("test_effectif", len(X_test))
            mlflow.log_param("train_periode", f"{date_train_debut} -> {date_train_fin}")
            mlflow.log_param("validation_periode", f"{date_val_debut} -> {date_val_fin}")
            mlflow.log_param("test_periode", f"{date_test_debut} -> {date_test_fin}")

            # Entraînement et mesure du temps
            debut = time.perf_counter()
            modele.fit(X_train, y_train)
            duree = time.perf_counter() - debut

            chemin_modele = dossier_modeles / f"{nom}.joblib"
            joblib.dump(modele, chemin_modele)

            modeles_entraines[nom] = modele

            # Prédictions sur la validation
            predictions = modele.predict(X_val)
            probabilites = modele.predict_proba(X_val)

            classes = list(modele.named_steps["modele"].classes_)
            indice_retard = classes.index(1)
            probabilites_retard = probabilites[:, indice_retard]

            # Métriques de validation
            precision = precision_score(
                y_val, predictions, zero_division=0
            )
            rappel = recall_score(
                y_val, predictions, zero_division=0
            )
            f1 = f1_score(
                y_val, predictions, zero_division=0
            )
            auc = roc_auc_score(y_val, probabilites_retard)

            # F1 sur l'entraînement pour surveiller le surapprentissage
            f1_train = f1_score(
                y_train, modele.predict(X_train), zero_division=0
            )

            mlflow.log_metrics({
                "precision_validation": precision,
                "recall_validation": rappel,
                "f1_validation": f1,
                "roc_auc_validation": auc,
                "f1_train": f1_train,
                "duree_entrainement_secondes": duree
            })

            # Matrice de confusion enregistrée comme artefact CSV
            matrice = confusion_matrix(y_val, predictions, labels=[0, 1])
            matrice_df = pd.DataFrame(
                matrice,
                index=["Réel_0", "Réel_1"],
                columns=["Prédit_0", "Prédit_1"]
            )

            chemin_matrice = dossier_matrices / f"{nom}.csv"
            matrice_df.to_csv(chemin_matrice)
            mlflow.log_artifact(
                str(chemin_matrice),
                artifact_path="matrices_confusion"
            )

            # Signature et exemple d'entrée du pipeline
            exemple = X_train.head(5).copy()

            # Convertir les colonnes entières en nombres décimaux
            # pour éviter les problèmes de valeurs manquantes à l'inférence.
            colonnes_entieres = exemple.select_dtypes(include=["integer"]).columns
            exemple[colonnes_entieres] = exemple[colonnes_entieres].astype("float64")

            sortie_exemple = modele.predict(exemple)

            signature = mlflow.models.infer_signature(
                exemple,
                sortie_exemple
            )

            # Enregistrement du pipeline dans MLflow
            info_modele = mlflow.sklearn.log_model(
                sk_model=modele,
                name="pipeline",
                signature=signature,
                input_example=exemple,
                skops_trusted_types=[
                    "numpy.dtype",
                    "sklearn.tree._tree.Tree"
                ]
)

            resultats.append({
                "Configuration": nom,
                "Famille": config["famille"],
                "Precision": precision,
                "Recall": rappel,
                "F1_validation": f1,
                "ROC_AUC": auc,
                "F1_train": f1_train,
                "Duree_secondes": duree,
                "Run_ID": run.info.run_id,
                "Model_URI": info_modele.model_uri,
                "Fichier_modele": str(chemin_modele)
            })

            print("F1 validation :", round(f1, 3))
            print("Recall :", round(rappel, 3))
            print("Durée :", round(duree, 2), "secondes")
            print("Run ID :", run.info.run_id)

    # 7. Export du tableau comparatif
    tableau = pd.DataFrame(resultats)
    tableau.to_csv(
        ARTIFACTS / "resultats_mlflow.csv",
        index=False
    )

    # Sélection du meilleur modèle sur les résultats de validation
    candidats = tableau[tableau["Famille"] != "Dummy"]

    meilleur = candidats.sort_values(
        by=["Recall", "F1_validation"],
        ascending=False
    ).iloc[0]

    nom_meilleur = meilleur["Configuration"]
    modele_meilleur = modeles_entraines[nom_meilleur]

    # Sauvegarde séparée du meilleur modèle
    joblib.dump(modele_meilleur, ARTIFACTS / "meilleur_modele.joblib")

    print(f"Meilleur modèle : {nom_meilleur}")
    print("Sauvegardé dans artifacts/meilleur_modele.joblib")

    print("\nComparaison des configurations :")
    print(
        tableau[
            ["Configuration", "F1_validation", "Recall",
             "ROC_AUC", "Duree_secondes"]
        ].to_string(index=False)
    )

    print("\nLes 10 entraînements ont été enregistrés dans MLflow.")