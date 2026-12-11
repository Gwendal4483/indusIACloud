
import joblib
import pandas as pd

from pathlib import Path
from travail import preparer_entrees


MODELE_PATH = Path("artifacts/meilleur_modele.joblib")


def predire(demande):

    # Chargement du modèle sauvegardé
    modele = joblib.load(MODELE_PATH)

    # Préparation de la nouvelle demande
    df = pd.DataFrame([demande])
    X = preparer_entrees(df)

    # Prédiction
    prediction = modele.predict(X)[0]
    probabilite = modele.predict_proba(X)[0][1]

    print("\n--- Résultat de la prédiction ---")

    print("Retard détecté :", bool(prediction))
    print(f"Probabilité de retard : {probabilite:.2%}")

    return prediction


if __name__ == "__main__":

    # Exemple de nouvelle demande
    nouvelle_demande = {
        "colis_id": "CP-TEST-000001",
        "date_demande": "2026-12-10 08:00:00+00:00",
        "depot_id": "LYN",
        "code_postal": "69100",
        "poids_kg": 3.5,
        "distance_km": 32.4,
        "creneau_debut": "2026-12-10 10:00:00+00:00",
        "creneau_fin": "2026-12-10 12:00:00+00:00",
        "meteo_zone": "normal",
        "indice_congestion": 45,
        "charge_depot_pct": 65
    }

    predire(nouvelle_demande)
