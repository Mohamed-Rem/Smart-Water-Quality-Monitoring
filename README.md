# Water Quality Monitoring System (IoT & AI)

Système intelligent de surveillance de la qualité de l’eau basé sur **Node-RED**, **InfluxDB** et **Python (Machine Learning)**.

---

## Fonctionnalités
- Collecte temps réel des données (**pH, température, turbidité, TDS**) via **MQTT**
- Visualisation en temps réel (Dashboard Node-RED)
- Stockage historique dans **InfluxDB**
- Export des données en **CSV**
- **Machine Learning (Python)** :
  - Classification : recommandation du type de poisson
  - Régression multi-sorties : prédiction température & humidité
- Alertes automatiques basées sur des seuils configurables

---

## Technologies
- Node-RED + Dashboard
- Mosquitto (MQTT)
- InfluxDB 2.x
- Python (scikit-learn, numpy, joblib)
- HTML / CSS / JavaScript (Dashboard)

---

## Architecture (résumé)
Capteurs / Simulateur → MQTT → Node-RED → InfluxDB  
Node-RED → Python (IA) → Dashboard & Alertes

---

## Utilisation rapide
1. Importer `flows.json` dans Node-RED  
2. Configurer MQTT et InfluxDB  
3. Lancer l’entraînement des modèles (`train_model.py`)  
4. Utiliser le Dashboard pour la supervision et la prédiction

---

## Sécurité
Les clés et tokens (**InfluxDB, API**) doivent être définis via **variables d’environnement**  
(ne jamais les publier sur GitHub).

---

## Auteur
**Mohamed Amine Remmas** – Développement complet du système (IoT, backend, data & IA)
