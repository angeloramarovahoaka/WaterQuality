from flask import Flask, jsonify, request
from flask_cors import CORS
import psycopg2
from psycopg2 import OperationalError
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)
CORS(app)

# Configuration de la base de données
DB_NAME = "fish"
DB_USER = "ramaro"
DB_PASSWORD = "ramaro08"
DB_HOST = "localhost"

# Variables globales pour le modèle et le scaler
model = None
scaler = None

def get_connection():
    """Connexion à PostgreSQL"""
    try:
        return psycopg2.connect(
            dbname=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD,
            host=DB_HOST
        )
    except OperationalError as e:
        print(f"[ERREUR] Connexion PostgreSQL : {e}")
        return None

def rows_to_dicts(cursor):
    """Convertir les résultats en liste de dictionnaires"""
    columns = [desc[0] for desc in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]

def load_data():
    """Charger les données depuis la table water_quality"""
    query = "SELECT * FROM water_quality;"
    conn = get_connection()
    if not conn:
        raise Exception("Échec de connexion à la base de données")
    
    try:
        with conn.cursor() as cur:
            cur.execute(query)
            data = pd.DataFrame(rows_to_dicts(cur))
    finally:
        conn.close()
    
    return data

def initialize_model():
    """Initialiser le modèle et le scaler"""
    global model, scaler
    
    df = load_data()
    df.fillna(df.mean(), inplace=True)
    X = df.drop(['id', 'potability'], axis=1)
    y = df['potability']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)
    print(f"[INFO] Accuracy du modèle : {accuracy * 100:.2f}%")

def make_prediction(input_data):
    """Faire une prédiction avec le modèle"""
    if model is None or scaler is None:
        initialize_model()
    
    required_columns = [
        "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
        "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
    ]
    
    # Vérifier que toutes les colonnes sont présentes
    if not all(col in input_data for col in required_columns):
        missing = set(required_columns) - set(input_data.keys())
        raise ValueError(f"Colonnes manquantes : {missing}")
    
    # Préparer les données dans le bon ordre
    new_data = [input_data[col] for col in required_columns]
    new_data_scaled = scaler.transform([new_data])
    prediction = model.predict(new_data_scaled)
    
    return int(prediction[0])

# Initialiser le modèle au démarrage
try:
    initialize_model()
except Exception as e:
    print(f"[ERREUR] Initialisation du modèle échouée : {e}")

@app.route("/predict", methods=["POST"])
def predict_route():
    """Route de prédiction"""
    if not request.is_json:
        return jsonify({"error": "Content-Type doit être application/json"}), 415
    
    data = request.get_json()
    if not data:
        return jsonify({"error": "Aucune donnée fournie"}), 400

    try:
        prediction = make_prediction(data)
        return jsonify({"prediction": prediction})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Erreur de prédiction: {str(e)}"}), 500

@app.route("/overview")
def overview():
    """Route pour afficher toutes les données"""
    query = "SELECT * FROM water_quality;"
    conn = get_connection()
    if not conn:
        return jsonify({"error": "Connexion échouée"}), 500
    try:
        with conn.cursor() as cur:
            cur.execute(query)
            result = rows_to_dicts(cur)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()
@app.route("/correlation")
def correlation():
    """Route pour afficher la matrice de corrélation"""
    query = "SELECT * FROM water_quality;"
    conn = get_connection()
    if not conn:
        return jsonify({"error": "Connexion échouée"}), 500
    try:
        with conn.cursor() as cur:
            cur.execute(query)
            data = pd.DataFrame(rows_to_dicts(cur))
        
        # Calculer la matrice de corrélation
        correlation_matrix = data.corr()
        
        # Transformer en format [{"column": "col_name", "correlation": value}, ...]
        correlation_list = [
            {"column": col, "correlation": correlation_matrix["potability"][col]}
            for col in correlation_matrix.columns if col != "potability"
        ]
        
        return jsonify(correlation_list)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()

@app.route("/statistics")
def statistics():
    """Statistiques de base de la qualité de l'eau"""
    query = """
    SELECT
            COUNT(ph) AS ph_count,
            AVG(ph) AS ph_mean,
            STDDEV(ph) AS ph_std,
            MIN(ph) AS ph_min,
            PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY ph) AS ph_25,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ph) AS ph_50,
            PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY ph) AS ph_75,
            MAX(ph) AS ph_max,

            COUNT(Hardness) AS Hardness_count,
            AVG(Hardness) AS Hardness_mean,
            STDDEV(Hardness) AS Hardness_std,
            MIN(Hardness) AS Hardness_min,
            PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY Hardness) AS Hardness_25,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY Hardness) AS Hardness_50,
            PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY Hardness) AS Hardness_75,
            MAX(Hardness) AS Hardness_max,

            COUNT(Solids) AS Solids_count,
            AVG(Solids) AS Solids_mean,
            STDDEV(Solids) AS Solids_std,
            MIN(Solids) AS Solids_min,
            PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY Solids) AS Solids_25,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY Solids) AS Solids_50,
            PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY Solids) AS Solids_75,
            MAX(Solids) AS Solids_max,

            COUNT(Chloramines) AS Chloramines_count,
            AVG(Chloramines) AS Chloramines_mean,
            STDDEV(Chloramines) AS Chloramines_std,
            MIN(Chloramines) AS Chloramines_min,
            PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY Chloramines) AS Chloramines_25,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY Chloramines) AS Chloramines_50,
            PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY Chloramines) AS Chloramines_75,
            MAX(Chloramines) AS Chloramines_max,

            COUNT(Sulfate) AS Sulfate_count,
            AVG(Sulfate) AS Sulfate_mean,
            STDDEV(Sulfate) AS Sulfate_std, 
            MIN(Sulfate) AS Sulfate_min,
            PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY Sulfate) AS Sulfate_25,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY Sulfate) AS Sulfate_50,
            PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY Sulfate) AS Sulfate_75,
            MAX(Sulfate) AS Sulfate_max,

            COUNT(Conductivity) AS Conductivity_count,
            AVG(Conductivity) AS Conductivity_mean,
            STDDEV(Conductivity) AS Conductivity_std,
            MIN(Conductivity) AS Conductivity_min,
            PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY Conductivity) AS Conductivity_25,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY Conductivity) AS Conductivity_50,
            PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY Conductivity) AS Conductivity_75,
            MAX(Conductivity) AS Conductivity_max,

            COUNT(Organic_carbon) AS Organic_carbon_count,
            AVG(Organic_carbon) AS Organic_carbon_mean,
            STDDEV(Organic_carbon) AS Organic_carbon_std,
            MIN(Organic_carbon) AS Organic_carbon_min,
            PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY Organic_carbon) AS Organic_carbon_25,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY Organic_carbon) AS Organic_carbon_50,
            PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY Organic_carbon) AS Organic_carbon_75,
            MAX(Organic_carbon) AS Organic_carbon_max,

            COUNT(Trihalomethanes) AS Trihalomethanes_count,
            AVG(Trihalomethanes) AS Trihalomethanes_mean,
            STDDEV(Trihalomethanes) AS Trihalomethanes_std,
            MIN(Trihalomethanes) AS Trihalomethanes_min,
            PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY Trihalomethanes) AS Trihalomethanes_25,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY Trihalomethanes) AS Trihalomethanes_50,
            PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY Trihalomethanes) AS Trihalomethanes_75,
            MAX(Trihalomethanes) AS Trihalomethanes_max,

            COUNT(Turbidity) AS Turbidity_count,
            AVG(Turbidity) AS Turbidity_mean,
            STDDEV(Turbidity) AS Turbidity_std,
            MIN(Turbidity) AS Turbidity_min,
            PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY Turbidity) AS Turbidity_25,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY Turbidity) AS Turbidity_50,
            PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY Turbidity) AS Turbidity_75,    
            MAX(Turbidity) AS Turbidity_max,

            COUNT(Potability) AS Potability_count,
            MIN(Potability) AS Potability_min,
            PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY Potability) AS Potability_25,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY Potability) AS Potability_50,
            PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY Potability) AS Potability_75,
            MAX(Potability) AS Potability_max
        FROM water_quality;
"""
    conn = get_connection()
    if not conn:
        return jsonify({"error": "Connexion échouée"}), 500
    try:
        with conn.cursor() as cur:
            cur.execute(query)
            result = rows_to_dicts(cur)
        return jsonify(result[0] if result else {})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()


@app.route("/test")
def test():
    """Route test pour vérifier l’API"""
    return jsonify({"status": "OK", "message": "API en ligne 🚀"})

if __name__ == "__main__":
    app.run(debug=True)
