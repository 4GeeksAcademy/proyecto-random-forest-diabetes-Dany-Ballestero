#from utils import db_connect
#engine = db_connect()

# your code here
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

print("Iniciando el entrenamiento en producción...")

# 1. Cargar los datos
url = "https://raw.githubusercontent.com/4GeeksAcademy/decision-tree-project-tutorial/main/diabetes.csv"
df = pd.read_csv(url)

# 2. Separar características y objetivo
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# 3. Dividir los datos
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Entrenar el modelo definitivo
modelo_rf = RandomForestClassifier(n_estimators=100, random_state=42)
modelo_rf.fit(X_train, y_train)

# 5. Guardar el modelo entrenado
joblib.dump(modelo_rf, 'random_forest_model.pkl')

print("✅ ¡Éxito! El modelo ha sido entrenado y guardado como 'random_forest_model.pkl'.")
