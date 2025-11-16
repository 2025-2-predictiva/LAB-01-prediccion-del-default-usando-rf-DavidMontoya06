# flake8: noqa: E501
#
# En este dataset se desea pronosticar el default (pago) del cliente el próximo
# mes a partir de 23 variables explicativas.
#
#   LIMIT_BAL: Monto del credito otorgado. Incluye el credito individual y el
#              credito familiar (suplementario).
#         SEX: Genero (1=male; 2=female).
#   EDUCATION: Educacion (0=N/A; 1=graduate school; 2=university; 3=high school; 4=others).
#    MARRIAGE: Estado civil (0=N/A; 1=married; 2=single; 3=others).
#         AGE: Edad (years).
#       PAY_0: Historia de pagos pasados. Estado del pago en septiembre, 2005.
#       PAY_2: Historia de pagos pasados. Estado del pago en agosto, 2005.
#       PAY_3: Historia de pagos pasados. Estado del pago en julio, 2005.
#       PAY_4: Historia de pagos pasados. Estado del pago en junio, 2005.
#       PAY_5: Historia de pagos pasados. Estado del pago en mayo, 2005.
#       PAY_6: Historia de pagos pasados. Estado del pago en abril, 2005.
#   BILL_AMT1: Historia de pagos pasados. Monto a pagar en septiembre, 2005.
#   BILL_AMT2: Historia de pagos pasados. Monto a pagar en agosto, 2005.
#   BILL_AMT3: Historia de pagos pasados. Monto a pagar en julio, 2005.
#   BILL_AMT4: Historia de pagos pasados. Monto a pagar en junio, 2005.
#   BILL_AMT5: Historia de pagos pasados. Monto a pagar en mayo, 2005.
#   BILL_AMT6: Historia de pagos pasados. Monto a pagar en abril, 2005.
#    PAY_AMT1: Historia de pagos pasados. Monto pagado en septiembre, 2005.
#    PAY_AMT2: Historia de pagos pasados. Monto pagado en agosto, 2005.
#    PAY_AMT3: Historia de pagos pasados. Monto pagado en julio, 2005.
#    PAY_AMT4: Historia de pagos pasados. Monto pagado en junio, 2005.
#    PAY_AMT5: Historia de pagos pasados. Monto pagado en mayo, 2005.
#    PAY_AMT6: Historia de pagos pasados. Monto pagado en abril, 2005.
#
# La variable "default payment next month" corresponde a la variable objetivo.
#
# El dataset ya se encuentra dividido en conjuntos de entrenamiento y prueba
# en la carpeta "files/input/".
#
# Los pasos que debe seguir para la construcción de un modelo de
# clasificación están descritos a continuación.
#
#
# Paso 1.
# Realice la limpieza de los datasets:
# - Renombre la columna "default payment next month" a "default".
# - Remueva la columna "ID".
# - Elimine los registros con informacion no disponible.
# - Para la columna EDUCATION, valores > 4 indican niveles superiores
#   de educación, agrupe estos valores en la categoría "others".
# - Renombre la columna "default payment next month" a "default"
# - Remueva la columna "ID".
#
#
# Paso 2.
# Divida los datasets en x_train, y_train, x_test, y_test.
#
#
# Paso 3.
# Cree un pipeline para el modelo de clasificación. Este pipeline debe
# contener las siguientes capas:
# - Transforma las variables categoricas usando el método
#   one-hot-encoding.
# - Ajusta un modelo de bosques aleatorios (rando forest).
#
#
# Paso 4.
# Optimice los hiperparametros del pipeline usando validación cruzada.
# Use 10 splits para la validación cruzada. Use la función de precision
# balanceada para medir la precisión del modelo.
#
#
# Paso 5.
# Guarde el modelo (comprimido con gzip) como "files/models/model.pkl.gz".
# Recuerde que es posible guardar el modelo comprimido usanzo la libreria gzip.
#
#
# Paso 6.
# Calcule las metricas de precision, precision balanceada, recall,
# y f1-score para los conjuntos de entrenamiento y prueba.
# Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# Este diccionario tiene un campo para indicar si es el conjunto
# de entrenamiento o prueba. Por ejemplo:
#
# {'dataset': 'train', 'precision': 0.8, 'balanced_accuracy': 0.7, 'recall': 0.9, 'f1_score': 0.85}
# {'dataset': 'test', 'precision': 0.7, 'balanced_accuracy': 0.6, 'recall': 0.8, 'f1_score': 0.75}
#
#
# Paso 7.
# Calcule las matrices de confusion para los conjuntos de entrenamiento y
# prueba. Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'cm_matrix', 'dataset': 'train', 'true_0': {"predicted_0": 15562, "predicte_1": 666}, 'true_1': {"predicted_0": 3333, "predicted_1": 1444}}
# {'type': 'cm_matrix', 'dataset': 'test', 'true_0': {"predicted_0": 15562, "predicte_1": 650}, 'true_1': {"predicted_0": 2490, "predicted_1": 1420}}
#
# ...existing code...
from pathlib import Path
import zipfile
import pandas as pd
import gzip
import json
import os
import pickle
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# Cargar los datasets (soporta .csv y .zip que contiene un CSV)
def load_data(train_path, test_path):
    train_path = Path(train_path)
    test_path = Path(test_path)

    def _read(path):
        if not path.exists():
            raise FileNotFoundError(f"No se encontró: {path}")
        # si es zip, intentar leer directamente; si falla, extraer y leer
        if path.suffix == ".zip":
            try:
                return pd.read_csv(path, compression="zip", index_col=False)
            except Exception:
                with zipfile.ZipFile(path, "r") as z:
                    names = z.namelist()
                    # buscar el primer archivo .csv dentro del zip
                    csvs = [n for n in names if n.lower().endswith(".csv")]
                    if not csvs:
                        raise ValueError(f"No hay archivos CSV en {path}")
                    with z.open(csvs[0]) as f:
                        return pd.read_csv(f, index_col=False)
        else:
            return pd.read_csv(path, index_col=False)

    df_train = _read(train_path)
    df_test = _read(test_path)

    print("Datos cargados correctamente")
    return df_train, df_test

# Preprocesamiento básico: renombrar target, quitar ID, limpiar y agrupar niveles de EDUCATION
def preprocess_data(df, name):
    df = df.rename(columns={"default payment next month": "default"})
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
    df = df.dropna()
    # Agrupar niveles de EDUCATION mayores o iguales a 4 en 'others' (valor 4)
    if "EDUCATION" in df.columns:
        df["EDUCATION"] = df["EDUCATION"].apply(lambda x: x if x < 4 else 4)
    print(f"Preprocesamiento ({name}) finalizado")
    return df

# Separar características y objetivo
def split_features_target(df, target_name):
    X = df.drop(columns=[target_name])
    y = df[target_name]
    print("Separación X/y completada")
    return X, y

# Construir pipeline: one-hot para categóricas + RandomForest
def pipeline_definition():
    categorical_features = ["EDUCATION", "MARRIAGE", "SEX"]
    preprocessor = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)],
        remainder="passthrough",
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(random_state=42)),
        ]
    )
    print("Pipeline creado")
    return pipeline

# Buscar hiperparámetros con GridSearch (10 folds)
def hyperparameter_optimization(pipeline, X_train, y_train):
    param_grid = {
        "classifier__n_estimators": [100],
        "classifier__max_depth": [None],
        "classifier__min_samples_split": [10],
        "classifier__min_samples_leaf": [4],
        "classifier__max_features": [None],
    }
    gs = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=10,
        scoring="balanced_accuracy",
        verbose=1,
        n_jobs=-1,
    )
    gs.fit(X_train, y_train)
    print("GridSearch finalizado")
    return gs

# Guardar el estimador (modelo) comprimido con gzip
def save_model(model, model_path):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    # si se pasa GridSearchCV, guardar el mejor estimador
    to_save = getattr(model, "best_estimator_", model)
    with gzip.open(model_path, "wb") as f:
        pickle.dump(to_save, f)
    print(f"Modelo guardado en {model_path}")

# Calcular métricas y matriz de confusión (usa zero_division=0 para evitar errores)
def calculate_metrics(model, X, y, dataset_type):
    y_pred = model.predict(X)
    precision = precision_score(y, y_pred, zero_division=0)
    balanced_acc = balanced_accuracy_score(y, y_pred)
    recall = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)
    metrics = {
        "type": "metrics",
        "dataset": dataset_type,
        "precision": float(precision),
        "balanced_accuracy": float(balanced_acc),
        "recall": float(recall),
        "f1_score": float(f1),
    }
    cm = confusion_matrix(y, y_pred)
    cm_dict = {
        "type": "cm_matrix",
        "dataset": dataset_type,
        "true_0": {"predicted_0": int(cm[0, 0]), "predicted_1": int(cm[0, 1])},
        "true_1": {"predicted_0": int(cm[1, 0]), "predicted_1": int(cm[1, 1])},
    }
    print(f"Métricas calculadas para {dataset_type}")
    return metrics, cm_dict

# Guardar métricas en JSON lines
def save_metrics(metrics_list, metrics_path):
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        for m in metrics_list:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"Métricas guardadas en {metrics_path}")

# Flujo principal
def main():
    base = Path(__file__).parent.parent
    input_dir = base / "files" / "input"
    train_zip = input_dir / "train_data.csv.zip"
    test_zip = input_dir / "test_data.csv.zip"

    df_train, df_test = load_data(train_zip, test_zip)
    df_train = preprocess_data(df_train, "train")
    df_test = preprocess_data(df_test, "test")

    X_train, y_train = split_features_target(df_train, "default")
    X_test, y_test = split_features_target(df_test, "default")

    pipeline = pipeline_definition()
    gs = hyperparameter_optimization(pipeline, X_train, y_train)

    save_model(gs, base / "files" / "models" / "model.pkl.gz")

    # Guardar métricas de train y test usando el mejor estimador
    best = getattr(gs, "best_estimator_", gs)
    train_metrics, train_cm = calculate_metrics(best, X_train, y_train, "train")
    test_metrics, test_cm = calculate_metrics(best, X_test, y_test, "test")

    metrics = [train_metrics, test_metrics, train_cm, test_cm]
    save_metrics(metrics, base / "files" / "output" / "metrics.json")

if __name__ == "__main__":
    main()