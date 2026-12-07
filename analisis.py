"""Compara modelos para predecir el tipo de aprendizaje."""

import argparse
import csv
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import xlwt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEMILLA = 42
N_PLIEGUES = 5
OBJETIVO = "Tipos de aprendizaje"
PUNTAJES = ["Clase magistral", "Taller", "Seminario", "Entrenamiento"]
CLASES = ["auditivo", "kinestésico", "visual"]
RED = "Red inicial (12)"
RED_DOBLE = "Red modificada (12, 12)"
LOGISTICA = "Logística multinomial"
ARBOL = "W-J48 (Weka)"
VECINOS = "K-NN (k=5)"
ENSAMBLE = "Ensamble"
COMPONENTES = [ARBOL, VECINOS, RED_DOBLE]

MAVEN = "https://repo.maven.apache.org/maven2/"
DEPENDENCIAS = {
    "nz/ac/waikato/cms/weka/weka-stable/3.8.6/weka-stable-3.8.6.jar":
        "932ea2f342b58fe45736389e9c426d5b5955e610d1f5f6485117f532068915e9",
    "nz/ac/waikato/cms/weka/thirdparty/bounce/0.18/bounce-0.18.jar":
        "bffff1505335c02256b7ab2ccffbe4aa4d3ac9fe14c17557809b7c9d99d666ca",
}

TITULO = xlwt.easyxf("font: name Calibri, bold on, height 300, colour_index dark_blue")
SUBTITULO = xlwt.easyxf("font: name Calibri, colour_index gray50")
CABECERA = xlwt.easyxf(
    "font: name Calibri, bold on, colour_index white; "
    "pattern: pattern solid, fore_colour dark_blue"
)
CUERPO = xlwt.easyxf("font: name Calibri")
PORCENTAJE = xlwt.easyxf("font: name Calibri", num_format_str="0.00%")


def preparar_weka(cache):
    cache.mkdir(parents=True, exist_ok=True)
    archivos = []
    for remoto, sha_esperado in DEPENDENCIAS.items():
        archivo = cache / Path(remoto).name
        if not archivo.exists():
            with urlopen(MAVEN + remoto, timeout=60) as respuesta:
                contenido = respuesta.read()
            if hashlib.sha256(contenido).hexdigest() != sha_esperado:
                raise ValueError(f"Contenido inesperado en la descarga de {archivo.name}")
            archivo.write_bytes(contenido)
        if hashlib.sha256(archivo.read_bytes()).hexdigest() != sha_esperado:
            raise ValueError(f"El archivo {archivo} no coincide con la versión esperada.")
        archivos.append(str(archivo))
    return os.pathsep.join(archivos)


def guardar_arff(ruta, entradas, clases):
    etiquetas = ("auditivo", "kinestesico", "visual")
    with ruta.open("w", encoding="ascii", newline="") as archivo:
        archivo.write("@relation aprendizajes\n")
        for i in range(entradas.shape[1]):
            archivo.write(f"@attribute predictor_{i + 1} numeric\n")
        archivo.write(f"@attribute clase {{{','.join(etiquetas)}}}\n@data\n")
        escritor = csv.writer(archivo)
        for entrada, clase in zip(entradas, clases, strict=True):
            escritor.writerow([*entrada, "?" if clase is None else etiquetas[clase]])


def predecir_j48(classpath, x_entrena, y_entrena, x_evalua):
    with tempfile.TemporaryDirectory() as carpeta:
        entrenamiento = Path(carpeta) / "entrenamiento.arff"
        evaluacion = Path(carpeta) / "evaluacion.arff"
        guardar_arff(entrenamiento, x_entrena, y_entrena)
        guardar_arff(evaluacion, x_evalua, [None] * len(x_evalua))
        proceso = subprocess.run(
            ["java", "-Djava.awt.headless=true", "-cp", classpath,
             "weka.classifiers.trees.J48", "-t", str(entrenamiento), "-T", str(evaluacion),
             "-v", "-o", "-classifications",
             "weka.classifiers.evaluation.output.prediction.CSV -distribution -decimals 12",
             "-C", "0.25", "-M", "2"],
            capture_output=True, text=True, check=True, timeout=60,
        )
    filas = list(csv.reader(proceso.stdout.splitlines()))
    filas = [fila for fila in filas if fila and fila[0].isdigit()]
    if [int(fila[0]) for fila in filas] != list(range(1, len(x_evalua) + 1)):
        raise RuntimeError(f"Weka no devolvió las predicciones esperadas.\n{proceso.stderr}")
    probabilidades = np.asarray([
        [float(valor.lstrip("*")) for valor in fila[4:]] for fila in filas
    ])
    predicciones = np.asarray([int(fila[2].split(":")[0]) - 1 for fila in filas])
    return probabilidades, predicciones


def modelos_python():
    def red(capas):
        return make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=capas, activation="relu", solver="lbfgs",
            max_iter=2000, alpha=0.01, random_state=SEMILLA,
        ))

    return {
        RED: red((12,)),
        RED_DOBLE: red((12, 12)),
        LOGISTICA: make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=1000,
        )),
        VECINOS: make_pipeline(StandardScaler(), KNeighborsClassifier(
            n_neighbors=5, weights="uniform", metric="euclidean",
        )),
    }


def evaluar(datos, classpath, incluir_id):
    predictores = ["ID", *PUNTAJES] if incluir_id else PUNTAJES
    x = datos[predictores].to_numpy()
    y = np.asarray([CLASES.index(clase) for clase in datos[OBJETIVO]])
    _, grupos = np.unique(datos[PUNTAJES].to_numpy(), axis=0, return_inverse=True)
    cv = StratifiedGroupKFold(n_splits=N_PLIEGUES, shuffle=True, random_state=SEMILLA)
    nombres = [RED, RED_DOBLE, LOGISTICA, ARBOL, VECINOS, ENSAMBLE]
    probabilidades = {nombre: np.full((len(y), len(CLASES)), np.nan) for nombre in nombres}
    predicciones = {nombre: np.full(len(y), -1, dtype=int) for nombre in nombres}
    pliegues = np.zeros(len(y), dtype=int)

    for numero, (entrena, prueba) in enumerate(cv.split(x, y, grupos), 1):
        if np.intersect1d(grupos[entrena], grupos[prueba]).size or pliegues[prueba].any():
            raise RuntimeError("La partición contiene perfiles filtrados o filas repetidas.")
        if not np.array_equal(np.unique(y[entrena]), np.arange(len(CLASES))):
            raise RuntimeError("Falta una clase en el entrenamiento de un pliegue.")
        pliegues[prueba] = numero
        for nombre, modelo in modelos_python().items():
            modelo.fit(x[entrena], y[entrena])
            probabilidades[nombre][prueba] = modelo.predict_proba(x[prueba])
            predicciones[nombre][prueba] = modelo.predict(x[prueba])
        prob_arbol, pred_arbol = predecir_j48(classpath, x[entrena], y[entrena], x[prueba])
        probabilidades[ARBOL][prueba] = prob_arbol
        predicciones[ARBOL][prueba] = pred_arbol

    probabilidades[ENSAMBLE] = np.mean([probabilidades[n] for n in COMPONENTES], axis=0)
    predicciones[ENSAMBLE] = probabilidades[ENSAMBLE].argmax(axis=1)
    for nombre, proba in probabilidades.items():
        if not np.allclose(proba.sum(axis=1), 1) or (predicciones[nombre] < 0).any():
            raise RuntimeError(f"Predicciones incompletas para {nombre}.")
    return y, pliegues, predicciones, probabilidades


def filas_metricas(y, predicciones, modelos):
    for nombre in modelos:
        pred = predicciones[nombre]
        yield [nombre, int(np.count_nonzero(y == pred)), len(y),
               accuracy_score(y, pred), f1_score(y, pred, average="macro")]


def tabla(libro, nombre, titulo, nota, cabeceras, filas, porcentajes=(), congelar=False):
    hoja = libro.add_sheet(nombre)
    ultima = len(cabeceras) - 1
    hoja.write_merge(0, 0, 0, ultima, titulo, TITULO)
    hoja.row(0).height_mismatch = True
    hoja.row(0).height = 480
    hoja.write_merge(1, 1, 0, ultima, nota, SUBTITULO)
    for col, etiqueta in enumerate(cabeceras):
        hoja.write(3, col, etiqueta, CABECERA)
        hoja.col(col).width = max(14, len(etiqueta) + 4) * 256
    for fila, valores in enumerate(filas, start=4):
        for col, valor in enumerate(valores):
            estilo = PORCENTAJE if col in porcentajes and isinstance(valor, float) else CUERPO
            hoja.write(fila, col, valor, estilo)
            if isinstance(valor, str):
                hoja.col(col).width = max(hoja.col(col).width, (len(valor) + 4) * 256)
    if congelar:
        hoja.set_panes_frozen(True)
        hoja.set_horz_split_pos(4)
        hoja.set_remove_splits(True)
    return hoja


def exportar(ruta, datos, y, pliegues, predicciones, probabilidades, modelos, matrices,
             incluir_id, incluir_probabilidades=False):
    libro = xlwt.Workbook(encoding="utf-8")
    tabla(libro, "Comparación", "Evaluación de modelos", "Validación cruzada de 5 pliegues.",
          ["Modelo", "Aciertos", "Total", "Exactitud", "F1 macro"],
          filas_metricas(y, predicciones, modelos), porcentajes=(3, 4))
    for hoja, modelo in matrices.items():
        matriz = confusion_matrix(y, predicciones[modelo], labels=range(len(CLASES)))
        filas = [[clase, *map(int, conteos), int(conteos.sum())]
                 for clase, conteos in zip(CLASES, matriz, strict=True)]
        filas.append(["Total predicho", *map(int, matriz.sum(axis=0)), int(matriz.sum())])
        tabla(libro, hoja, f"Contingencia · {modelo}", "Filas reales y columnas predichas.",
              ["Real / predicho", *CLASES, "Total real"], filas)

    columnas = [*datos.columns, "Pliegue", *modelos]
    filas = []
    for i, entrada in enumerate(datos.itertuples(index=False, name=None)):
        filas.append([*entrada, int(pliegues[i]),
                      *(CLASES[predicciones[m][i]] for m in modelos)])
    if incluir_probabilidades:
        columnas.extend(f"Prob. {clase}" for clase in CLASES)
        for fila, probabilidades_fila in zip(filas, probabilidades[ENSAMBLE], strict=True):
            fila.extend(map(float, probabilidades_fila))
    modelo_principal = modelos[-1] if incluir_probabilidades else modelos[0]
    columnas.append("Acierto del modelo principal")
    for fila, correcto in zip(filas, predicciones[modelo_principal] == y, strict=True):
        fila.append("Sí" if correcto else "No")
    indices_prob = range(len(columnas) - 4, len(columnas) - 1) if incluir_probabilidades else ()
    sufijo_id = "ID incluido." if incluir_id else "ID conservado para identificar la fila."
    tabla(libro, "Predicciones", "Predicciones fuera de muestra",
          f"Modelo principal: {modelo_principal}. {sufijo_id}",
          columnas, filas, porcentajes=indices_prob, congelar=True)
    libro.save(str(ruta))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=Path("Aprendizajes.csv"))
    parser.add_argument("--salida", type=Path, default=Path("resultados"))
    parser.add_argument("--weka", type=Path, default=Path(".weka"))
    parser.add_argument("--incluir-id", action="store_true", help="Incluye ID como predictor.")
    args = parser.parse_args()

    datos = pd.read_csv(args.datos, sep=";", encoding="cp1252")
    if datos.isna().any().any() or not datos["ID"].is_unique:
        parser.error("Se requieren filas completas e identificadores únicos.")
    if set(datos[OBJETIVO]) != set(CLASES):
        parser.error("Las clases esperadas son auditivo, kinestésico y visual.")
    classpath = preparar_weka(args.weka)
    y, pliegues, predicciones, probabilidades = evaluar(datos, classpath, args.incluir_id)
    args.salida.mkdir(parents=True, exist_ok=True)

    exportar(args.salida / "Red_neuronal.xls", datos, y, pliegues, predicciones,
             probabilidades, [RED, RED_DOBLE, LOGISTICA],
             {"Red inicial": RED, "Red modificada": RED_DOBLE, "Logística": LOGISTICA},
             args.incluir_id)
    exportar(args.salida / "Ensamble.xls", datos, y, pliegues, predicciones,
             probabilidades, [*COMPONENTES, ENSAMBLE],
             {"Contingencia": ENSAMBLE}, args.incluir_id, incluir_probabilidades=True)

    print("Modelo | Aciertos | Total | Exactitud | F1 macro")
    for nombre, aciertos, total, exactitud, f1 in filas_metricas(y, predicciones, predicciones):
        print(f"{nombre} | {aciertos} | {total} | {exactitud:.4%} | {f1:.4%}")
        print(confusion_matrix(y, predicciones[nombre], labels=range(len(CLASES))))
    for pliegue in range(1, N_PLIEGUES + 1):
        print(f"Pliegue {pliegue}: {np.bincount(y[pliegues == pliegue], minlength=3).tolist()}")


if __name__ == "__main__":
    main()
