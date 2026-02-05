import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.signal import convolve2d


def cargar_imagen_gris(path, size=(128,128)):
    img = Image.open(path).convert("L")
    img = img.resize(size)
    return np.array(img, dtype=np.float32)

def energia(img):
    return np.sum(np.abs(img))

# 2. Definir filtros 

sobel_h = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
], dtype=np.float32)

sobel_v = np.array([
    [-1,  0,  1],
    [-2,  0,  2],
    [-1,  0,  1]
], dtype=np.float32)

# 3. Cargar dataset

DATA_DIR = r"C:\Users\Harolt\Desktop\Sem-02-2025\Sem-01-2026\Computational Vision\Computer_Vision\Labs\Lab01\dataset"

clases = ["buildings", "trees"]

imagenes = {c: [] for c in clases}

for clase in clases:
    folder = os.path.join(DATA_DIR, clase)
    for img_name in os.listdir(folder):
        if img_name.lower().endswith((".jpg", ".png", ".jpeg")):
            path = os.path.join(folder, img_name)
            img_gray = cargar_imagen_gris(path)
            imagenes[clase].append((img_name, img_gray))

print("✓ Dataset cargado correctamente")

# NUEVA FUNCIÓN: Visualizar mapas de activación
def visualizar_mapas_activacion(img_original, resp_h, resp_v, titulo="Mapas de Activación"):
    """
    Muestra la imagen original y los mapas de activación de los filtros Sobel.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Imagen original
    axes[0].imshow(img_original, cmap='gray')
    axes[0].set_title('Imagen Original')
    axes[0].axis('off')
    
    # Mapa de activación Sobel Horizontal
    axes[1].imshow(resp_h, cmap='gray')
    axes[1].set_title(f'Sobel Horizontal\nEnergía: {energia(resp_h):.2f}')
    axes[1].axis('off')
    
    # Mapa de activación Sobel Vertical
    axes[2].imshow(resp_v, cmap='gray')
    axes[2].set_title(f'Sobel Vertical\nEnergía: {energia(resp_v):.2f}')
    axes[2].axis('off')
    
    plt.suptitle(titulo, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

# NUEVA FUNCIÓN: Visualizar múltiples imágenes de una clase
def visualizar_clase_completa(clase, num_imagenes=3):
 
    print(f"\n Mostrando mapas de activación para clase: {clase.upper()}")
    
    for i, (img_name, img) in enumerate(imagenes[clase][:num_imagenes]):
        resp_h = convolve2d(img, sobel_h, mode="same")
        resp_v = convolve2d(img, sobel_v, mode="same")
        
        visualizar_mapas_activacion(img, resp_h, resp_v, 
                                    titulo=f"{clase.upper()} - {img_name}")

# 4. Aplicar filtros y obtener energías

resultados = {c: [] for c in clases}

for clase in clases:
    print(f"\nEvaluando clase: {clase.upper()}")
    print("-"*40)

    for img_name, img in imagenes[clase]:

        resp_h = convolve2d(img, sobel_h, mode="same")
        resp_v = convolve2d(img, sobel_v, mode="same")

        e_h = energia(resp_h)
        e_v = energia(resp_v)

        resultados[clase].append((img_name, e_h, e_v))

        print(f"{img_name}: SobelH={e_h:.2f}, SobelV={e_v:.2f}")

# VISUALIZACIÓN DE MAPAS DE ACTIVACIÓN
print("\n" + "="*60)
print(" VISUALIZACIÓN DE MAPAS DE ACTIVACIÓN ")
print("="*60)

# Mostrar mapas para algunas imágenes de cada clase
for clase in clases:
    visualizar_clase_completa(clase, num_imagenes=2)  # Cambia el número según necesites

# 5. Calcular promedios por clase

perfil = {}

for clase in clases:
    e_h = np.array([r[1] for r in resultados[clase]])
    e_v = np.array([r[2] for r in resultados[clase]])

    perfil[clase] = {
        "promedio_h": np.mean(e_h),
        "promedio_v": np.mean(e_v)
    }

print("\n Perfiles de energía por clase ")
for c, p in perfil.items():
    print(f"{c}: H={p['promedio_h']:.2f} | V={p['promedio_v']:.2f}")

# 6. Función Clasificador

def clasificar(e_h, e_v):
    distancias = {}
    for c in clases:
        d = np.sqrt(
            (e_h - perfil[c]["promedio_h"])**2 +
            (e_v - perfil[c]["promedio_v"])**2
        )
        distancias[c] = d
    
    return min(distancias, key=distancias.get)

# 7. Clasificar todas las imágenes y calcular accuracy

print("\n CLASIFICANDO IMÁGENES ")

aciertos = 0
total = 0

for clase in clases:
    print(f"\nClase real: {clase.upper()}\n")
    
    for img_name, img in imagenes[clase]:

        # aplicar filtros
        resp_h = convolve2d(img, sobel_h, mode="same")
        resp_v = convolve2d(img, sobel_v, mode="same")

        e_h = energia(resp_h)
        e_v = energia(resp_v)

        pred = clasificar(e_h, e_v)

        correcto = (pred == clase)
        aciertos += int(correcto)
        total += 1

        print(f"{img_name}: Predicción={pred}   {' OK' if correcto else 'ERROR'}")


# 8. Mostrar Accuracy

accuracy = aciertos / total * 100

print(f" Accuracy total del clasificador: {accuracy:.2f}%")


# 9. Visualización del espacio de características

plt.figure(figsize=(7,6))

for clase in clases:
    e_h = [r[1] for r in resultados[clase]]
    e_v = [r[2] for r in resultados[clase]]
    plt.scatter(e_h, e_v, label=clase)

plt.xlabel("Energía  Horizontal")
plt.ylabel("Energía  Vertical")
plt.title("Espacio de características (H vs V)")
plt.legend()
plt.grid(True)
plt.show()