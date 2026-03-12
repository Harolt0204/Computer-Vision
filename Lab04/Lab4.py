import cv2
from matplotlib import pyplot as plt

# --- PASO 1 y 3 (Cargar Imagen) ---
# Usa tu ruta específica. Recuerda añadir 'r' antes de la comilla para Windows.
ruta_imagen = r'C:\Users\Harolt\Desktop\Sem-02-2025\Sem-01-2026\Computational Vision\Computer_Vision\Labs\Lab04\mi_image.jpg'

# Carga la imagen
image_bgr = cv2.imread(ruta_imagen)

# Verifica que se cargó
if image_bgr is None:
    print("Error: No se encontró la imagen. Revisa el nombre del archivo en la ruta.")
    exit()

# Creamos una copia para no dibujar sobre la imagen original
result_image = image_bgr.copy()


# --- PASO 5 y Actividad Individual (Dibujar Cajas y Texto) ---
# Usamos un grosor de línea de 5 y texto arriba de cada cuadro.
# OpenCV usa BGR (Azul, Verde, Rojo).

# OBJETO 1: Manzana (Verde - BGR: 0, 255, 0)
# Coordenadas: (x1, y1), (x2, y2)
cv2.rectangle(result_image, (70, 25), (120, 75), (0, 255, 0), 5)
cv2.putText(result_image, "Manzana", (60, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

# OBJETO 2: Naranja (Azul - BGR: 255, 0, 0)
# Coordenadas: (x1, y1), (x2, y2)
cv2.rectangle(result_image, (155, 25), (210, 80), (255, 0, 0), 5)
cv2.putText(result_image, "Naranja", (175, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

# OBJETO 3: Plátano (Rojo - BGR: 0, 0, 255)
# Coordenadas: (x1, y1), (x2, y2)
cv2.rectangle(result_image, (80, 105), (215, 155), (0, 0, 255), 5)
cv2.putText(result_image, "Platano", (165, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)


# --- PASO 6 y Actividad Individual (Mostrar Imagen Resultante) ---
# Convierte de BGR (OpenCV) a RGB (Matplotlib) para que los colores se vean bien
final_image_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)

# Muestra la imagen
plt.imshow(final_image_rgb)
plt.title('Detección Manual de Frutas')
plt.show()