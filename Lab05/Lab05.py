import cv2
from ultralytics import YOLO

def detectar_postura():
    print("Cargando modelo...")
    model = YOLO('yolov8n-pose.pt')
    
    cap = cv2.VideoCapture(0)
    print("Cámara iniciada. Presiona 'q' para salir.")
    
    while cap.isOpened():
        exito, frame = cap.read()
        if not exito:
            break
            
        resultados = model(frame, stream=True, verbose=False)
        
        for resultado in resultados:
            frame = resultado.plot()
            
            if resultado.keypoints is None or len(resultado.keypoints.xy) == 0:
                continue
                
            puntos = resultado.keypoints.xy[0].cpu().numpy()
            
            
            if puntos.shape[0] < 7:
                continue
            
            # Extraer coordenadas
            nariz = puntos[0]
            hombro_izq = puntos[5]
            hombro_der = puntos[6]
            
            nariz_x, nariz_y = int(nariz[0]), int(nariz[1])
            hombro_izq_x, hombro_izq_y = int(hombro_izq[0]), int(hombro_izq[1])
            hombro_der_x, hombro_der_y = int(hombro_der[0]), int(hombro_der[1])
            
            # Asegurar que los puntos están dentro de la pantalla
            if nariz_y > 0 and hombro_izq_y > 0 and hombro_der_y > 0:
                promedio_hombros_y = (hombro_izq_y + hombro_der_y) / 2
                distancia_cuello = promedio_hombros_y - nariz_y
                ancho_hombros = abs(hombro_izq_x - hombro_der_x)
                
                if ancho_hombros > 0:
                    ratio_postura = distancia_cuello / ancho_hombros
                    
                    punto_medio_hombros = (int((hombro_izq_x + hombro_der_x)/2), int(promedio_hombros_y))
                    cv2.line(frame, (nariz_x, nariz_y), punto_medio_hombros, (0, 255, 255), 2)
                    
                    # Lógica de postura
                    if ratio_postura < 0.50:
                        texto = "ALERTA: POSTURA ENCORVADA"
                        color = (0, 0, 255) # Rojo
                    else:
                        texto = "BUENA POSTURA"
                        color = (0, 255, 0) # Verde
                        
                    cv2.putText(frame, texto, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

        cv2.imshow("Detector de Postura - Vision Computacional", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detectar_postura()