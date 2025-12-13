"""
Detector de Distancia con IA - Versión con Configuración Web
Todo se configura desde la interfaz web del navegador

Requisitos:
pip install opencv-python ultralytics numpy flask pillow

Uso:
1. Ejecuta este script en tu PC
2. Abre en tu navegador: http://localhost:5000
3. Configura la cámara desde la interfaz web
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
from flask import Flask, render_template_string, Response, stream_with_context, jsonify, request, redirect, url_for
import threading
import socket
import traceback

app = Flask(__name__)

class AIDistanceDetector:
    def __init__(self, camera_source=0):
        # Cargar modelo YOLO
        print("Cargando modelo YOLO...")
        self.model = YOLO('yolov8n.pt')
        
        # Abrir cámara
        print("Conectando con cámara...")
        self.cap = cv2.VideoCapture(camera_source)
        
        if isinstance(camera_source, str):
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            time.sleep(2)
        
        if not self.cap.isOpened():
            raise Exception("No se pudo abrir la cámara")
        
        # Leer un frame de prueba
        ret, test_frame = self.cap.read()
        if not ret or test_frame is None:
            raise Exception("No se puede leer frames de la cámara")
        
        print(f"✓ Cámara conectada - Resolución: {test_frame.shape[1]}x{test_frame.shape[0]}")
        
        # Parámetros de objetos conocidos (cm)
        self.KNOWN_DISTANCES = {
            # Personas y animales
            'person': 170,
            'dog': 50,
            'cat': 30,
            'bird': 15,
            'horse': 160,
            'sheep': 70,
            'cow': 150,
            'elephant': 300,
            'bear': 150,
            'zebra': 140,
            'giraffe': 300,
            
            # Vehículos
            'car': 150,
            'bicycle': 100,
            'motorcycle': 110,
            'bus': 300,
            'truck': 280,
            'boat': 200,
            'airplane': 400,
            'train': 350,
            
            # Muebles
            'chair': 90,
            'couch': 80,
            'bed': 50,
            'dining table': 75,
            'bench': 45,
            
            # Electrónicos
            'cell phone': 15,
            'laptop': 35,
            'tv': 60,
            'keyboard': 45,
            'mouse': 10,
            'remote': 18,
            
            # Cocina
            'bottle': 25,
            'cup': 12,
            'bowl': 15,
            'wine glass': 20,
            'fork': 20,
            'knife': 25,
            'spoon': 20,
            'microwave': 40,
            'oven': 70,
            'sink': 40,
            'refrigerator': 170,
            
            # Objetos personales
            'backpack': 45,
            'handbag': 35,
            'tie': 140,
            'suitcase': 70,
            'umbrella': 90,
            
            # Deportes
            'sports ball': 22,
            'baseball bat': 85,
            'skateboard': 80,
            'surfboard': 200,
            'tennis racket': 70,
            'skis': 180,
            'snowboard': 150,
            'kite': 60,
            'frisbee': 25,
            
            # Otros
            'book': 25,
            'clock': 30,
            'vase': 30,
            'scissors': 20,
            'teddy bear': 40,
            'potted plant': 40,
            'traffic light': 90,
            'fire hydrant': 80,
            'stop sign': 75,
            'parking meter': 150,
        }
        
        self.focal_length = 600
        self.colors = {}
        
        # Estado de alarma
        self.alarm_active = False
        self.closest_distance = float('inf')
        self.closest_object = None
        
        # Distancias de alarma (en cm)
        self.DANGER_DISTANCE = 150  # 1.5 metros
        self.WARNING_DISTANCE = 200  # 2 metros
        
        # Control de streaming
        self.running = True
        
        # Rotación del video
        self.rotation = 0
        
    def calculate_distance(self, real_height, pixel_height):
        if pixel_height == 0:
            return 0
        distance = (real_height * self.focal_length) / pixel_height
        return distance
    
    def get_color_for_class(self, class_name):
        if class_name not in self.colors:
            np.random.seed(hash(class_name) % 2**32)
            self.colors[class_name] = tuple(np.random.randint(100, 255, 3).tolist())
        return self.colors[class_name]
    
    def rotate_frame(self, frame):
        """Rota el frame según el ángulo configurado"""
        if self.rotation == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotation == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        elif self.rotation == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame
    
    def set_rotation(self, angle):
        """Establece el ángulo de rotación"""
        if angle in [0, 90, 180, 270]:
            self.rotation = angle
            return True
        return False
    
    def process_frame(self, frame):
        # Resetear estado de alarma
        self.alarm_active = False
        self.closest_distance = float('inf')
        self.closest_object = None
        
        # Redimensionar para procesamiento más rápido
        height, width = frame.shape[:2]
        max_width = 640
        if width > max_width:
            scale = max_width / width
            new_width = max_width
            new_height = int(height * scale)
            frame_resized = cv2.resize(frame, (new_width, new_height))
            scale_back = width / max_width
        else:
            frame_resized = frame.copy()
            scale_back = 1
        
        # Detección con YOLO
        results = self.model(frame_resized, conf=0.5, verbose=False, imgsz=640)
        
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Escalar coordenadas
                x1 = int(x1 * scale_back)
                y1 = int(y1 * scale_back)
                x2 = int(x2 * scale_back)
                y2 = int(y2 * scale_back)
                
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = self.model.names[cls]
                
                pixel_height = y2 - y1
                
                # Calcular distancia
                distance = None
                if class_name in self.KNOWN_DISTANCES:
                    real_height = self.KNOWN_DISTANCES[class_name]
                    distance = self.calculate_distance(real_height, pixel_height)
                    
                    if distance < self.closest_distance:
                        self.closest_distance = distance
                        self.closest_object = class_name
                
                # Determinar color según distancia
                if distance:
                    if distance < self.DANGER_DISTANCE:
                        box_color = (0, 0, 255)
                        self.alarm_active = True
                        thickness = 4
                    elif distance < self.WARNING_DISTANCE:
                        box_color = (0, 165, 255)
                        thickness = 3
                    else:
                        box_color = (0, 255, 0)
                        thickness = 2
                else:
                    box_color = self.get_color_for_class(class_name)
                    thickness = 2
                
                # Dibujar en el frame
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness)
                
                # Etiqueta
                if distance:
                    label = f"{class_name}: {distance:.0f}cm"
                else:
                    label = f"{class_name}"
                
                # Fondo para texto
                text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                cv2.rectangle(frame, (x1, y1 - text_size[1] - 10), 
                            (x1 + text_size[0] + 10, y1), box_color, -1)
                
                cv2.putText(frame, label, (x1 + 5, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Centro del objeto
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                cv2.circle(frame, (center_x, center_y), 6, box_color, -1)
                
                # Distancia grande si está cerca
                if distance and distance < self.WARNING_DISTANCE:
                    dist_text = f"{distance:.0f}cm"
                    cv2.putText(frame, dist_text, (center_x - 40, center_y + 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.5, box_color, 4)
        
        # Overlay de alarma
        if self.alarm_active:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), 
                         (0, 0, 255), 30)
            frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
            
            alert_text = f"¡PELIGRO! {self.closest_object.upper()}"
            alert_text2 = f"A {self.closest_distance:.0f}CM"
            
            text_size = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_DUPLEX, 2, 4)[0]
            text_x = (frame.shape[1] - text_size[0]) // 2
            text_y = 80
            
            cv2.rectangle(frame, (text_x - 20, text_y - text_size[1] - 20),
                         (text_x + text_size[0] + 20, text_y + 20), (0, 0, 255), -1)
            
            cv2.putText(frame, alert_text, (text_x, text_y),
                       cv2.FONT_HERSHEY_DUPLEX, 2, (255, 255, 255), 4)
            
            text_size2 = cv2.getTextSize(alert_text2, cv2.FONT_HERSHEY_DUPLEX, 1.5, 3)[0]
            text_x2 = (frame.shape[1] - text_size2[0]) // 2
            cv2.putText(frame, alert_text2, (text_x2, text_y + 60),
                       cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 3)
        
        # Indicador de estado
        status_color = (0, 0, 255) if self.alarm_active else (0, 255, 0)
        status_text = "ALERTA" if self.alarm_active else "SEGURO"
        cv2.circle(frame, (40, 40), 25, status_color, -1)
        cv2.putText(frame, status_text, (80, 50),
                   cv2.FONT_HERSHEY_DUPLEX, 1, status_color, 2)
        
        # Aplicar rotación
        frame = self.rotate_frame(frame)
        
        return frame
    
    def generate_frames(self):
        """Genera frames para streaming de video"""
        print("🎥 Iniciando streaming de video...")
        frame_count = 0
        
        while self.running:
            success, frame = self.cap.read()
            
            if not success or frame is None:
                time.sleep(0.05)
                continue
            
            try:
                processed_frame = self.process_frame(frame)
                
                ret, buffer = cv2.imencode('.jpg', processed_frame,
                                          [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                
                if not ret:
                    continue
                
                frame_bytes = buffer.tobytes()
                content_length = str(len(frame_bytes)).encode()
                
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n'
                       b'Content-Length: ' + content_length + b'\r\n\r\n' + frame_bytes + b'\r\n')
                
                frame_count += 1
                if frame_count % 30 == 0:
                    print(f"📹 Frames procesados: {frame_count}")
                
            except Exception as e:
                print(f"❌ Error procesando frame: {e}")
                traceback.print_exc()
                continue
    
    def get_alarm_status(self):
        """Retorna el estado de alarma"""
        return {
            'alarm': self.alarm_active,
            'distance': self.closest_distance if self.closest_distance != float('inf') else 0,
            'object': self.closest_object if self.closest_object else 'Ninguno'
        }
    
    def stop(self):
        """Detener el detector"""
        self.running = False
        try:
            self.cap.release()
        except Exception:
            pass

# Instancia global del detector
detector = None
camera_config = None

# Página de configuración inicial
CONFIG_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Configurar Detector de Distancia IA</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
            font-family: Arial, sans-serif;
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 20px;
        }
        .config-container {
            background: rgba(255, 255, 255, 0.95);
            border-radius: 20px;
            padding: 40px;
            max-width: 500px;
            width: 100%;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
        }
        h1 {
            color: #667eea;
            text-align: center;
            margin-bottom: 10px;
            font-size: 28px;
        }
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
            font-size: 14px;
        }
        .option-card {
            background: white;
            border: 3px solid #e0e0e0;
            border-radius: 15px;
            padding: 20px;
            margin-bottom: 20px;
            cursor: pointer;
            transition: all 0.3s;
        }
        .option-card:hover {
            border-color: #667eea;
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.3);
        }
        .option-card.selected {
            border-color: #667eea;
            background: #f0f4ff;
        }
        .option-header {
            display: flex;
            align-items: center;
            gap: 15px;
            margin-bottom: 10px;
        }
        .option-icon {
            font-size: 32px;
        }
        .option-title {
            font-size: 20px;
            font-weight: bold;
            color: #333;
        }
        .option-desc {
            color: #666;
            font-size: 14px;
            margin-left: 47px;
        }
        .ip-config {
            display: none;
            margin-top: 20px;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 10px;
        }
        .ip-config.show {
            display: block;
            animation: slideDown 0.3s ease;
        }
        @keyframes slideDown {
            from { opacity: 0; transform: translateY(-10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .form-group {
            margin-bottom: 15px;
        }
        label {
            display: block;
            margin-bottom: 5px;
            color: #333;
            font-weight: bold;
            font-size: 14px;
        }
        input {
            width: 100%;
            padding: 12px;
            border: 2px solid #ddd;
            border-radius: 8px;
            font-size: 16px;
            transition: border-color 0.3s;
        }
        input:focus {
            outline: none;
            border-color: #667eea;
        }
        .hint {
            font-size: 12px;
            color: #999;
            margin-top: 5px;
        }
        .start-btn {
            width: 100%;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 15px;
            border-radius: 10px;
            font-size: 18px;
            font-weight: bold;
            cursor: pointer;
            margin-top: 30px;
            transition: transform 0.2s;
        }
        .start-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
        .start-btn:active {
            transform: translateY(0);
        }
        .start-btn:disabled {
            background: #ccc;
            cursor: not-allowed;
        }
        .error-msg {
            background: #fee;
            color: #c33;
            padding: 10px;
            border-radius: 8px;
            margin-top: 15px;
            display: none;
        }
        .error-msg.show {
            display: block;
        }
    </style>
</head>
<body>
    <div class="config-container">
        <h1>🎯 Detector de Distancia IA</h1>
        <div class="subtitle">Configuración de Cámara</div>
        
        <form id="configForm" method="POST" action="/start_detector">
            <div class="option-card" onclick="selectOption(1)" id="option1">
                <div class="option-header">
                    <div class="option-icon">💻</div>
                    <div class="option-title">Webcam de PC</div>
                </div>
                <div class="option-desc">Usar la cámara integrada de tu computadora</div>
            </div>
            
            <div class="option-card" onclick="selectOption(2)" id="option2">
                <div class="option-header">
                    <div class="option-icon">📱</div>
                    <div class="option-title">Cámara IP del Celular</div>
                </div>
                <div class="option-desc">Conectar usando una app de cámara IP</div>
                
                <div class="ip-config" id="ipConfig">
                    <div class="form-group">
                        <label>📍 Dirección IP del Celular:</label>
                        <input type="text" name="ip" id="ipInput" placeholder="192.168.1.100">
                        <div class="hint">Ejemplo: 192.168.1.105 o 10.0.0.15</div>
                    </div>
                    
                    <div class="form-group">
                        <label>🔌 Puerto:</label>
                        <input type="text" name="port" id="portInput" value="8080" placeholder="8080">
                        <div class="hint">IP Webcam: 8080 | DroidCam: 4747</div>
                    </div>
                </div>
            </div>
            
            <input type="hidden" name="option" id="selectedOption" value="1">
            
            <button type="submit" class="start-btn" id="startBtn">
                🚀 Iniciar Detector
            </button>
            
            <div class="error-msg" id="errorMsg"></div>
        </form>
    </div>
    
    <script>
        let selectedOpt = 1;
        
        function selectOption(opt) {
            selectedOpt = opt;
            document.getElementById('selectedOption').value = opt;
            
            // Actualizar estilos
            document.getElementById('option1').classList.remove('selected');
            document.getElementById('option2').classList.remove('selected');
            document.getElementById('option' + opt).classList.add('selected');
            
            // Mostrar/ocultar config IP
            if (opt === 2) {
                document.getElementById('ipConfig').classList.add('show');
            } else {
                document.getElementById('ipConfig').classList.remove('show');
            }
        }
        
        document.getElementById('configForm').addEventListener('submit', function(e) {
            if (selectedOpt === 2) {
                const ip = document.getElementById('ipInput').value.trim();
                if (!ip) {
                    e.preventDefault();
                    document.getElementById('errorMsg').textContent = '⚠️ Por favor ingresa la dirección IP';
                    document.getElementById('errorMsg').classList.add('show');
                    return;
                }
            }
            
            document.getElementById('startBtn').disabled = true;
            document.getElementById('startBtn').textContent = '⏳ Conectando...';
        });
        
        // Seleccionar opción 1 por defecto
        selectOption(1);
    </script>
</body>
</html>
"""

# Página de visualización del detector
VIEWER_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Detector de Distancia IA</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
            font-family: Arial, sans-serif; 
            overflow-x: hidden;
        }
        .container { 
            width: 100vw; 
            min-height: 100vh; 
            display: flex; 
            flex-direction: column; 
            align-items: center; 
            justify-content: center; 
            padding: 10px; 
        }
        .video-container { 
            width: 98vw; 
            max-width: 1200px; 
            border-radius: 20px; 
            overflow: hidden; 
            box-shadow: 0 20px 60px rgba(0,0,0,0.5); 
            position: relative; 
            background: #000; 
        }
        #videoStream { 
            width: 100%; 
            height: auto; 
            display: block; 
            background: #000; 
        }
        .alarm-overlay { 
            position: fixed; 
            top: 0; 
            left: 0; 
            width: 100%; 
            height: 100%; 
            background: rgba(255, 0, 0, 0); 
            pointer-events: none; 
            transition: background 0.3s; 
            z-index: 1000; 
        }
        .alarm-overlay.active { 
            background: rgba(255, 0, 0, 0.3); 
            animation: pulse 0.5s infinite; 
        }
        @keyframes pulse { 
            0%, 100% { background: rgba(255, 0, 0, 0.3); } 
            50% { background: rgba(255, 0, 0, 0.6); } 
        }
        .status-bar { 
            background: rgba(0, 0, 0, 0.7); 
            color: white; 
            padding: 15px; 
            text-align: center; 
            font-size: 18px; 
            font-weight: bold; 
            margin-top: 10px; 
            border-radius: 10px; 
            width: 98vw; 
            max-width: 1200px; 
        }
        .status-bar.danger { 
            background: rgba(255, 0, 0, 0.9); 
            animation: blink 0.5s infinite; 
        }
        @keyframes blink { 
            0%, 100% { opacity: 1; } 
            50% { opacity: 0.6; } 
        }
        h1 { 
            color: white; 
            text-align: center; 
            margin-bottom: 20px; 
            text-shadow: 2px 2px 4px rgba(0,0,0,0.5); 
            font-size: 28px; 
        }
        .loading { 
            color: white; 
            font-size: 18px; 
            text-align: center; 
            padding: 20px; 
        }
        .controls { 
            display: flex; 
            gap: 10px; 
            margin-top: 15px; 
            flex-wrap: wrap; 
            justify-content: center;
        }
        .rotate-btn { 
            background: rgba(255, 255, 255, 0.2); 
            color: white; 
            border: 2px solid white; 
            padding: 12px 24px; 
            border-radius: 10px; 
            font-size: 16px; 
            font-weight: bold; 
            cursor: pointer; 
            transition: all 0.3s; 
            backdrop-filter: blur(10px);
        }
        .rotate-btn:active { 
            background: rgba(255, 255, 255, 0.4); 
            transform: scale(0.95); 
        }
        .distance-info {
            background: rgba(0, 0, 0, 0.7);
            color: white;
            padding: 10px;
            border-radius: 10px;
            margin-top: 10px;
            max-width: 1200px;
            width: 98vw;
            text-align: center;
            font-size: 14px;
        }
        .back-btn {
            background: rgba(255, 255, 255, 0.2);
            color: white;
            border: 2px solid white;
            padding: 10px 20px;
            border-radius: 10px;
            font-size: 14px;
            cursor: pointer;
            margin-top: 15px;
            text-decoration: none;
            display: inline-block;
            backdrop-filter: blur(10px);
        }
        .back-btn:hover {
            background: rgba(255, 255, 255, 0.3);
        }
    </style>
</head>
<body>
    <div class="alarm-overlay" id="alarmOverlay"></div>
    
    <div class="container">
        <h1>🎯 Detector de Distancia con IA</h1>
        
        <div class="video-container">
            <img id="videoStream" src="{{ url_for('video_feed') }}" alt="Video Stream">
            <div class="loading" id="loading">Cargando video...</div>
        </div>
        
        <div class="controls">
            <button class="rotate-btn" onclick="rotateVideo(0)">↑ 0°</button>
            <button class="rotate-btn" onclick="rotateVideo(90)">→ 90°</button>
            <button class="rotate-btn" onclick="rotateVideo(180)">↓ 180°</button>
            <button class="rotate-btn" onclick="rotateVideo(270)">← 270°</button>
        </div>
        
        <div class="status-bar" id="statusBar">
            Conectando...
        </div>
        
        <div class="distance-info">
            🔴 Peligro: < 150cm (1.5m) | 🟠 Advertencia: < 200cm (2m) | 🟢 Seguro: > 200cm
        </div>
        
        <a href="/stop" class="back-btn" onclick="return confirm('¿Detener el detector?')">
            ← Volver a Configuración
        </a>
    </div>
    
    <audio id="alarmSound">
        <source src="data:audio/wav;base64,UklGRnoGAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQoGAACBhYqFbF1fdJivrJBhNjVgodDbq2EcBj+a2/LDciUFLIHO8tiJNwgZaLvt559NEAxQp+PwtmMcBjiR1/LMeSwFJHfH8N2QQAoUXrTp66hVFApGn+DyvmwhBTGH0fPTgjMGHm7A7+OZSA0PVqzn7qxdGAg+mNz0yHInCR1rvu7mnEoOD1ms5/CtWRcJPJXY88p2KwYdcsLu45JBDAxPqOTrr1oTCkKX3PLLdSsGHW/A7eSXRAwMT6jk669aEwpCl9zyy3UrBh1vwO3kl0QMDEyo5OqvWBMKQJXa88p0LAYfb8Ps45JCDAw=" type="audio/wav">
    </audio>
    
    <script>
        const alarmOverlay = document.getElementById('alarmOverlay');
        const statusBar = document.getElementById('statusBar');
        const alarmSound = document.getElementById('alarmSound');
        const videoStream = document.getElementById('videoStream');
        const loading = document.getElementById('loading');
        let lastAlarmState = false;
        let beepInterval = null;
        let currentDistance = 0;
        
        const checkFrameLoaded = setInterval(() => {
            if (videoStream && videoStream.naturalWidth && videoStream.naturalWidth > 0) {
                loading.style.display = 'none';
                clearInterval(checkFrameLoaded);
            }
        }, 200);
        
        function rotateVideo(angle) {
            fetch('/rotate/' + angle)
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        console.log('Video rotado a ' + angle + '°');
                    }
                })
                .catch(err => console.error('Error rotando:', err));
        }
        
        function checkAlarmStatus() {
            fetch('/alarm_status')
                .then(response => response.json())
                .then(data => {
                    if (data.alarm) {
                        alarmOverlay.classList.add('active');
                        statusBar.classList.add('danger');
                        statusBar.innerHTML = `⚠️ ¡PELIGRO! ${data.object} a ${Math.round(data.distance)}cm`;
                        
                        if ('vibrate' in navigator) {
                            navigator.vibrate([200, 100, 200]);
                        }
                        
                        if (!lastAlarmState) {
                            alarmSound.play().catch(e => console.log('Audio:', e));
                        }
                        lastAlarmState = true;
                    } else {
                        alarmOverlay.classList.remove('active');
                        statusBar.classList.remove('danger');
                        statusBar.innerHTML = '✅ Todo despejado - Sin obstáculos cercanos';
                        
                        if (lastAlarmState) {
                            alarmSound.pause();
                            alarmSound.currentTime = 0;
                        }
                        lastAlarmState = false;
                    }
                })
                .catch(err => console.error('Error:', err));
        }
        
        setInterval(checkAlarmStatus, 400);
        
        if ('wakeLock' in navigator) {
            navigator.wakeLock.request('screen').catch(err => console.log('Wake lock:', err));
        }
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    """Página de configuración inicial"""
    return render_template_string(CONFIG_PAGE)

@app.route('/start_detector', methods=['POST'])
def start_detector():
    """Inicia el detector con la configuración seleccionada"""
    global detector, camera_config
    
    option = request.form.get('option')
    
    try:
        # Detener detector anterior si existe
        if detector:
            detector.stop()
            time.sleep(0.5)
        
        if option == '1':
            camera_source = 0
            print("\n📷 Usando webcam de la PC")
        else:
            ip = request.form.get('ip', '').strip()
            port = request.form.get('port', '8080').strip()
            camera_source = f"http://{ip}:{port}/video"
            print(f"\n📷 Conectando a cámara IP: {camera_source}")
        
        camera_config = camera_source
        detector = AIDistanceDetector(camera_source)
        
        print("✅ Detector iniciado correctamente")
        return redirect(url_for('viewer'))
        
    except Exception as e:
        print(f"❌ Error al iniciar detector: {e}")
        traceback.print_exc()
        return f"""
        <html>
        <head><meta charset="utf-8"></head>
        <body style="font-family: Arial; padding: 40px; background: #fee;">
            <h2 style="color: #c33;">❌ Error al conectar con la cámara</h2>
            <p><strong>Error:</strong> {str(e)}</p>
            <p>Posibles causas:</p>
            <ul>
                <li>La dirección IP es incorrecta</li>
                <li>El celular y la PC no están en la misma red WiFi</li>
                <li>La app de cámara IP no está ejecutándose</li>
                <li>El puerto es incorrecto</li>
            </ul>
            <a href="/" style="display: inline-block; margin-top: 20px; padding: 10px 20px; background: #667eea; color: white; text-decoration: none; border-radius: 5px;">← Volver a intentar</a>
        </body>
        </html>
        """

@app.route('/viewer')
def viewer():
    """Página de visualización del detector"""
    if not detector:
        return redirect(url_for('index'))
    return render_template_string(VIEWER_PAGE)

@app.route('/video_feed')
def video_feed():
    """Ruta de streaming de video"""
    if not detector:
        return "Detector no iniciado", 404
    
    response = Response(stream_with_context(detector.generate_frames()),
                        mimetype='multipart/x-mixed-replace; boundary=frame')
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    return response

@app.route('/alarm_status')
def alarm_status():
    """API para obtener estado de alarma"""
    if not detector:
        return jsonify({'alarm': False, 'distance': 0, 'object': 'Ninguno'})
    status = detector.get_alarm_status()
    return jsonify(status)

@app.route('/rotate/<int:angle>')
def rotate_video(angle):
    """API para rotar el video"""
    if not detector:
        return jsonify({'success': False, 'error': 'Detector no iniciado'}), 404
    if detector.set_rotation(angle):
        return jsonify({'success': True, 'angle': angle})
    return jsonify({'success': False, 'error': 'Ángulo inválido'}), 400

@app.route('/stop')
def stop_detector():
    """Detener el detector y volver a configuración"""
    global detector
    if detector:
        detector.stop()
        detector = None
    return redirect(url_for('index'))

def main():
    print("=== Detector de Distancia con IA ===")
    print("Configuración Web Completa\n")
    
    try:
        hostname = socket.gethostname()
        try:
            local_ip = socket.gethostbyname(hostname)
        except:
            local_ip = '127.0.0.1'
        
        print(f"✅ Servidor iniciado!")
        print(f"\n🌐 Abre en tu navegador:")
        print(f"   http://localhost:5000")
        print(f"   http://{local_ip}:5000")
        print(f"\n📱 Desde otro dispositivo en la misma red:")
        print(f"   http://{local_ip}:5000\n")
        
        app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)
        
    except KeyboardInterrupt:
        print("\n\n👋 Cerrando servidor...")
        if detector:
            detector.stop()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()