# 🤖 Collision Avoidance System — Visión Artificial

Sistema modular de **evitación de colisiones en tiempo real** basado en visión artificial. Captura vídeo desde una cámara, estima la proximidad de obstáculos usando dos backends intercambiables (OpenCV o MiDaS), y toma decisiones de navegación mediante una **Máquina de Estados Finitos (FSM)** con histéresis.

Diseñado con principios **SOLID** y una arquitectura de capas con **Inyección de Dependencias**.

---

## 🎬 Demo rápida

```
┌──────────────────────────────────────────────────┐
│  COLLISION AVOIDANCE SYSTEM    [▶ FORWARD]       │
│                                                  │
│  ┌──────────┬──────────┬──────────┐              │
│  │  LEFT    │  CENTER  │  RIGHT   │              │
│  │ ████░░░░ │ ██░░░░░░ │ ████████ │              │
│  │  45%     │   25%    │  80%     │              │
│  └──────────┴──────────┴──────────┘              │
│  --- GROUND MASK ---                             │
│  [DEPTH MAP 🌡️]              FPS 12.4            │
└──────────────────────────────────────────────────┘
```

La consola muestra el estado FSM y cada cambio de acción con colores:

```
[FSM] state=CRUISING          L=0.05 C=0.12 R=0.03  action=FORWARD      t_in_state=4.2s
──────────────────────────────────────────────────────
  ■ ■  ACTION CHANGED → STOP
──────────────────────────────────────────────────────
[20:48:55] SIM-BOT ■  STOP  ⛔
```

---

## 📁 Estructura del Proyecto

```
Vision Artificial/
├── main.py                                  # 🎯 Composition Root (punto de entrada)
├── requirements.txt                         # Dependencias
├── .gitignore
│
├── perception/                              # 👁️  Percepción
│   ├── __init__.py
│   ├── obstacle_map.py                      # Contrato de datos (dataclass)
│   ├── vision_system.py                     # Captura + scoring + EMA + fail-safe
│   └── depth_estimators/
│       ├── __init__.py
│       ├── base_estimator.py                # ABC: interfaz de estimadores
│       ├── contour_estimator.py             # Estimador OpenCV (sin ML, sin GPU)
│       └── midas_estimator.py               # Estimador MiDaS / PyTorch (opcional)
│
├── brain/                                   # 🧠 Decisión
│   ├── __init__.py
│   ├── actions.py                           # Enum de acciones (FORWARD, STOP, etc.)
│   └── controller.py                        # FSM con histéresis y deadzone
│
├── actuators/                               # ⚙️  Actuación
│   ├── __init__.py
│   ├── robot_interface.py                   # ABC: contrato de robot
│   └── simulation_robot.py                  # Robot simulado (imprime en consola)
│
└── display/                                 # 🖥️  Visualización
    ├── __init__.py
    └── visualizer.py                        # HUD: zonas, badge, minimap, FPS
```

---

## ⚙️ Cómo funciona

### Flujo por frame

```
Cámara → [Hilo de captura] → frame más fresco
                                    │
            ┌───────────────────────┘
            ▼
    DepthEstimator.estimate(frame)     ← ContourEstimator o MiDaSEstimator
            │
            ▼  depth_map (H×W uint8, 255=cerca, 0=lejos)
    VisionSystem.compute_obstacle_map()
            │  1. Ground Mask (ignora suelo)
            │  2. ROI Crop (ignora bordes de lente)
            │  3. Fail-safe (píxeles=0 → 255, desconocido=peligro)
            │  4. ROI Weighting (mitad inferior = 1.5x peso)
            │  5. Percentil 90 por zona → score [0.0, 1.0]
            │  6. EMA smoothing (α=0.3)
            │  7. Noise floor clip (< 15% → 0%)
            │  8. Relative scoring (resta baseline)
            ▼
    ObstacleMap(left=0.05, center=0.42, right=0.03)
            │
            ├──► CollisionController.decide()  → FSM → Action.MANEUVERING
            │
            ├──► SimulationRobot.execute()     → consola con colores
            │
            └──► Visualizer.render()           → HUD en ventana OpenCV
```

### Máquina de Estados (FSM)

```mermaid
stateDiagram-v2
    [*] --> CRUISING
    CRUISING --> MANEUVERING : center ≥ 0.35 AND |L-R| ≥ 15%
    CRUISING --> EMERGENCY_STOP : center ≥ 0.55
    CRUISING --> RECOVERING : todas ≥ 0.70
    MANEUVERING --> CRUISING : center < 0.30 (histéresis)
    MANEUVERING --> EMERGENCY_STOP : center ≥ 0.55
    EMERGENCY_STOP --> CRUISING : center < 0.45 (histéresis)
    EMERGENCY_STOP --> RECOVERING : todas ≥ 0.70
    RECOVERING --> CRUISING : timer 1.5s + center < 0.30
```

| Estado | Acción | Comportamiento |
|--------|--------|---------------|
| `CRUISING` | `FORWARD` | Camino libre, avanza |
| `MANEUVERING` | `MOVE_LEFT` o `MOVE_RIGHT` | Obstáculo al frente, gira (dirección bloqueada) |
| `EMERGENCY_STOP` | `STOP` | Obstáculo crítico, detenido |
| `RECOVERING` | `REVERSE` | Todo bloqueado, retrocede por mínimo **1.5 segundos** |

**Características anti-oscilación:**
- **Histéresis**: entra a STOP con center ≥ 0.55, sale cuando center < 0.45
- **Deadzone 15%**: no gira si `|left - right| < 0.15`
- **Dirección bloqueada**: una vez elegido LEFT/RIGHT en MANEUVERING, no cambia hasta salir
- **Timer de RECOVERING**: mínimo 1.5s en reversa antes de re-evaluar

---

## 🛡️ Mecanismos Anti-Falsos Positivos

| Mecanismo | Dónde | Qué resuelve |
|-----------|-------|-------------|
| **Ground Mask** (40%) | `vision_system.py` | El suelo siempre está "cerca" → ignorar 40% inferior |
| **ROI Crop** (5%) | `vision_system.py` | Distorsión de barril en bordes del lente |
| **Fail-safe** (0→255) | `vision_system.py` | Materiales oscuros retornan 0 → tratar como peligro |
| **ROI Weighting** (1.5x) | `vision_system.py` | Mitad inferior del ROI tiene más peso (más cerca del robot) |
| **EMA** (α=0.3) | `vision_system.py` | Suaviza saltos entre frames (ruido temporal) |
| **Noise Floor** (15%) | `vision_system.py` | Elimina readings residuales del fondo |
| **Relative Scoring** | `vision_system.py` | Resta baseline para MiDaS (profundidad relativa) |
| **Percentil 90** | `vision_system.py` | Ignora el 10% de píxeles más ruidosos |
| **Gamma Correction** (1.8) | `midas_estimator.py` | Comprime scores medios, solo objetos muy cerca = peligro |
| **Percentile Norm** (2-98%) | `midas_estimator.py` | Evita que un pixel brillante colapse toda la escala |

---

## 🗺️ Backends de Profundidad

### ContourEstimator (default — sin GPU)
Estimador ligero basado en **detección de bordes** (Canny) + **análisis de contornos**. No usa modelos ML.

```
Frame → Grayscale → Blur → Canny → Dilate → Gradiente vertical → Contornos → Blend → uint8
```

### MiDaSEstimator (opcional — requiere PyTorch)
Usa el modelo **Intel MiDaS** para estimación monocular de profundidad. Produce mapas de profundidad de alta calidad.

```
Frame → RGB → Resize 256px → Transform → MiDaS inference → Upsample → Percentile norm → Invert → Gamma → uint8
```

| Modelo | Velocidad | Calidad | VRAM |
|--------|-----------|---------|------|
| `MiDaS_small` | ★★★★ (~10 FPS CPU) | ★★★ | ~500 MB |
| `DPT_Hybrid` | ★★★ | ★★★★ | ~1 GB |
| `DPT_Large` | ★★ | ★★★★★ | ~2 GB |

---

## 🚀 Instalación

```bash
# 1. Clonar el repositorio
git clone https://github.com/Ruhtenio/Vision_Artificial.git
cd Vision_Artificial

# 2. Crear entorno virtual
python -m venv venv

# 3. Activar
.\venv\Scripts\Activate.ps1   # Windows PowerShell
# source venv/bin/activate    # Linux/Mac

# 4. Instalar dependencias
pip install -r requirements.txt
```

Para usar MiDaS (opcional):
```bash
pip install torch torchvision timm
```

---

## ▶️ Ejecución

```bash
# Webcam por defecto (índice 0)
python main.py

# Estimador MiDaS
python main.py --estimator midas

# Cámara virtual (Camo, OBS, DroidCam)
python main.py --estimator midas --source 1

# Archivo de vídeo
python main.py --source ruta/al/video.mp4

# Modo headless (sin ventana OpenCV)
python main.py --no-display
```

### Flags de calibración en campo

```bash
python main.py --estimator midas --source 0 \
    --gamma 2.0              \  # Compresión de profundidad (1.0-4.0)
    --ground-mask 0.35       \  # % del frame inferior a ignorar (suelo)
    --noise-floor 0.20       \  # Scores bajo este % → 0
    --input-size 192         \  # Resolución de inferencia MiDaS (FPS vs calidad)
    --threshold-center 0.50  \  # Score para EMERGENCY_STOP
    --threshold-warning 0.30    # Score para MANEUVERING
```

```bash
# Ver todos los argumentos disponibles
python main.py --help
```

Presiona **`q`** en la ventana para salir, o **`Ctrl+C`** en el terminal.

---

## 🏗️ Principios SOLID

| Principio | Implementación |
|-----------|----------------|
| **S** — Single Responsibility | `VisionSystem` percibe, `Controller` decide, `Visualizer` dibuja |
| **O** — Open/Closed | Añadir `MiDaSEstimator` sin modificar nada existente |
| **L** — Liskov Substitution | `SimulationRobot` y `RealRobot` son intercambiables vía `RobotInterface` |
| **I** — Interface Segregation | `RobotInterface` y `DepthEstimator` son ABCs mínimas |
| **D** — Dependency Inversion | `main.py` inyecta concretos; módulos dependen de abstracciones |

---

## 🔌 Cómo conectar un Robot Real

1. Crea `actuators/real_robot.py` heredando de `RobotInterface`.
2. Implementa `move_forward`, `stop`, `rotate`, `reverse` con tu protocolo (serial, ROS, HTTP…).
3. En `main.py`, cambia **una sola línea**:

```python
# Antes:
robot = SimulationRobot()

# Después:
from actuators.real_robot import RealRobot
robot = RealRobot(port="COM3", baudrate=115200)
```

---

## 📋 Dependencias

| Paquete | Uso |
|---------|-----|
| `opencv-python` | Captura, procesamiento de imagen y display |
| `numpy` | Operaciones matriciales |
| `colorama` | Colores ANSI en consola (SimulationRobot) |
| `torch` *(opcional)* | Backend MiDaS |
| `torchvision` *(opcional)* | Transforms MiDaS |
| `timm` *(opcional)* | Backbone de MiDaS |

---

## 👤 Autor

**Ruhtenio** — [GitHub](https://github.com/Ruhtenio)
