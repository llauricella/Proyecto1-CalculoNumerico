# Librerias utilizadas para el proyecto
import cv2
import numpy as np
import matplotlib.pyplot as plt

#--------------------------------------------------------------------

# Cargamos la imagen
img = cv2.imread('G2.jpeg')
img = cv2.resize(img, (800, 800)) 

# Convertimos la imagen a grises
img_gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Aplicamos Canny edge detector con un suavizado Gaussiano
img_suavizada = cv2.GaussianBlur(img_gris, (7, 7), 0)

# Canny con sensibilidad en la imagen suavizada
bordes_canny = cv2.Canny(img_suavizada, 40, 135)

# Pintamos bordes negros para ignorar los marcos de la imagen
bordes_canny[:, 0:60] = 0 # Elimina la pared que da toma el sistema por contraste

#--------------------------------------------------------------------

# Extracción de las coordenadas del contorno superior
alto, ancho = bordes_canny.shape
x_superior = []
y_superior = []

for x in range(ancho):
    columna = bordes_canny[:, x]
    y_indices = np.where(columna == 255)[0]
    
    if len(y_indices) > 0:
        x_superior.append(x)
        y_superior.append(y_indices[0])

#--------------------------------------------------------------------

# Interpolación con splines
def seleccionar_nodos(x, y, num_nodos=60):
    indices = np.linspace(0, len(x) - 1, num_nodos, dtype=int)
    x_nodos, y_nodos = np.array(x)[indices], np.array(y)[indices]
    x_unicos, idx = np.unique(x_nodos, return_index=True)
    return x_unicos, y_nodos[idx]

# Calculamos los coheficientes del spline con la formula proporcionada
def calcular_coeficientes_spline(x, a):
    n = len(x) - 1
    h = np.diff(x)
    alpha = np.zeros(n)
    for i in range(1, n):
        alpha[i] = (3/h[i]) * (a[i+1] - a[i]) - (3/h[i-1]) * (a[i] - a[i-1])
        
    l = np.ones(n+1)
    mu = np.zeros(n+1)
    z = np.zeros(n+1)
    
    for i in range(1, n):
        l[i] = 2 * (x[i+1] - x[i-1]) - h[i-1] * mu[i-1]
        mu[i] = h[i] / l[i]
        z[i] = (alpha[i] - h[i-1] * z[i-1]) / l[i]
        
    c, b, d = np.zeros(n+1), np.zeros(n), np.zeros(n)
    
    for j in range(n-1, -1, -1):
        c[j] = z[j] - mu[j] * c[j+1]
        b[j] = (a[j+1] - a[j]) / h[j] - h[j] * (c[j+1] + 2*c[j]) / 3
        d[j] = (c[j+1] - c[j]) / (3 * h[j])
        
    return a, b, c, d

# Evaluamos los plines para elección
def evaluar_spline(x_nodos, a, b, c, d, x_eval):
    y_eval = []
    for x_val in x_eval:
        if x_val <= x_nodos[0]: j = 0
        elif x_val >= x_nodos[-1]: j = len(x_nodos) - 2
        else:
            j = np.searchsorted(x_nodos, x_val) - 1
            if j < 0: j = 0
            
        dx = x_val - x_nodos[j]
        y_val = a[j] + b[j]*dx + c[j]*(dx**2) + d[j]*(dx**3)
        y_eval.append(y_val)
    return np.array(y_eval)

# Seleccionamos 120 nodos que envuelvan a la figura en la curva superior correspondienmente
x_nodos, y_nodos = seleccionar_nodos(x_superior, y_superior, num_nodos=120)
a_coef, b_coef, c_coef, d_coef = calcular_coeficientes_spline(x_nodos, y_nodos)
x_curva = np.linspace(x_nodos[0], x_nodos[-1], 800)
y_curva = evaluar_spline(x_nodos, a_coef, b_coef, c_coef, d_coef, x_curva)

#--------------------------------------------------------------------

# Generación de la curva
plt.figure(figsize=(8, 8), dpi=100)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) 

# Trazamos los nodos y la curva
plt.plot(x_nodos, y_nodos, 'ro', label='Nodos Extraídos')
plt.plot(x_curva, y_curva, 'y-', linewidth=3, label='Spline Superior')

plt.title('Trazado del Contorno Superior con Splines Cúbicos')
plt.xlim(0, 800)
plt.ylim(800, 0)
plt.legend()
plt.tight_layout()
plt.show()