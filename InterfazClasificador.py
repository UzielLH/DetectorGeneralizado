import tensorflow as tf
import numpy as np
import cv2
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os
import io

class AnalizadorPlantasApp:
    def __init__(self, ventana):
        self.ventana = ventana
        self.ventana.title("Analizador de Salud de Plantas - Universal")
        
        # Configurar pantalla completa sin maximizar automáticamente
        self.ventana.state('zoomed')  # Para Windows
        
        self.ventana.configure(bg="#F0F4F8")
        
        # Variables de configuración
        self.modelo = None
        self.ruta_modelo = None
        self.tipo_planta = "Planta"
        self.nombres_clases = ['Saludable', 'Enferma', 'Muerta']
        self.colores_clases = ['#4CAF50', '#FF9800', '#F44336']
        
        # Dimensiones de imagen para el modelo
        self.ALTURA_IMG = 224
        self.ANCHURA_IMG = 224
        
        # Variables para almacenar datos
        self.imagen_actual = None
        self.imagen_cv = None
        self.ruta_imagen = None
        
        # Umbral de confianza para detección OOD
        self.umbral_confianza_ood = 0.5
        
        # Mostrar diálogo de configuración inicial
        self.mostrar_dialogo_configuracion()

    def mostrar_dialogo_configuracion(self):
        """Muestra diálogo para cargar modelo y configurar clases"""
        dialogo = tk.Toplevel(self.ventana)
        dialogo.title("Configuración Inicial")
        dialogo.configure(bg="#F0F4F8")
        dialogo.transient(self.ventana)
        dialogo.grab_set()
        
        # Título
        tk.Label(
            dialogo,
            text="Configuración del Analizador",
            font=('Arial', 18, 'bold'),
            bg="#F0F4F8",
            fg="#263238"
        ).pack(pady=25)
        
        # Frame para selección de modelo
        frame_modelo = tk.LabelFrame(
            dialogo,
            text="Modelo de Clasificación",
            font=('Arial', 12, 'bold'),
            bg="#F0F4F8",
            fg="#263238",
            padx=25,
            pady=20
        )
        frame_modelo.pack(fill='x', padx=40, pady=15)
        
        self.label_modelo = tk.Label(
            frame_modelo,
            text="No se ha seleccionado ningún modelo",
            font=('Arial', 11),
            bg="#F0F4F8",
            fg="#666666",
            wraplength=450
        )
        self.label_modelo.pack(pady=8)
        
        ttk.Button(
            frame_modelo,
            text="📁 Seleccionar Modelo (.h5 o .keras)",
            command=lambda: self.seleccionar_modelo(dialogo),
            style="Large.TButton"
        ).pack(pady=8)
        
        # Frame para tipo de planta
        frame_planta = tk.LabelFrame(
            dialogo,
            text="Tipo de Planta",
            font=('Arial', 12, 'bold'),
            bg="#F0F4F8",
            fg="#263238",
            padx=25,
            pady=20
        )
        frame_planta.pack(fill='x', padx=40, pady=15)
        
        tk.Label(
            frame_planta,
            text="Nombre del tipo de planta:",
            font=('Arial', 11),
            bg="#F0F4F8",
            fg="#263238"
        ).pack(anchor='w', pady=(0, 8))
        
        self.entry_planta = tk.Entry(
            frame_planta,
            font=('Arial', 11),
            width=45
        )
        self.entry_planta.insert(0, "Planta")
        self.entry_planta.pack(pady=8)
        
        # Botón continuar
        ttk.Button(
            dialogo,
            text="✓ Continuar",
            command=lambda: self.aplicar_configuracion(dialogo),
            style="Accent.TButton"
        ).pack(pady=30)
        
        # Estilo para los botones
        style = ttk.Style()
        style.configure("Large.TButton", padding=(20, 12), font=('Arial', 11))
        style.configure("Accent.TButton", padding=(20, 12), font=('Arial', 12, 'bold'))
        
        # IMPORTANTE: Actualizar el diálogo para calcular su tamaño real
        dialogo.update_idletasks()
        
        # Obtener dimensiones reales del contenido
        ancho_dialogo = 600  # Ancho fijo deseado
        alto_dialogo = dialogo.winfo_reqheight()  # Alto basado en contenido
        
        # Obtener dimensiones de la pantalla
        ancho_pantalla = dialogo.winfo_screenwidth()
        alto_pantalla = dialogo.winfo_screenheight()
        
        # Calcular posición central
        x = (ancho_pantalla // 2) - (ancho_dialogo // 2)
        y = (alto_pantalla // 2) - (alto_dialogo // 2)
        
        # Aplicar geometría final
        dialogo.geometry(f"{ancho_dialogo}x{alto_dialogo}+{x}+{y}")
        
        # Hacer que el diálogo no sea redimensionable (opcional)
        dialogo.resizable(False, False)

    def seleccionar_modelo(self, dialogo):
        """Permite seleccionar un archivo de modelo"""
        ruta = filedialog.askopenfilename(
            title="Seleccionar modelo entrenado",
            filetypes=[
                ("Archivos de modelo", "*.h5 *.keras"),
                ("Modelo HDF5", "*.h5"),
                ("Modelo Keras", "*.keras"),
                ("Todos los archivos", "*.*")
            ]
        )
        
        if ruta:
            try:
                # Intentar cargar el modelo
                modelo_temp = tf.keras.models.load_model(ruta)
                self.ruta_modelo = ruta
                self.modelo = modelo_temp
                
                # Actualizar etiqueta
                nombre_archivo = os.path.basename(ruta)
                self.label_modelo.config(
                    text=f"✓ Modelo cargado: {nombre_archivo}",
                    fg="#4CAF50"
                )
                
                # Intentar detectar número de clases
                output_shape = modelo_temp.output_shape
                if isinstance(output_shape, tuple) and len(output_shape) >= 2:
                    num_clases = output_shape[-1]
                    if num_clases != 3:
                        messagebox.showinfo(
                            "Información",
                            f"El modelo tiene {num_clases} clases de salida.\n"
                            f"Asegúrate de configurar los nombres correctamente."
                        )
                
                print(f"✅ Modelo cargado exitosamente: {nombre_archivo}")
                
            except Exception as e:
                messagebox.showerror(
                    "Error",
                    f"No se pudo cargar el modelo:\n{str(e)}"
                )
                self.label_modelo.config(
                    text=f"❌ Error al cargar el modelo",
                    fg="#F44336"
                )

    def aplicar_configuracion(self, dialogo):
        """Aplica la configuración y cierra el diálogo"""
        if self.modelo is None:
            messagebox.showwarning(
                "Advertencia",
                "Debes seleccionar un modelo antes de continuar"
            )
            return
        
        # Obtener tipo de planta
        self.tipo_planta = self.entry_planta.get().strip()
        if not self.tipo_planta:
            self.tipo_planta = "Planta"
        
        # Nombres de clases FIJOS - siempre serán estos
        self.nombres_clases = ['Saludable', 'Enferma', 'Muerta']
        
        # Verificar que el número de clases coincida con el modelo
        output_shape = self.modelo.output_shape
        if isinstance(output_shape, tuple) and len(output_shape) >= 2:
            num_clases_modelo = output_shape[-1]
            if num_clases_modelo != 3:
                messagebox.showerror(
                    "Error de Compatibilidad",
                    f"El modelo tiene {num_clases_modelo} clases de salida.\n"
                    f"Este sistema requiere exactamente 3 clases:\n"
                    f"Saludable, Enferma, Muerta.\n\n"
                    f"Por favor, selecciona un modelo compatible."
                )
                return
        
        # Generar colores para las clases (siempre verde, naranja, rojo)
        self.colores_clases = ['#4CAF50', '#FF9800', '#F44336']
        
        dialogo.destroy()
        
        # Crear la interfaz principal
        self.crear_interfaz()

    def generar_colores_clases(self, num_clases):
        """Genera colores para las clases basándose en una paleta"""
        colores_base = [
            '#4CAF50',  # Verde (saludable)
            '#FF9800',  # Naranja (advertencia)
            '#F44336',  # Rojo (crítico)
            '#2196F3',  # Azul
            '#9C27B0',  # Púrpura
            '#FFEB3B',  # Amarillo
            '#00BCD4',  # Cian
            '#795548'   # Marrón
        ]
        
        # Si necesitamos más colores, repetir la paleta
        while len(colores_base) < num_clases:
            colores_base.extend(colores_base)
        
        return colores_base[:num_clases]

    def crear_interfaz(self):
        # Actualizar título de la ventana
        self.ventana.title(f"Analizador de Salud de Plantas - {self.tipo_planta}")
        
        # Contenedor principal con tamaños fijos
        self.frame_principal = tk.Frame(self.ventana, bg="#F0F4F8")
        self.frame_principal.pack(fill='both', expand=True, padx=30, pady=20)
        
        # Panel principal con pestañas
        self.panel_pestanas = ttk.Notebook(self.frame_principal)
        self.panel_pestanas.pack(fill='both', expand=True)
        
        # Primera pestaña: Análisis básico
        self.tab_basico = ttk.Frame(self.panel_pestanas)
        self.panel_pestanas.add(self.tab_basico, text="Análisis Básico")
        
        # Segunda pestaña: Análisis detallado
        self.tab_detallado = ttk.Frame(self.panel_pestanas)
        self.panel_pestanas.add(self.tab_detallado, text="Análisis Detallado")
        
        # Nueva pestaña: Visualización avanzada
        self.tab_avanzado = ttk.Frame(self.panel_pestanas)
        self.panel_pestanas.add(self.tab_avanzado, text="Visualización Avanzada")
        
        # Configurar pestaña de análisis básico
        self.configurar_tab_basico()
        
        # Configurar pestaña de análisis detallado
        self.configurar_tab_detallado()
        
        # Configurar pestaña de visualización avanzada
        self.configurar_tab_avanzado()

    def configurar_tab_basico(self):
        # Crear un canvas con scrollbar para toda la pestaña
        self.canvas_basico = tk.Canvas(self.tab_basico, bg="#F0F4F8")
        scrollbar_basico = ttk.Scrollbar(self.tab_basico, orient="vertical", command=self.canvas_basico.yview)
        
        # Configurar el canvas para usar el scrollbar
        self.canvas_basico.configure(yscrollcommand=scrollbar_basico.set)
        
        # Colocar el canvas y el scrollbar
        scrollbar_basico.pack(side="right", fill="y")
        self.canvas_basico.pack(side="left", fill="both", expand=True)
        
        # Crear un frame dentro del canvas que contendrá todos los widgets
        self.frame_contenido_basico = tk.Frame(self.canvas_basico, bg="#F0F4F8")
        
        # Crear una "ventana" en el canvas que mostrará el frame
        self.window_basico = self.canvas_basico.create_window((0, 0), window=self.frame_contenido_basico, anchor="n")
        
        # Marco superior centrado con tamaños fijos
        frame_superior = tk.Frame(self.frame_contenido_basico, bg="#F0F4F8")
        frame_superior.pack(pady=15)
        
        tk.Label(
            frame_superior,
            text=f"Análisis de Salud de {self.tipo_planta}",
            font=('Arial', 20, 'bold'),  # Tamaño reducido
            bg="#F0F4F8",
            fg="#263238"
        ).pack(pady=(15, 8))
        
        tk.Label(
            frame_superior,
            text=f"Seleccione una imagen de {self.tipo_planta.lower()} para analizar su estado de salud",
            font=('Arial', 12),  # Tamaño reducido
            bg="#F0F4F8",
            fg="#263238",
        ).pack(pady=(0, 15))
        
        # Botón para cargar imagen - tamaño fijo
        btn_frame = tk.Frame(frame_superior, bg="#F0F4F8")
        btn_frame.pack(pady=15)
        
        # Configurar estilo del botón con tamaño fijo
        style = ttk.Style()
        style.configure("Fixed.TButton", padding=(15, 10), font=('Arial', 11))
        
        ttk.Button(
            btn_frame,
            text="📁 Cargar Imagen",
            command=self.cargar_imagen,
            style="Fixed.TButton"
        ).pack()
        
        # Marco para la imagen con tamaño fijo
        self.frame_imagen = tk.LabelFrame(
            self.frame_contenido_basico,
            text=f"Imagen de {self.tipo_planta}",
            font=('Arial', 12, 'bold'),
            bg="#F0F4F8",
            fg="#263238",
            padx=15,
            pady=15
        )
        self.frame_imagen.pack(pady=15, padx=30, fill='x')
        
        # Contenedor para la imagen con tamaño fijo
        imagen_container = tk.Frame(self.frame_imagen, bg="#FFFFFF", relief='sunken', bd=2, height=400)
        imagen_container.pack(fill='x', pady=10)
        imagen_container.pack_propagate(False)  # Mantener tamaño fijo
        
        self.lbl_imagen = tk.Label(
            imagen_container, 
            bg="#FFFFFF", 
            text="No hay imagen cargada\n\nHaga clic en 'Cargar Imagen' para comenzar",
            font=('Arial', 12),
            fg="#999999"
        )
        self.lbl_imagen.pack(fill='both', expand=True)
        
        # Marco para los resultados con tamaño fijo
        self.frame_resultados = tk.LabelFrame(
            self.frame_contenido_basico,
            text="Resultados del Análisis",
            font=('Arial', 12, 'bold'),
            bg="#F0F4F8",
            fg="#263238",
            padx=15,
            pady=15
        )
        self.frame_resultados.pack(fill='x', padx=30, pady=(0, 20))
        
        # Etiqueta para el resultado con tamaño fijo
        self.lbl_resultado = tk.Label(
            self.frame_resultados,
            text="Cargue una imagen para comenzar el análisis",
            font=('Arial', 14, 'bold'),
            bg="#F0F4F8",
            fg="#263238"
        )
        self.lbl_resultado.pack(pady=15)
        
        # NUEVO: Frame para métricas OOD
        self.frame_ood = tk.Frame(self.frame_resultados, bg="#F0F4F8")
        self.frame_ood.pack(pady=10)
        
        # Etiquetas para confianza y entropía
        self.lbl_confianza = tk.Label(
            self.frame_ood,
            text="Confianza: --",
            font=('Arial', 10),
            bg="#F0F4F8",
            fg="#263238"
        )
        self.lbl_confianza.pack(side='left', padx=15)
        
        self.lbl_entropia = tk.Label(
            self.frame_ood,
            text="Entropía: --",
            font=('Arial', 10),
            bg="#F0F4F8",
            fg="#263238"
        )
        self.lbl_entropia.pack(side='left', padx=15)
        
        self.lbl_ood_estado = tk.Label(
            self.frame_ood,
            text="",
            font=('Arial', 10, 'bold'),
            bg="#F0F4F8"
        )
        self.lbl_ood_estado.pack(side='left', padx=15)
        
        # Barras de progreso para cada clase con tamaños fijos
        self.frame_barras = tk.Frame(self.frame_resultados, bg="#F0F4F8")
        self.frame_barras.pack(pady=15, padx=15)
        
        # Crear barras de confianza para cada clase
        self.barras_progreso = []
        self.etiquetas_porcentaje = []
        
        for i, (clase, color) in enumerate(zip(self.nombres_clases, self.colores_clases)):
            frame_barra = tk.Frame(self.frame_barras, bg="#F0F4F8")
            frame_barra.pack(fill='x', pady=5)
            
            # Etiqueta de clase con ancho fijo
            tk.Label(
                frame_barra,
                text=f"{clase}:",
                font=('Arial', 11, 'bold'),
                bg="#F0F4F8",
                fg="#263238",
                width=15,
                anchor='w'
            ).pack(side='left', padx=(0, 15))
            
            # Barra de progreso con longitud fija
            barra = ttk.Progressbar(
                frame_barra,
                orient='horizontal',
                length=400,
                mode='determinate',
                style=f"barra{i}.Horizontal.TProgressbar"
            )
            barra.pack(side='left', padx=(0, 15))
            self.barras_progreso.append(barra)
            
            # Estilo de la barra con grosor fijo
            estilo = ttk.Style()
            estilo.configure(
                f"barra{i}.Horizontal.TProgressbar",
                troughcolor="#E0E0E0",
                background=color,
                thickness=20
            )
            
            # Etiqueta de porcentaje con ancho fijo
            lbl_porcentaje = tk.Label(
                frame_barra,
                text="0.00%",
                font=('Arial', 10, 'bold'),
                bg="#F0F4F8",
                fg="#263238",
                width=7
            )
            lbl_porcentaje.pack(side='left')
            self.etiquetas_porcentaje.append(lbl_porcentaje)
        
        # Configurar el tamaño del canvas cuando el frame contenedor cambie
        self.frame_contenido_basico.bind("<Configure>", self.configurar_scrollregion_basico)
        # Enlazar la rueda del ratón al canvas
        self.canvas_basico.bind_all("<MouseWheel>", lambda event: self.canvas_basico.yview_scroll(int(-1*(event.delta/120)), "units"))
        
        # Centrar el contenido en el canvas
        self.canvas_basico.bind("<Configure>", self.centrar_contenido_basico)

    def centrar_contenido_basico(self, event):
        # Centrar el contenido horizontalmente en el canvas
        canvas_width = event.width
        self.canvas_basico.itemconfig(self.window_basico, width=canvas_width)

    def configurar_scrollregion_basico(self, event):
        # Actualizar la región de desplazamiento del canvas cuando el tamaño del contenido cambie
        self.canvas_basico.configure(scrollregion=self.canvas_basico.bbox("all"))

    def configurar_tab_detallado(self):
        # Crear un canvas con scrollbar para toda la pestaña
        self.canvas_detallado = tk.Canvas(self.tab_detallado, bg="#F0F4F8")
        scrollbar_detallado = ttk.Scrollbar(self.tab_detallado, orient="vertical", command=self.canvas_detallado.yview)
        
        # Configurar el canvas para usar el scrollbar
        self.canvas_detallado.configure(yscrollcommand=scrollbar_detallado.set)
        
        # Colocar el canvas y el scrollbar
        scrollbar_detallado.pack(side="right", fill="y")
        self.canvas_detallado.pack(side="left", fill="both", expand=True)
        
        # Crear un frame dentro del canvas que contendrá todos los widgets
        self.frame_contenido_detallado = tk.Frame(self.canvas_detallado, bg="#F0F4F8")
        
        # Crear una "ventana" en el canvas que mostrará el frame
        self.window_detallado = self.canvas_detallado.create_window((0, 0), window=self.frame_contenido_detallado, anchor="n")
        
        # Marco principal con tamaños fijos
        frame_principal = tk.Frame(self.frame_contenido_detallado, bg="#F0F4F8")
        frame_principal.pack(fill='both', expand=True, padx=30, pady=20)
        
        # Título con tamaño fijo
        titulo_detallado = tk.Label(
            frame_principal,
            text="Análisis Detallado de la Imagen",
            font=('Arial', 18, 'bold'),  # Tamaño reducido
            bg="#F0F4F8",
            fg="#263238"
        )
        titulo_detallado.pack(pady=(0, 20))
        
        # Dividir en dos columnas con tamaños fijos
        frame_graficos = tk.Frame(frame_principal, bg="#F0F4F8")
        frame_graficos.pack(fill='both', expand=True, pady=15)
        
        frame_izquierda = tk.Frame(frame_graficos, bg="#F0F4F8")
        frame_izquierda.pack(side='left', fill='both', expand=True, padx=(0, 15))
        
        frame_derecha = tk.Frame(frame_graficos, bg="#F0F4F8")
        frame_derecha.pack(side='right', fill='both', expand=True, padx=(15, 0))
        
        # Marco para análisis de color con tamaño fijo
        self.frame_color = tk.LabelFrame(
            frame_izquierda,
            text="Análisis de Color",
            font=('Arial', 12, 'bold'),
            bg="#F0F4F8",
            fg="#263238",
            padx=10,
            pady=10
        )
        self.frame_color.pack(fill='both', expand=True)
        
        # Figura para el análisis de color con tamaño fijo
        self.fig_color = plt.Figure(figsize=(6, 6), dpi=80, tight_layout=True)  # Tamaño reducido
        self.canvas_color = FigureCanvasTkAgg(self.fig_color, master=self.frame_color)
        self.canvas_color.get_tk_widget().pack(fill='both', expand=True)
        
        # Marco para análisis de forma con tamaño fijo
        self.frame_forma = tk.LabelFrame(
            frame_derecha,
            text="Análisis de Forma",
            font=('Arial', 12, 'bold'),
            bg="#F0F4F8",
            fg="#263238",
            padx=10,
            pady=10
        )
        self.frame_forma.pack(fill='both', expand=True)
        
        # Figura para el análisis de forma con tamaño fijo
        self.fig_forma = plt.Figure(figsize=(6, 6), dpi=80, tight_layout=True)  # Tamaño reducido
        self.canvas_forma = FigureCanvasTkAgg(self.fig_forma, master=self.frame_forma)
        self.canvas_forma.get_tk_widget().pack(fill='both', expand=True)
        
        # Marco para métricas detalladas con tamaño fijo
        self.frame_metricas = tk.LabelFrame(
            frame_principal,
            text="Métricas Detalladas",
            font=('Arial', 12, 'bold'),
            bg="#F0F4F8",
            fg="#263238",
            padx=15,
            pady=15
        )
        self.frame_metricas.pack(fill='x', pady=(20, 0))
        
        # Contenedor con scrollbar para el texto de métricas con altura fija
        frame_texto = tk.Frame(self.frame_metricas)
        frame_texto.pack(fill='both', expand=True)
        
        # Scrollbar para el texto
        scrollbar_texto = tk.Scrollbar(frame_texto)
        scrollbar_texto.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Texto para métricas con altura fija
        self.texto_metricas = tk.Text(
            frame_texto,
            height=6,  # Altura fija reducida
            font=('Consolas', 10),  # Tamaño de fuente reducido
            bg="#FFFFFF",
            fg="#263238",
            wrap=tk.WORD,
            yscrollcommand=scrollbar_texto.set
        )
        self.texto_metricas.pack(fill='both', expand=True, pady=8)
        scrollbar_texto.config(command=self.texto_metricas.yview)
        
        # Configurar el tamaño del canvas cuando el frame contenedor cambie
        self.frame_contenido_detallado.bind("<Configure>", self.configurar_scrollregion_detallado)
        # Enlazar la rueda del ratón al canvas
        self.canvas_detallado.bind_all("<MouseWheel>", lambda event: self.canvas_detallado.yview_scroll(int(-1*(event.delta/120)), "units"))
        
        # Centrar el contenido en el canvas
        self.canvas_detallado.bind("<Configure>", self.centrar_contenido_detallado)

    def centrar_contenido_detallado(self, event):
        # Centrar el contenido horizontalmente en el canvas
        canvas_width = event.width
        self.canvas_detallado.itemconfig(self.window_detallado, width=canvas_width)
    
    def configurar_scrollregion_detallado(self, event):
        # Actualizar la región de desplazamiento del canvas cuando el tamaño del contenido cambie
        self.canvas_detallado.configure(scrollregion=self.canvas_detallado.bbox("all"))
        
    def cargar_imagen(self):
        ruta_imagen = filedialog.askopenfilename(
            title=f"Seleccionar imagen de {self.tipo_planta.lower()}",
            filetypes=[("Archivos de imagen", "*.jpg *.jpeg *.png *.bmp *.gif")]
        )
        
        if not ruta_imagen:
            return
            
        self.ruta_imagen = ruta_imagen
        
        # Cargar y mostrar la imagen
        self.mostrar_imagen()
        
        # Analizar la imagen
        self.analizar_imagen()
        
    def mostrar_imagen(self):
        # Cargar imagen con PIL para mostrarla
        imagen_pil = Image.open(self.ruta_imagen)
        
        # Cargar imagen con OpenCV para el análisis
        self.imagen_cv = cv2.imread(self.ruta_imagen)
        self.imagen_cv = cv2.cvtColor(self.imagen_cv, cv2.COLOR_BGR2RGB)
        
        # Redimensionar para mostrar manteniendo la proporción con tamaños fijos
        ancho_max = 600  # Reducido
        alto_max = 350   # Reducido
        
        # Calcular nueva dimensión manteniendo la proporción
        ratio = min(ancho_max/imagen_pil.width, alto_max/imagen_pil.height)
        nuevo_ancho = int(imagen_pil.width * ratio)
        nuevo_alto = int(imagen_pil.height * ratio)
        
        imagen_redimensionada = imagen_pil.resize((nuevo_ancho, nuevo_alto), Image.LANCZOS)
        self.imagen_tk = ImageTk.PhotoImage(imagen_redimensionada)
        
        # Mostrar en la interfaz
        self.lbl_imagen.config(image=self.imagen_tk, text="")
        
        # Asegurar que la barra de desplazamiento se actualiza después de mostrar una imagen grande
        self.canvas_basico.configure(scrollregion=self.canvas_basico.bbox("all"))

    
    
    
    def analisis_detallado(self):
        if self.imagen_cv is None:
            return
            
        # Convertir a HSV para análisis de color
        hsv = cv2.cvtColor(self.imagen_cv, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        
        # ANÁLISIS DE COLOR
        self.fig_color.clear()
        
        # Distribución de colores
        ax1 = self.fig_color.add_subplot(221)
        ax1.set_title("Distribución de Color (RGB)")
        for i, color in enumerate(['r', 'g', 'b']):
            histograma = cv2.calcHist([self.imagen_cv], [i], None, [256], [0, 256])
            ax1.plot(histograma, color=color)
        ax1.set_xlim([0, 256])
        ax1.grid(alpha=0.3)
        
        # Análisis HSV
        ax2 = self.fig_color.add_subplot(222)
        ax2.set_title("Distribución de Tono (H)")
        histograma_h = cv2.calcHist([h], [0], None, [180], [0, 180])
        ax2.plot(histograma_h, color='purple')
        ax2.set_xlim([0, 180])
        ax2.grid(alpha=0.3)
        
        # Análisis de verde y amarillo
        mascara_verde = cv2.inRange(h, 40, 80)
        mascara_amarillo = cv2.inRange(h, 20, 40)
        
        porcentaje_verde = np.sum(mascara_verde > 0) / (mascara_verde.size) * 100
        porcentaje_amarillo = np.sum(mascara_amarillo > 0) / (mascara_amarillo.size) * 100
        
        # Mostrar áreas de color segmentadas
        ax3 = self.fig_color.add_subplot(223)
        ax3.set_title("Áreas Verdes (Saludables)")
        ax3.imshow(mascara_verde, cmap='Greens')
        ax3.axis('off')
        
        ax4 = self.fig_color.add_subplot(224)
        ax4.set_title("Áreas Amarillas (Estresadas)")
        ax4.imshow(mascara_amarillo, cmap='autumn')
        ax4.axis('off')
        
        self.canvas_color.draw()
        
        # ANÁLISIS DE FORMA
        self.fig_forma.clear()
        
        # Convertir a escala de grises
        gris = cv2.cvtColor(self.imagen_cv, cv2.COLOR_RGB2GRAY)
        
        # Detección de bordes
        bordes = cv2.Canny(gris, 50, 150)
        
        # Mostrar imagen original
        ax5 = self.fig_forma.add_subplot(221)
        ax5.set_title("Imagen Original")
        ax5.imshow(self.imagen_cv)
        ax5.axis('off')
        
        # Mostrar bordes
        ax6 = self.fig_forma.add_subplot(222)
        ax6.set_title("Detección de Bordes")
        ax6.imshow(bordes, cmap='gray')
        ax6.axis('off')
        
        # Calcular alguna métrica de textura (ejemplo: varianza local)
        kernel_size = 5
        textura = cv2.blur(gris, (kernel_size, kernel_size))
        textura = cv2.absdiff(gris, textura)
        
        ax7 = self.fig_forma.add_subplot(223)
        ax7.set_title("Análisis de Textura")
        ax7.imshow(textura, cmap='viridis')
        ax7.axis('off')
        
        # Calcular regularidad (cuán simétrica/regular es la planta)
        # Método simple: comparar varianza horizontal vs vertical
        varianza_h = np.var(gris, axis=0).mean()
        varianza_v = np.var(gris, axis=1).mean()
        regularidad = min(varianza_h, varianza_v) / max(varianza_h, varianza_v)
        
        # Crear un diagrama simplificado para regularidad
        ax8 = self.fig_forma.add_subplot(224)
        ax8.set_title(f"Regularidad: {regularidad:.2f}")
        ax8.bar(['Irregularidad', 'Regularidad'], [1-regularidad, regularidad], 
            color=['#FF9800', '#4CAF50'])
        ax8.set_ylim([0, 1])
        ax8.grid(alpha=0.3)
        
        self.canvas_forma.draw()
        
        # Actualizar métricas detalladas
        self.texto_metricas.delete(1.0, tk.END)
        
        # Generar recomendación
        recomendacion = self.generar_recomendacion(porcentaje_verde, porcentaje_amarillo, regularidad)
        
        # NUEVO: Obtener información OOD para el informe
        resultado_ood = self.detectar_fuera_distribucion(
            self.imagen_cv, 
            self.umbral_confianza_ood
        )
        
        # Crear informe detallado con información OOD
        informe = f"""ANÁLISIS DETALLADO:

    Validación de Imagen:
    - Confianza del modelo: {resultado_ood['confianza']:.2%}
    - Entropía (incertidumbre): {resultado_ood['entropia']:.3f}
    - Estado: {'⚠️ FUERA DE DISTRIBUCIÓN' if resultado_ood['es_ood'] else '✓ Imagen válida'}
        
    Métricas de Color:
    - Porcentaje de área verde (saludable): {porcentaje_verde:.2f}%
    - Porcentaje de área amarilla/marrón (estresada): {porcentaje_amarillo:.2f}%
    - Relación verde/amarillo: {porcentaje_verde/max(porcentaje_amarillo, 0.1):.2f}

    Métricas de Forma y Textura:
    - Regularidad de la planta: {regularidad:.2f} (0=irregular, 1=regular)
    - Varianza de textura: {np.var(textura):.2f}

    RECOMENDACIÓN PARA {self.tipo_planta.upper()}:
    {recomendacion}
    
    {'⚠️ ADVERTENCIA: Esta imagen puede no ser confiable. Revise manualmente.' if resultado_ood['es_ood'] else ''}
        """
        self.texto_metricas.insert(tk.END, informe)
        
    
    def analizar_imagen(self):
        if self.imagen_cv is None:
            return
        
        # NUEVO: Primero detectar si es OOD
        resultado_ood = self.detectar_fuera_distribucion(
            self.imagen_cv, 
            self.umbral_confianza_ood
        )
        
        # Actualizar métricas OOD en la interfaz
        self.lbl_confianza.config(
            text=f"Confianza: {resultado_ood['confianza']:.2%}",
            fg="#4CAF50" if resultado_ood['confianza'] >= self.umbral_confianza_ood else "#F44336"
        )
        
        self.lbl_entropia.config(
            text=f"Entropía: {resultado_ood['entropia']:.3f}",
            fg="#4CAF50" if resultado_ood['entropia'] <= 1.0 else "#F44336"
        )
        
        # Mostrar advertencia si es OOD
        if resultado_ood['es_ood']:
            self.lbl_ood_estado.config(
                text="⚠️ IMAGEN ATÍPICA",
                fg="#FF9800",
                bg="#FFF3E0"
            )
            
            # Mostrar diálogo de advertencia
            messagebox.showwarning(
                "Advertencia - Imagen Fuera de Distribución",
                f"La imagen puede no ser reconocible como {self.tipo_planta}.\n\n"
                f"Métricas:\n"
                f"• Confianza: {resultado_ood['confianza']:.2%}\n"
                f"• Entropía: {resultado_ood['entropia']:.3f}\n\n"
                f"Esto puede indicar:\n"
                f"- La imagen no corresponde al tipo de planta entrenado\n"
                f"- Condiciones de iluminación extremas\n"
                f"- Imagen corrupta o de baja calidad\n"
                f"- Ángulo o perspectiva inusual\n\n"
                f"Se recomienda revisar manualmente esta clasificación."
            )
            
            # Actualizar resultado con advertencia
            self.lbl_resultado.config(
                text=f"⚠️ ADVERTENCIA: Imagen posiblemente no reconocible\n"
                     f"Predicción dudosa: {self.nombres_clases[resultado_ood['clase']]}",
                fg="#FF9800"
            )
        else:
            self.lbl_ood_estado.config(
                text="✓ Imagen válida",
                fg="#4CAF50",
                bg="#E8F5E9"
            )
            
        # Continuar con el análisis normal
        # Redimensionar para el modelo
        imagen_modelo = cv2.resize(self.imagen_cv, (self.ALTURA_IMG, self.ANCHURA_IMG))
        
        # Normalizar
        imagen_modelo = imagen_modelo / 255.0
        
        # Expandir dimensiones para la red
        imagen_modelo = np.expand_dims(imagen_modelo, axis=0)
        
        # Realizar predicción
        predicciones = self.modelo.predict(imagen_modelo, verbose=0)[0]
        
        # Calcular métricas de color para usarlas en la decisión
        hsv = cv2.cvtColor(self.imagen_cv, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        
        # Calcular porcentajes de verde y amarillo/marrón
        mascara_verde = cv2.inRange(h, 40, 80)
        mascara_amarillo = cv2.inRange(h, 20, 40)
        
        porcentaje_verde = np.sum(mascara_verde > 0) / (mascara_verde.size) * 100
        porcentaje_amarillo = np.sum(mascara_amarillo > 0) / (mascara_amarillo.size) * 100
        
        # Ajustar la predicción si hay una contradicción evidente
        clase_predicha = np.argmax(predicciones)
        texto_advertencia = ""
        
        # Si hay mucho verde, poco amarillo, pero el modelo dice que está enferma
        if porcentaje_verde > 85 and porcentaje_amarillo < 10 and clase_predicha == 1:
            texto_advertencia = " (Las métricas de color sugieren estado saludable)"
        
        # Solo actualizar resultado si NO es OOD
        if not resultado_ood['es_ood']:
            color_resultado = self.colores_clases[clase_predicha]
            self.lbl_resultado.config(
                text=f"Resultado: {self.nombres_clases[clase_predicha]} "
                     f"con {predicciones[clase_predicha]*100:.2f}% de confianza{texto_advertencia}",
                fg=color_resultado
            )
        
        # Actualizar barras de progreso
        for i, (barra, etiqueta) in enumerate(zip(self.barras_progreso, self.etiquetas_porcentaje)):
            porcentaje = predicciones[i] * 100
            barra['value'] = porcentaje
            etiqueta.config(text=f"{porcentaje:.2f}%")
        
        # Realizar análisis detallado
        self.analisis_detallado()
        
        # Actualizar visualización avanzada
        self.actualizar_visualizacion_avanzada()

    def detectar_fuera_distribucion(self, imagen, umbral_confianza=0.5):
        """Detecta si una imagen está fuera de distribución (OOD)"""
        # Preprocesar la imagen
        img_array = cv2.resize(imagen, (self.ALTURA_IMG, self.ANCHURA_IMG))
        img_tensor = np.expand_dims(img_array, axis=0)
        img_tensor = img_tensor / 255.0  # Normalizar

        # Obtener la predicción del modelo
        prediccion = self.modelo.predict(img_tensor, verbose=0)[0]
        clase_pred = np.argmax(prediccion)
        confianza = prediccion[clase_pred]

        # Calcular la entropía de la predicción (mayor entropía = mayor incertidumbre)
        entropia = -np.sum(prediccion * np.log2(prediccion + 1e-10))

        # Determinar si está fuera de distribución basado en confianza y entropía
        es_ood = confianza < umbral_confianza or entropia > 1.0

        return {
            'clase': clase_pred,
            'confianza': confianza,
            'entropia': entropia,
            'es_ood': es_ood
        }

    def actualizar_visualizacion_avanzada(self):
        """Actualiza todas las visualizaciones avanzadas"""
        if self.imagen_cv is None:
            return
        
        # Actualizar histogramas
        self.generar_histogramas_color()
        
        # Actualizar visualización de canales HSV
        self.generar_visualizacion_hsv()
        
        # Actualizar comparación con referencias
        self.generar_comparacion_referencias()
    
    def generar_histogramas_color(self):
        """Genera histogramas de color para los canales RGB y HSV"""
        # Limpiar figura existente
        self.fig_histogramas.clear()
        
        # Dividir en subplots para RGB y HSV
        ax1 = self.fig_histogramas.add_subplot(231)  # RGB
        ax2 = self.fig_histogramas.add_subplot(232)  # H
        ax3 = self.fig_histogramas.add_subplot(233)  # S
        ax4 = self.fig_histogramas.add_subplot(234)  # V
        ax5 = self.fig_histogramas.add_subplot(235)  # Color dominante
        ax6 = self.fig_histogramas.add_subplot(236)  # Imagen original (referencia)
        
        # RGB Histogramas
        color = ('r', 'g', 'b')
        for i, col in enumerate(color):
            histr = cv2.calcHist([self.imagen_cv], [i], None, [256], [0, 256])
            ax1.plot(histr, color=col)
            ax1.set_xlim([0, 256])
        ax1.set_title('Histograma RGB')
        ax1.grid(alpha=0.3)
        
        # Convertir a HSV
        hsv = cv2.cvtColor(self.imagen_cv, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        
        # Histograma H (Tono)
        hist_h = cv2.calcHist([h], [0], None, [180], [0, 180])
        ax2.plot(hist_h, color='purple')
        ax2.set_xlim([0, 180])
        ax2.set_title('Histograma H (Tono)')
        ax2.grid(alpha=0.3)
        
        # Histograma S (Saturación)
        hist_s = cv2.calcHist([s], [0], None, [256], [0, 256])
        ax3.plot(hist_s, color='blue')
        ax3.set_xlim([0, 256])
        ax3.set_title('Histograma S (Saturación)')
        ax3.grid(alpha=0.3)
        
        # Histograma V (Valor/Brillo)
        hist_v = cv2.calcHist([v], [0], None, [256], [0, 256])
        ax4.plot(hist_v, color='gray')
        ax4.set_xlim([0, 256])
        ax4.set_title('Histograma V (Brillo)')
        ax4.grid(alpha=0.3)
        
        # Color dominante (distribución de tonos)
        # Crear una visualización de la distribución de tonos
        tono_counts = np.bincount(h.flatten(), minlength=180)
        tono_counts = tono_counts / np.sum(tono_counts)  # Normalizar
        
        # Crear una escala de colores para representar los tonos
        hue_range = np.arange(180)
        color_hsv = np.zeros((1, 180, 3), dtype=np.uint8)
        color_hsv[0, :, 0] = hue_range
        color_hsv[0, :, 1] = 255
        color_hsv[0, :, 2] = 255
        color_rgb = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2RGB)
        
        # Crear un mapa de colores personalizado
        colors = [tuple(color_rgb[0, i] / 255) for i in range(180)]
        
        # Graficar la distribución de tonos con colores correspondientes
        bars = ax5.bar(hue_range, tono_counts, color=colors, width=1.0)
        ax5.set_xlim([0, 180])
        ax5.set_title('Distribución de Tonos')
        ax5.set_xlabel('Valor H (Tono)')
        ax5.set_ylabel('Frecuencia')
        
        # Imagen original
        ax6.imshow(self.imagen_cv)
        ax6.set_title('Imagen Original')
        ax6.axis('off')
        
        # Mostrar los histogramas
        self.fig_histogramas.tight_layout()
        self.canvas_histogramas.draw()
    
    def generar_visualizacion_hsv(self):
        """Genera visualización detallada de los canales HSV"""
        # Limpiar figura existente
        self.fig_hsv.clear()
        
        # Convertir a HSV
        hsv = cv2.cvtColor(self.imagen_cv, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        
        # Crear submarcas para diferentes visualizaciones
        ax1 = self.fig_hsv.add_subplot(331)  # Imagen Original
        ax2 = self.fig_hsv.add_subplot(332)  # Canal H
        ax3 = self.fig_hsv.add_subplot(333)  # Canal S
        ax4 = self.fig_hsv.add_subplot(334)  # Canal V
        ax5 = self.fig_hsv.add_subplot(335)  # Detección Verde
        ax6 = self.fig_hsv.add_subplot(336)  # Detección Amarillo
        ax7 = self.fig_hsv.add_subplot(337)  # Combinación RGB
        ax8 = self.fig_hsv.add_subplot(338)  # Combinación HSV
        ax9 = self.fig_hsv.add_subplot(339)  # Segmentación final
        
        # Imagen Original
        ax1.imshow(self.imagen_cv)
        ax1.set_title("Imagen Original")
        ax1.axis('off')
        
        # Canal H (Tono) con colormap hsv
        h_img = ax2.imshow(h, cmap='hsv')
        ax2.set_title("Canal H (Tono)")
        ax2.axis('off')
        plt.colorbar(h_img, ax=ax2, fraction=0.046, pad=0.04)
        
        # Canal S (Saturación)
        s_img = ax3.imshow(s, cmap='plasma')
        ax3.set_title("Canal S (Saturación)")
        ax3.axis('off')
        plt.colorbar(s_img, ax=ax3, fraction=0.046, pad=0.04)
        
        # Canal V (Valor/Brillo)
        v_img = ax4.imshow(v, cmap='gray')
        ax4.set_title("Canal V (Brillo)")
        ax4.axis('off')
        plt.colorbar(v_img, ax=ax4, fraction=0.046, pad=0.04)
        
        # Detección de Verde (35-85 en H)
        mascara_verde = cv2.inRange(h, 35, 85)
        ax5.imshow(mascara_verde, cmap='Greens')
        porcentaje_verde = np.sum(mascara_verde > 0) / (mascara_verde.size) * 100
        ax5.set_title(f"Verde: {porcentaje_verde:.1f}%")
        ax5.axis('off')
        
        # Detección de Amarillo/Marrón (15-35 en H)
        mascara_amarillo = cv2.inRange(h, 15, 35)
        ax6.imshow(mascara_amarillo, cmap='autumn')
        porcentaje_amarillo = np.sum(mascara_amarillo > 0) / (mascara_amarillo.size) * 100
        ax6.set_title(f"Amarillo: {porcentaje_amarillo:.1f}%")
        ax6.axis('off')
        
        # Combinación RGB (destaca áreas de interés)
        imagen_resaltada = self.imagen_cv.copy()
        # Crear máscara para resaltar áreas amarillas
        mascara_resaltado = cv2.inRange(h, 15, 35)
        imagen_resaltada[mascara_resaltado > 0] = [255, 255, 0]  # Amarillo brillante
        ax7.imshow(imagen_resaltada)
        ax7.set_title("Áreas de Estrés")
        ax7.axis('off')
        
        # Visualización HSV
        # Convertir HSV a RGB para visualización
        hsv_visual = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        ax8.imshow(hsv_visual)
        ax8.set_title("Visualización HSV")
        ax8.axis('off')
        
        # Segmentación final (combinación de máscaras)
        segmentacion = np.zeros_like(self.imagen_cv)
        segmentacion[mascara_verde > 0] = [0, 255, 0]  # Verde
        segmentacion[mascara_amarillo > 0] = [255, 255, 0]  # Amarillo
        # Áreas que no son ni verde ni amarillo en gris
        otras_areas = ~(mascara_verde > 0) & ~(mascara_amarillo > 0)
        segmentacion[otras_areas] = [128, 128, 128]  # Gris
        ax9.imshow(segmentacion)
        ax9.set_title("Segmentación por Color")
        ax9.axis('off')
        
        # Mostrar la visualización
        self.fig_hsv.tight_layout()
        self.canvas_hsv.draw()
    
    def generar_comparacion_referencias(self):
        """Genera comparación con imágenes de referencia"""
        # Limpiar figura existente
        self.fig_referencias.clear()
        
        # Crear layout para comparación
        ax1 = self.fig_referencias.add_subplot(121)  # Imagen actual
        ax2 = self.fig_referencias.add_subplot(122)  # Indicadores visuales
        
        # Mostrar imagen actual
        ax1.imshow(self.imagen_cv)
        ax1.set_title("Imagen Analizada")
        ax1.axis('off')
        
        # Análisis visual de características
        hsv = cv2.cvtColor(self.imagen_cv, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        
        # Crear una visualización con indicadores para el usuario
        imagen_indicadores = self.imagen_cv.copy()
        
        # Calcular áreas de interés
        mascara_verde = cv2.inRange(h, 35, 85)
        mascara_amarillo = cv2.inRange(h, 15, 35)
        
        # Aplicar un filtro para suavizar las máscaras
        kernel = np.ones((5,5), np.uint8)
        mascara_verde = cv2.morphologyEx(mascara_verde, cv2.MORPH_CLOSE, kernel)
        mascara_amarillo = cv2.morphologyEx(mascara_amarillo, cv2.MORPH_CLOSE, kernel)
        
        # Encontrar contornos en las máscaras
        contornos_verde, _ = cv2.findContours(mascara_verde, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contornos_amarillo, _ = cv2.findContours(mascara_amarillo, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Dibujar contornos verdes (áreas saludables)
        cv2.drawContours(imagen_indicadores, contornos_verde, -1, (0, 255, 0), 2)
        
        # Dibujar contornos amarillos/naranjas (áreas de estrés)
        cv2.drawContours(imagen_indicadores, contornos_amarillo, -1, (255, 165, 0), 2)
        
        # Calcular y mostrar estadísticas
        porcentaje_verde = np.sum(mascara_verde > 0) / (mascara_verde.size) * 100
        porcentaje_amarillo = np.sum(mascara_amarillo > 0) / (mascara_amarillo.size) * 100
        
        # Determinar el estado general basado en los porcentajes
        estado = "SALUDABLE" if porcentaje_verde > 70 else "ESTRESADA" if porcentaje_amarillo > 20 else "ESTADO MIXTO"
        color_estado = (0, 255, 0) if estado == "SALUDABLE" else (255, 165, 0) if estado == "ESTRESADA" else (255, 255, 255)
        
        # Añadir texto informativo a la imagen
        texto_info = [
            f"ANÁLISIS VISUAL:",
            f"• Estado: {estado}",
            f"• Tejido saludable: {porcentaje_verde:.1f}%",
            f"• Tejido estresado: {porcentaje_amarillo:.1f}%"
        ]
        
        # Agregar leyenda de colores
        verde_ref = np.ones((20, 20, 3), dtype=np.uint8) * (0, 255, 0)
        amarillo_ref = np.ones((20, 20, 3), dtype=np.uint8) * (255, 165, 0)
        
        # Mostrar indicadores visuales
        ax2.imshow(imagen_indicadores)
        ax2.set_title("Indicadores Visuales")
        ax2.axis('off')
        
        # Añadir texto explicativo
        y_pos = 0.05
        for linea in texto_info:
            ax2.text(0.05, y_pos, linea, transform=ax2.transAxes, 
                    color='white', fontsize=11, bbox=dict(facecolor='black', alpha=0.7))
            y_pos += 0.06
        
        # Mostrar leyenda
        ax2.text(0.05, y_pos+0.02, "Leyenda:", transform=ax2.transAxes, 
                color='white', fontsize=10, bbox=dict(facecolor='black', alpha=0.7))
        ax2.text(0.15, y_pos+0.02, "■ Tejido saludable", transform=ax2.transAxes, 
                color='lime', fontsize=10, bbox=dict(facecolor='black', alpha=0.7))
        ax2.text(0.45, y_pos+0.02, "■ Tejido estresado", transform=ax2.transAxes, 
                color='orange', fontsize=10, bbox=dict(facecolor='black', alpha=0.7))
        
        # Mostrar la comparación
        self.fig_referencias.tight_layout()
        self.canvas_referencias.draw()

    def generar_recomendacion(self, porcentaje_verde, porcentaje_amarillo, regularidad):
        """Genera recomendaciones basadas en las métricas calculadas"""
        
        # Detectar contradicciones entre el modelo y las métricas
        prediccion_modelo = np.argmax(self.modelo.predict(
            np.expand_dims(
                cv2.resize(self.imagen_cv, (self.ALTURA_IMG, self.ANCHURA_IMG)) / 255.0, 
                axis=0), 
            verbose=0)[0])
        
        # Verificar si la primera clase es "Saludable" (índice 0)
        if prediccion_modelo != 0 and porcentaje_verde > 85 and porcentaje_amarillo < 10:
            return f"""POSIBLE ERROR DE CLASIFICACIÓN: 
            Las métricas indican un {self.tipo_planta.lower()} saludable pero el modelo lo clasifica en otra categoría.
            Recomendación: Esta clasificación podría ser incorrecta. La planta parece saludable
            según el análisis de color."""
        
        if porcentaje_verde > 80:
            return f"El {self.tipo_planta.lower()} muestra buenos niveles de verdor y parece estar en estado saludable."
        elif porcentaje_amarillo > 30:
            return f"El {self.tipo_planta.lower()} muestra signos de estrés. Revisa el riego y la exposición a la luz."
        else:
            return f"El {self.tipo_planta.lower()} muestra resultados mixtos. Continúa con el régimen de cuidado habitual."

    def configurar_tab_avanzado(self):
        """Configura la pestaña de visualización avanzada con características del código de entrenamiento"""
        # Crear un canvas con scrollbar para toda la pestaña
        self.canvas_avanzado = tk.Canvas(self.tab_avanzado, bg="#F0F4F8")
        scrollbar_avanzado = ttk.Scrollbar(self.tab_avanzado, orient="vertical", command=self.canvas_avanzado.yview)
        
        # Configurar el canvas para usar el scrollbar
        self.canvas_avanzado.configure(yscrollcommand=scrollbar_avanzado.set)
        
        # Colocar el canvas y el scrollbar
        scrollbar_avanzado.pack(side="right", fill="y")
        self.canvas_avanzado.pack(side="left", fill="both", expand=True)
        
        # Crear un frame dentro del canvas que contendrá todos los widgets
        self.frame_contenido_avanzado = tk.Frame(self.canvas_avanzado, bg="#F0F4F8")
        
        # Crear una "ventana" en el canvas que mostrará el frame
        self.window_avanzado = self.canvas_avanzado.create_window((0, 0), window=self.frame_contenido_avanzado, anchor="n")
        
        # Título principal
        tk.Label(
            self.frame_contenido_avanzado,
            text="Visualización Avanzada",
            font=('Arial', 18, 'bold'),
            bg="#F0F4F8",
            fg="#263238"
        ).pack(pady=(20, 15))
        
        # Marco para histogramas de color
        self.frame_histogramas = tk.LabelFrame(
            self.frame_contenido_avanzado,
            text="Histogramas de Color",
            font=('Arial', 12, 'bold'),
            bg="#F0F4F8",
            fg="#263238",
            padx=15,
            pady=15
        )
        self.frame_histogramas.pack(fill='x', padx=30, pady=15)
        
        # Figura para histogramas
        self.fig_histogramas = plt.Figure(figsize=(10, 6), dpi=80, tight_layout=True)
        self.canvas_histogramas = FigureCanvasTkAgg(self.fig_histogramas, master=self.frame_histogramas)
        self.canvas_histogramas.get_tk_widget().pack(fill='both', expand=True)
        
        # Marco para canales HSV
        self.frame_hsv = tk.LabelFrame(
            self.frame_contenido_avanzado,
            text="Análisis de Canales HSV",
            font=('Arial', 12, 'bold'),
            bg="#F0F4F8",
            fg="#263238",
            padx=15,
            pady=15
        )
        self.frame_hsv.pack(fill='x', padx=30, pady=15)
        
        # Figura para canales HSV
        self.fig_hsv = plt.Figure(figsize=(10, 8), dpi=80, tight_layout=True)
        self.canvas_hsv = FigureCanvasTkAgg(self.fig_hsv, master=self.frame_hsv)
        self.canvas_hsv.get_tk_widget().pack(fill='both', expand=True)
        
        # Marco para comparación con referencias
        self.frame_referencias = tk.LabelFrame(
            self.frame_contenido_avanzado,
            text="Comparación con Referencias",
            font=('Arial', 12, 'bold'),
            bg="#F0F4F8",
            fg="#263238",
            padx=15,
            pady=15
        )
        self.frame_referencias.pack(fill='x', padx=30, pady=(15, 25))
        
        # Mensaje informativo
        tk.Label(
            self.frame_referencias,
            text=f"Se mostrarán ejemplos de referencia de {self.tipo_planta.lower()} en diferentes estados para comparación",
            font=('Arial', 11),
            bg="#F0F4F8",
            fg="#263238",
            wraplength=800
        ).pack(pady=10)
        
        # Figura para comparación
        self.fig_referencias = plt.Figure(figsize=(10, 6), dpi=80, tight_layout=True)
        self.canvas_referencias = FigureCanvasTkAgg(self.fig_referencias, master=self.frame_referencias)
        self.canvas_referencias.get_tk_widget().pack(fill='both', expand=True)
        
        # Configurar el tamaño del canvas cuando el frame contenedor cambie
        self.frame_contenido_avanzado.bind("<Configure>", self.configurar_scrollregion_avanzado)
        # Enlazar la rueda del ratón al canvas
        self.canvas_avanzado.bind_all("<MouseWheel>", lambda event: self.canvas_avanzado.yview_scroll(int(-1*(event.delta/120)), "units"))
        
        # Centrar el contenido en el canvas
        self.canvas_avanzado.bind("<Configure>", self.centrar_contenido_avanzado)
    
    def centrar_contenido_avanzado(self, event):
        # Centrar el contenido horizontalmente en el canvas
        canvas_width = event.width
        self.canvas_avanzado.itemconfig(self.window_avanzado, width=canvas_width)
    
    def configurar_scrollregion_avanzado(self, event):
        # Actualizar la región de desplazamiento del canvas cuando el tamaño del contenido cambie
        self.canvas_avanzado.configure(scrollregion=self.canvas_avanzado.bbox("all"))

if __name__ == "__main__":
    ventana = tk.Tk()
    app = AnalizadorPlantasApp(ventana)
    ventana.mainloop()