import os
import sys
import subprocess
import threading
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog

class CoastalControlApp:
    def __init__(self, root):
        self.root = root
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.root.title("Panel de Control - Monitorización y Pronóstico de Costa (CDIO1)")
        self.root.geometry("1250x850")
        self.root.minsize(1000, 700)

        # Configurar estilos visuales
        self.style = ttk.Style()
        self.style.theme_use("clam")
        
        self.create_header()
        self.create_tabs()
        self.create_console()

    def create_header(self):
        header_frame = ttk.Frame(self.root, padding=10)
        header_frame.pack(fill="x", padx=10, pady=10)
        
        title = ttk.Label(
            header_frame, 
            text="Panel de Control - Proyecto Línea de Costa Castelldefels", 
            font=("Helvetica", 16, "bold")
        )
        title.pack(side="left")
        
        project_label = ttk.Label(header_frame, text="Proyecto: costa_principal", font=("Helvetica", 10, "italic"))
        project_label.pack(side="right")

    def create_tabs(self):
        self.main_pane = ttk.PanedWindow(self.root, orient="vertical")
        self.main_pane.pack(fill="both", expand=True, padx=10, pady=5)

        tabs_frame = ttk.Frame(self.main_pane)
        self.main_pane.add(tabs_frame, weight=3)

        self.notebook = ttk.Notebook(tabs_frame)
        self.notebook.pack(fill="both", expand=True)

        # 1. Pestaña Adquisición
        self.tab_descarga = ttk.Frame(self.notebook, padding=15)
        self.notebook.add(self.tab_descarga, text="1. Adquisición CDSE")
        self.build_descarga_tab()

        # 2. Pestaña Procesamiento y Extracción
        self.tab_procesamiento = ttk.Frame(self.notebook, padding=15)
        self.notebook.add(self.tab_procesamiento, text="2. Procesamiento y Extracción")
        self.build_procesamiento_tab()

        # 3. Pestaña Análisis y Modelos
        self.tab_analisis = ttk.Frame(self.notebook, padding=15)
        self.notebook.add(self.tab_analisis, text="3. EDA y Modelos Paramétricos")
        self.build_analisis_tab()

        # 4. Pestaña LSTM & Pronóstico
        self.tab_lstm = ttk.Frame(self.notebook, padding=15)
        self.notebook.add(self.tab_lstm, text="4. Pronóstico LSTM (2025)")
        self.build_lstm_tab()

        # 5. Pestaña Shadnagar (Bandas RGB + NIR y Ground Truth)
        self.tab_shadnagar = ttk.Frame(self.notebook, padding=15)
        self.notebook.add(self.tab_shadnagar, text="5. Shadnagar (RGB+NIR vs GT)")
        self.build_shadnagar_tab()

        # 6. Sesión 19: planificación de adquisiciones
        self.tab_sesion19 = ttk.Frame(self.notebook, padding=15)
        self.notebook.add(self.tab_sesion19, text="6. Sesión 19 - Adquisiciones")
        self.build_sesion19_tab()

        # 7. Calibración de campo y Ground Truth
        self.tab_calibracion = ttk.Frame(self.notebook, padding=15)
        self.notebook.add(self.tab_calibracion, text="7. Calibración / GT")
        self.build_calibracion_tab()

    def build_descarga_tab(self):
        lbl_info = ttk.Label(
            self.tab_descarga, 
            text="Descarga de imágenes Sentinel-2 L2A desde Copernicus Data Space Ecosystem:",
            font=("Helvetica", 11, "bold")
        )
        lbl_info.pack(anchor="w", pady=5)

        form_frame = ttk.Frame(self.tab_descarga)
        form_frame.pack(fill="x", pady=10)

        ttk.Label(form_frame, text="Fecha Inicio (YYYY-MM-DD):").grid(row=0, column=0, sticky="w", pady=5)
        self.ent_inicio = ttk.Entry(form_frame, width=20)
        self.ent_inicio.insert(0, "2024-01-01")
        self.ent_inicio.grid(row=0, column=1, sticky="w", padx=10)

        ttk.Label(form_frame, text="Fecha Fin (YYYY-MM-DD):").grid(row=1, column=0, sticky="w", pady=5)
        self.ent_fin = ttk.Entry(form_frame, width=20)
        self.ent_fin.insert(0, "2024-12-31")
        self.ent_fin.grid(row=1, column=1, sticky="w", padx=10)

        ttk.Label(form_frame, text="Nubosidad Máxima Escena (%):").grid(row=2, column=0, sticky="w", pady=5)
        self.ent_nube = ttk.Entry(form_frame, width=20)
        self.ent_nube.insert(0, "40.0")
        self.ent_nube.grid(row=2, column=1, sticky="w", padx=10)

        btn_frame = ttk.Frame(self.tab_descarga)
        btn_frame.pack(fill="x", pady=15)

        btn_listar = ttk.Button(btn_frame, text="Buscar Productos (Solo Listar)", command=self.run_descarga_listar)
        btn_listar.pack(side="left", padx=5)

        btn_descargar = ttk.Button(btn_frame, text="Descargar Productos", command=self.run_descarga_real)
        btn_descargar.pack(side="left", padx=5)

    def build_procesamiento_tab(self):
        lbl_info = ttk.Label(
            self.tab_procesamiento, 
            text="Procesamiento de imágenes y extracción del borde costero:",
            font=("Helvetica", 11, "bold")
        )
        lbl_info.pack(anchor="w", pady=5)

        btn_s5 = ttk.Button(
            self.tab_procesamiento, 
            text="1. Procesar ZIPs (NDWI + Máscaras Binarias) [sesion5.py]", 
            command=lambda: self.run_command([sys.executable, "sesion5.py"])
        )
        btn_s5.pack(anchor="w", fill="x", pady=5)

        btn_ext = ttk.Button(
            self.tab_procesamiento, 
            text="2. Extraer Bordes de Costa [extract_shorelines.py]", 
            command=lambda: self.run_command([sys.executable, "extract_shorelines.py", "-p", "costa_principal"])
        )
        btn_ext.pack(anchor="w", fill="x", pady=5)

        btn_calc = ttk.Button(
            self.tab_procesamiento, 
            text="3. Calcular Distancias por Transecto [calculate_erosion.py]", 
            command=lambda: self.run_command([sys.executable, "calculate_erosion.py", "-p", "costa_principal"])
        )
        btn_calc.pack(anchor="w", fill="x", pady=5)

        btn_vis = ttk.Button(
            self.tab_procesamiento, 
            text="4. Visualizar Distancias Extraídas [analyze.py]", 
            command=lambda: self.run_command([sys.executable, "analyze.py", "-p", "costa_principal"])
        )
        btn_vis.pack(anchor="w", fill="x", pady=5)

    def build_analisis_tab(self):
        lbl_info = ttk.Label(
            self.tab_analisis, 
            text="Análisis exploratorio, limpieza de datos y ajuste de 3 modelos paramétricos:",
            font=("Helvetica", 11, "bold")
        )
        lbl_info.pack(anchor="w", pady=5)

        lbl_desc = ttk.Label(
            self.tab_analisis,
            text="Filtra transectos con NaNs, elimina outliers (IQR), calcula velocidad/aceleración\n"
                 "y compara 3 modelos: Lineal + FFT, Step (Gloria) + FFT, Sigmoide + FFT."
        )
        lbl_desc.pack(anchor="w", pady=5)

        btn_eda = ttk.Button(
            self.tab_analisis, 
            text="Ejecutar Análisis EDA y Ajustar Modelos Paramétricos [eda_and_parametric_models.py]", 
            command=lambda: self.run_command([sys.executable, "eda_and_parametric_models.py"])
        )
        btn_eda.pack(anchor="w", fill="x", pady=15)

    def build_lstm_tab(self):
        lbl_info = ttk.Label(
            self.tab_lstm, 
            text="Predicción de erosión para Enero - Junio 2025 mediante Red LSTM:",
            font=("Helvetica", 11, "bold")
        )
        lbl_info.pack(anchor="w", pady=5)

        lbl_desc = ttk.Label(
            self.tab_lstm,
            text="Entrena una red Deep Learning LSTM mediante ventanas deslizantes\n"
                 "y genera la predicción a 6 meses comparándola con el modelo paramétrico y sus IC del 95%."
        )
        lbl_desc.pack(anchor="w", pady=5)

        btn_lstm = ttk.Button(
            self.tab_lstm, 
            text="Entrenar LSTM y Generar Pronóstico 2025 [forecasting_lstm.py]", 
            command=lambda: self.run_command([sys.executable, "forecasting_lstm.py"])
        )
        btn_lstm.pack(anchor="w", fill="x", pady=15)

    def create_console(self):
        console_frame = ttk.LabelFrame(self.main_pane, text="Consola de Salida / Registro", padding=10)
        self.main_pane.add(console_frame, weight=1)

        self.console = scrolledtext.ScrolledText(console_frame, height=10, bg="#1e1e1e", fg="#00ff00", font=("Consolas", 9))
        self.console.pack(fill="both", expand=True)

    def log(self, text):
        self.console.insert(tk.END, text + "\n")
        self.console.see(tk.END)

    def run_descarga_listar(self):
        cmd = [
            sys.executable, "descarga_copernicus.py",
            "--inicio", self.ent_inicio.get(),
            "--fin", self.ent_fin.get(),
            "--nubosidad", self.ent_nube.get(),
            "--solo-listar"
        ]
        self.run_command(cmd)

    def run_descarga_real(self):
        cmd = [
            sys.executable, "descarga_copernicus.py",
            "--inicio", self.ent_inicio.get(),
            "--fin", self.ent_fin.get(),
            "--nubosidad", self.ent_nube.get()
        ]
        self.run_command(cmd)


    def build_shadnagar_tab(self):
        lbl_info = ttk.Label(
            self.tab_shadnagar,
            text="Shadnagar, India [17.034261, 78.183078] — Bandas Red, Green, Blue, NIR (utils.py) y Ground Truth:",
            font=("Helvetica", 11, "bold")
        )
        lbl_info.pack(anchor="w", pady=5)

        btn_run_s = ttk.Button(
            self.tab_shadnagar,
            text="Ejecutar Fechas y Comparar con Ground Truth [shadnagar_bands.py]",
            command=lambda: self.run_command([
                sys.executable,
                "shadnagar_bands.py",
                "--zips-dir", "Imagenes/zips_entrada",
                "--sat-map", "mapa.csv",
                "--calibrar",
            ])
        )
        btn_run_s.pack(anchor="w", fill="x", pady=5)

        btn_cdse_s = ttk.Button(
            self.tab_shadnagar,
            text="Buscar imágenes Copernicus disponibles",
            command=lambda: self.run_command([
                sys.executable,
                "descarga_copernicus.py",
                "--solo-listar",
                "--inicio", "2024-01-01",
                "--fin", "2024-12-31",
            ])
        )
        btn_cdse_s.pack(anchor="w", fill="x", pady=5)

    def make_scrollable_tab(self, tab):
        canvas = tk.Canvas(tab, highlightthickness=0)
        scrollbar = ttk.Scrollbar(tab, orient="vertical", command=canvas.yview)
        content = ttk.Frame(canvas, padding=15)

        content.bind(
            "<Configure>",
            lambda event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        window = canvas.create_window((0, 0), window=content, anchor="nw")
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        return content

    def build_sesion19_tab(self):
        content = self.make_scrollable_tab(self.tab_sesion19)

        lbl_info = ttk.Label(
            content,
            text="Sesión 19 — histórico, planificación de pases y próximas adquisiciones Sentinel-2:",
            font=("Helvetica", 11, "bold"),
        )
        lbl_info.pack(anchor="w", pady=5)

        guide = ttk.LabelFrame(content, text="Guía de ejecución", padding=10)
        guide.pack(fill="x", pady=(5, 10))
        ttk.Label(
            guide,
            text="1. Ejecuta el histórico.  2. Representa el gráfico.  3. Calcula los pases TLE.  4. Une histórico, planes y meteorología.\n"
                 "Los proyectos disponibles están en sesiones/sesion19/projects. Los resultados se guardan en sesiones/sesion19/output/<proyecto>/.",
            justify="left",
            wraplength=1050,
        ).pack(anchor="w")

        form = ttk.Frame(content)
        form.pack(fill="x", pady=5)

        ttk.Label(form, text="Proyecto:").grid(row=0, column=0, sticky="w", pady=5)
        self.ent_s19_project = ttk.Entry(form, width=24)
        self.ent_s19_project.insert(0, "eetac_27_11_26")
        self.ent_s19_project.grid(row=0, column=1, sticky="w", padx=10)

        ttk.Label(form, text="Satélite:").grid(row=1, column=0, sticky="w", pady=5)
        self.ent_s19_satellite = ttk.Entry(form, width=24)
        self.ent_s19_satellite.insert(0, "S2B")
        self.ent_s19_satellite.grid(row=1, column=1, sticky="w", padx=10)

        ttk.Label(form, text="Días a prever:").grid(row=2, column=0, sticky="w", pady=5)
        self.ent_s19_days = ttk.Entry(form, width=24)
        self.ent_s19_days.insert(0, "30")
        self.ent_s19_days.grid(row=2, column=1, sticky="w", padx=10)

        self.btn_s19_acquire = ttk.Button(
            content,
            text="1. Consultar histórico de adquisiciones",
            command=lambda: self.run_command([
                sys.executable, "-m",
                "sesiones.sesion19.acquisition_forecaster.historical_analysis",
                "--project", self.ent_s19_project.get(), "--action", "acquire",
            ]),
        )
        self.btn_s19_acquire.pack(anchor="w", fill="x", pady=4)

        ttk.Button(
            content,
            text="2. Representar histórico adquirido",
            command=lambda: self.run_command([
                sys.executable, "-m",
                "sesiones.sesion19.acquisition_forecaster.historical_analysis",
                "--project", self.ent_s19_project.get(), "--action", "plot",
            ]),
        ).pack(anchor="w", fill="x", pady=4)

        ttk.Button(
            content,
            text="3. Calcular pases orbitales",
            command=lambda: self.run_command([
                sys.executable, "-m",
                "sesiones.sesion19.acquisition_forecaster.pass_forecaster",
                "--project", self.ent_s19_project.get(),
                "--satelite", self.ent_s19_satellite.get(),
                "--dias", self.ent_s19_days.get(),
            ]),
        ).pack(anchor="w", fill="x", pady=4)

        ttk.Button(
            content,
            text="4. Calcular próximas oportunidades",
            command=lambda: self.run_command([
                sys.executable, "-m",
                "sesiones.sesion19.acquisition_forecaster.next_opportunity",
                "--project", self.ent_s19_project.get(),
                "--dias", self.ent_s19_days.get(), "--meteo", "--tle",
            ]),
        ).pack(anchor="w", fill="x", pady=4)

    def build_calibracion_tab(self):
        content = self.make_scrollable_tab(self.tab_calibracion)
        session_dir = os.path.join(self.base_dir, "sesiones", "sesion21_22")

        ttk.Label(
            content,
            text="Calibración de campo — GNSS, geometría, radiometría, costa y Ground Truth:",
            font=("Helvetica", 11, "bold"),
        ).pack(anchor="w", pady=5)

        guide = ttk.LabelFrame(content, text="Guía de ejecución", padding=10)
        guide.pack(fill="x", pady=(5, 10))
        ttk.Label(
            guide,
            text="Orden recomendado: 1) promediar GNSS, 2) calibrar geometría, 3) calibrar radiometría, 4) comparar costas, 5) generar GT con GEE.\n"
                 "Los archivos de entrada deben corresponder a la campaña indicada en campana.json. Los resultados se guardan dentro de sesiones/sesion21_22/.",
            justify="left",
            wraplength=1050,
        ).pack(anchor="w")

        gnss = ttk.LabelFrame(content, text="1. GNSS estático", padding=10)
        gnss.pack(fill="x", pady=5)
        self.ent_gnss_pos = ttk.Entry(gnss, width=42)
        self.ent_gnss_pos.grid(row=0, column=1, padx=5, pady=3)
        ttk.Label(gnss, text="Archivo .pos:").grid(row=0, column=0, sticky="w")
        ttk.Button(gnss, text="Buscar", command=self.browse_gnss_pos).grid(row=0, column=2)

        self.ent_gnss_punto = ttk.Entry(gnss, width=20)
        self.ent_gnss_punto.insert(0, "P3")
        self.ent_gnss_punto.grid(row=1, column=1, sticky="w", padx=5, pady=3)
        ttk.Label(gnss, text="Punto:").grid(row=1, column=0, sticky="w")

        self.ent_gnss_equipo = ttk.Entry(gnss, width=20)
        self.ent_gnss_equipo.insert(0, "grupo_12")
        self.ent_gnss_equipo.grid(row=1, column=3, sticky="w", padx=5)
        ttk.Label(gnss, text="Equipo:").grid(row=1, column=2, sticky="w")

        ttk.Label(gnss, text="Inicio:").grid(row=2, column=0, sticky="w")
        self.ent_gnss_inicio = ttk.Entry(gnss, width=20)
        self.ent_gnss_inicio.grid(row=2, column=1, sticky="w", padx=5)
        ttk.Label(gnss, text="Fin:").grid(row=2, column=2, sticky="w")
        self.ent_gnss_fin = ttk.Entry(gnss, width=20)
        self.ent_gnss_fin.grid(row=2, column=3, sticky="w", padx=5)
        ttk.Button(gnss, text="Promediar soluciones", command=self.run_gnss_average).grid(row=3, column=0, columnspan=4, sticky="ew", pady=5)

        geometry = ttk.LabelFrame(content, text="2. Calibración geométrica", padding=10)
        geometry.pack(fill="x", pady=5)
        ttk.Label(geometry, text="Hoja GNSS:").grid(row=0, column=0, sticky="w")
        self.ent_geometry_coords = ttk.Entry(geometry, width=36)
        self.ent_geometry_coords.insert(0, "calibration_session_coordinates.csv")
        self.ent_geometry_coords.grid(row=0, column=1, padx=5)
        ttk.Label(geometry, text="Modo:").grid(row=1, column=0, sticky="w")
        self.ent_geometry_mode = ttk.Combobox(geometry, values=["auto", "clic", "plantilla"], state="readonly", width=18)
        self.ent_geometry_mode.set("auto")
        self.ent_geometry_mode.grid(row=1, column=1, sticky="w", padx=5)
        ttk.Button(geometry, text="Ejecutar geometría", command=self.run_geometry).grid(row=2, column=0, columnspan=2, sticky="ew", pady=5)

        radiometry = ttk.LabelFrame(content, text="3. Calibración radiométrica", padding=10)
        radiometry.pack(fill="x", pady=5)
        ttk.Label(radiometry, text="CSV láminas:").grid(row=0, column=0, sticky="w")
        self.ent_radio_laminas = ttk.Entry(radiometry, width=30)
        self.ent_radio_laminas.insert(0, "laminas.csv")
        self.ent_radio_laminas.grid(row=0, column=1, padx=5)
        ttk.Label(radiometry, text="Foto clara:").grid(row=1, column=0, sticky="w")
        self.ent_radio_blanca = ttk.Entry(radiometry, width=30)
        self.ent_radio_blanca.grid(row=1, column=1, padx=5)
        ttk.Label(radiometry, text="Foto oscura:").grid(row=2, column=0, sticky="w")
        self.ent_radio_negra = ttk.Entry(radiometry, width=30)
        self.ent_radio_negra.grid(row=2, column=1, padx=5)
        ttk.Button(radiometry, text="Ejecutar radiometría", command=self.run_radiometry).grid(row=3, column=0, columnspan=2, sticky="ew", pady=5)

        coast = ttk.LabelFrame(content, text="4. Comparación de costas", padding=10)
        coast.pack(fill="x", pady=5)
        ttk.Button(coast, text="Comparar variantes", command=self.run_coast_comparison).pack(fill="x")

        gee = ttk.LabelFrame(content, text="5. Ground Truth con Google Earth Engine", padding=10)
        gee.pack(fill="x", pady=5)
        ttk.Label(gee, text="Project ID GCP:").grid(row=0, column=0, sticky="w")
        self.ent_gee_project = ttk.Entry(gee, width=28)
        self.ent_gee_project.grid(row=0, column=1, padx=5)
        ttk.Label(gee, text="CSV fechas:").grid(row=1, column=0, sticky="w")
        self.ent_gee_dates = ttk.Entry(gee, width=30)
        self.ent_gee_dates.insert(0, "projects/shadnagar/ground_truth/shadnagar_gt_10dates.csv")
        self.ent_gee_dates.grid(row=1, column=1, padx=5)
        ttk.Button(gee, text="Generar Ground Truth GEE", command=self.run_gee_ground_truth).grid(row=2, column=0, columnspan=2, sticky="ew", pady=5)

    def browse_gnss_pos(self):
        path = filedialog.askopenfilename(
            title="Seleccionar solución RTKLIB",
            filetypes=[("RTKLIB POS", "*.pos"), ("Todos", "*")],
        )
        if path:
            self.ent_gnss_pos.delete(0, tk.END)
            self.ent_gnss_pos.insert(0, path)

    def run_gnss_average(self):
        pos = self.ent_gnss_pos.get().strip()
        if not pos or not os.path.isfile(pos):
            messagebox.showwarning("Falta el archivo", "Selecciona un archivo .pos válido.")
            return
        command = [sys.executable, "gnss_estatico.py", "promediar", pos,
                   "--punto", self.ent_gnss_punto.get().strip(),
                   "--equipo", self.ent_gnss_equipo.get().strip(),
                   "--hoja", "calibration_session_coordinates.csv"]
        inicio = self.ent_gnss_inicio.get().strip()
        fin = self.ent_gnss_fin.get().strip()
        if inicio:
            command += ["--inicio", inicio]
        if fin:
            command += ["--fin", fin]
        self.run_command(command, cwd=os.path.join(self.base_dir, "sesiones", "sesion21_22"))

    def run_geometry(self):
        coords = self.ent_geometry_coords.get().strip()
        session_dir = os.path.join(self.base_dir, "sesiones", "sesion21_22")
        if not os.path.isfile(os.path.join(session_dir, coords)):
            messagebox.showwarning("Falta la hoja GNSS", f"No existe {coords} en la carpeta de la sesión.")
            return
        self.run_command([sys.executable, "geometria_eetac.py", "--coordenadas", coords,
                          "--modo", self.ent_geometry_mode.get()], cwd=session_dir)

    def run_radiometry(self):
        laminas = self.ent_radio_laminas.get().strip()
        blanca = self.ent_radio_blanca.get().strip()
        negra = self.ent_radio_negra.get().strip()
        session_dir = os.path.join(self.base_dir, "sesiones", "sesion21_22")
        required = [(laminas, "CSV de láminas"), (blanca, "foto clara"), (negra, "foto oscura")]
        missing = [label for value, label in required if not value or not os.path.isfile(os.path.join(session_dir, value))]
        if missing:
            messagebox.showwarning("Archivos incompletos", "Faltan: " + ", ".join(missing))
            return
        self.run_command([sys.executable, "radiometria_eetac.py", "--laminas", laminas,
                          "--foto-blanco", blanca, "--foto-negro", negra], cwd=session_dir)

    def run_coast_comparison(self):
        session_dir = os.path.join(self.base_dir, "sesiones", "sesion21_22")
        correction = os.path.join(session_dir, "resultados_geometria", "correccion_geometrica.json")
        if not os.path.isfile(correction):
            messagebox.showwarning("Falta calibración geométrica", "Ejecuta primero el módulo de geometría.")
            return
        self.run_command([sys.executable, "costa_eetac.py", "--correccion",
                          "resultados_geometria/correccion_geometrica.json"], cwd=session_dir)

    def run_gee_ground_truth(self):
        project = self.ent_gee_project.get().strip()
        dates = self.ent_gee_dates.get().strip()
        if not project:
            messagebox.showwarning("Falta el proyecto GEE", "Introduce el Project ID de Google Cloud.")
            return
        date_path = os.path.join(self.base_dir, dates)
        if not os.path.isfile(date_path):
            messagebox.showwarning("Falta el CSV de fechas", f"No existe {dates}.")
            return
        self.run_command([sys.executable, "gee_ground_truth.py", "--project", project,
                          "--dates-from", dates,
                          "--out", "projects/shadnagar/ground_truth/shadnagar_gt_gee.csv"], cwd=self.base_dir)

    def run_command(self, cmd_list, cwd=None):
        def thread_target():
            self.log(f"\n[EJECUTANDO]: {' '.join(cmd_list)}")
            try:
                proc = subprocess.Popen(
                    cmd_list,
                    cwd=cwd or self.base_dir,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1
                )
                for line in proc.stdout:
                    self.log(line.strip())
                proc.wait()
                if proc.returncode == 0:
                    self.log("[ÉXITO]: Proceso finalizado correctamente.")
                else:
                    self.log(f"[ERROR]: El proceso terminó con código {proc.returncode}.")
            except Exception as e:
                self.log(f"[EXCEPCIÓN]: {str(e)}")

        threading.Thread(target=thread_target, daemon=True).start()

if __name__ == "__main__":
    root = tk.Tk()
    app = CoastalControlApp(root)
    root.mainloop()