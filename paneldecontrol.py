import os
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext

# carpeta de este script: los demás scripts se ejecutan desde aquí, así el panel
# funciona aunque se abra desde otra carpeta (doble clic, IDE...)
CARPETA_SCRIPTS = os.path.dirname(os.path.abspath(__file__))


class CoastalControlApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Panel de Control - Monitorización y Pronóstico de Costa (CDIO1)")
        self.root.geometry("1100x750")

        # configurar estilos visuales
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
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=5)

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

    def build_descarga_tab(self):
        lbl_info = ttk.Label(
            self.tab_descarga, 
            text="Descarga de imágenes Sentinel-2 (L2A y/o L1C) desde Copernicus Data Space Ecosystem:",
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

        # nivel de producto: L2A (costa, sesion5.py) y/o L1C (calibración radiométrica)
        ttk.Label(form_frame, text="Producto a descargar:").grid(row=3, column=0, sticky="w", pady=5)
        self.var_producto = tk.StringVar(value="L2A")
        prod_frame = ttk.Frame(form_frame)
        prod_frame.grid(row=3, column=1, sticky="w", padx=10)
        for texto, valor in [("Solo L2A", "L2A"), ("Solo L1C", "L1C"), ("L2A + L1C", "ambos")]:
            ttk.Radiobutton(prod_frame, text=texto, value=valor,
                            variable=self.var_producto).pack(side="left", padx=(0, 10))
        ttk.Label(
            form_frame,
            text="L2A -> Imagenes/zips_entrada (para sesion5.py) | L1C -> Imagenes/zips_L1C (calibración radiométrica)",
            font=("Helvetica", 8, "italic"),
        ).grid(row=4, column=0, columnspan=2, sticky="w")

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
            command=lambda: self.run_command(["python", "sesion5.py"])
        )
        btn_s5.pack(anchor="w", fill="x", pady=5)

        btn_ext = ttk.Button(
            self.tab_procesamiento, 
            text="2. Extraer Bordes de Costa [extract_shorelines.py]", 
            command=lambda: self.run_command(["python", "extract_shorelines.py", "-p", "costa_principal"])
        )
        btn_ext.pack(anchor="w", fill="x", pady=5)

        btn_calc = ttk.Button(
            self.tab_procesamiento, 
            text="3. Calcular Distancias por Transecto [calculate_erosion.py]", 
            command=lambda: self.run_command(["python", "calculate_erosion.py", "-p", "costa_principal"])
        )
        btn_calc.pack(anchor="w", fill="x", pady=5)

        btn_vis = ttk.Button(
            self.tab_procesamiento, 
            text="4. Visualizar Distancias Extraídas [analyze.py]", 
            command=lambda: self.run_command(["python", "analyze.py", "-p", "costa_principal"])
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
            command=lambda: self.run_command(["python", "eda_and_parametric_models.py"])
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
            command=lambda: self.run_command(["python", "forecasting_lstm.py"])
        )
        btn_lstm.pack(anchor="w", fill="x", pady=15)

    def create_console(self):
        console_frame = ttk.LabelFrame(self.root, text="Consola de Salida / Registro", padding=10)
        console_frame.pack(fill="both", expand=True, padx=10, pady=10)

        self.console = scrolledtext.ScrolledText(console_frame, height=12, bg="#1e1e1e", fg="#00ff00", font=("Consolas", 9))
        self.console.pack(fill="both", expand=True)

    def log(self, text):
        # Tkinter no es seguro entre hilos: la escritura en la consola se
        # programa en el hilo principal con after()
        def escribir():
            self.console.insert(tk.END, text + "\n")
            self.console.see(tk.END)
        self.root.after(0, escribir)

    def parametros_descarga(self):
        """valida el formulario y devuelve la lista de argumentos (o None)"""
        inicio, fin = self.ent_inicio.get().strip(), self.ent_fin.get().strip()
        for nombre, valor in (("Fecha Inicio", inicio), ("Fecha Fin", fin)):
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", valor):
                messagebox.showerror("Dato no válido", f"{nombre} debe tener el formato YYYY-MM-DD.")
                return None
        if inicio > fin:
            messagebox.showerror("Dato no válido", "La fecha de inicio es posterior a la de fin.")
            return None
        try:
            nube = float(self.ent_nube.get().replace(",", "."))
        except ValueError:
            messagebox.showerror("Dato no válido", "La nubosidad máxima debe ser un número (0-100).")
            return None
        return ["descarga_copernicus.py", "--inicio", inicio, "--fin", fin,
                "--nubosidad", str(nube), "--producto", self.var_producto.get()]

    def run_descarga_listar(self):
        cmd = self.parametros_descarga()
        if cmd:
            self.run_command(["python"] + cmd + ["--solo-listar"])

    def run_descarga_real(self):
        cmd = self.parametros_descarga()
        if cmd:
            self.run_command(["python"] + cmd)

    def run_command(self, cmd_list):
        # "python" se sustituye por el mismo intérprete que ejecuta el panel
        # (evita usar otro Python sin las librerías instaladas) y -u hace que
        # la salida llegue a la consola en tiempo real
        if cmd_list and cmd_list[0] == "python":
            cmd_list = [sys.executable, "-u"] + cmd_list[1:]
        entorno = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")

        def thread_target():
            self.log(f"\n[EJECUTANDO]: {' '.join(cmd_list)}")
            try:
                proc = subprocess.Popen(
                    cmd_list,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    cwd=CARPETA_SCRIPTS,
                    env=entorno,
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