# Sesiones integradas

Este directorio contiene módulos avanzados mantenidos separados del flujo principal.

## Sesión 19: predicción de adquisiciones

Paquete: `sesiones/sesion19/acquisition_forecaster/`

Contiene planificación de pases, interpretación de planes ESA/KML, TLE y predicción temporal.

Ejemplo:

```bash
python -m sesiones.sesion19.acquisition_forecaster.pass_forecaster --project eetac_h2_26
```

Los proyectos se leen desde `sesiones/sesion19/projects/`, los TLE desde `sesiones/sesion19/tles/` y los resultados se escriben en `sesiones/sesion19/output/`.

## Sesiones 21-22: calibración de campo

Carpeta: `sesiones/sesion21_22/`

Contiene procesamiento GNSS, geometría, radiometría y comparación de costes de costa.

Configuración: `sesiones/sesion21_22/campana.json`

Ejemplos:

```bash
cd sesiones/sesion21_22
python gnss_estatico.py promediar grupo3.pos --punto P3 --equipo equipo_1
python geometria_eetac.py --coordenadas calibration_session_coordinates.csv --modo clic
python radiometria_eetac.py --laminas laminas.csv --foto-blanco blanco.jpg --foto-negro negro.jpg
python costa_eetac.py
```

Las sesiones solo usan variables de entorno para las credenciales Copernicus:

```bash
export CDSE_USER="tu_usuario"
export CDSE_PASSWORD="tu_clave"
```

No se leen credenciales ni ejecutan acciones automáticamente desde el programa principal.
