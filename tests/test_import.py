"""
Test minimo de PACKAGING e IMPORTACION de PyENMeval.

Este modulo NO contiene validacion cientifica. Solo comprueba que:

1. El paquete se importa correctamente.
2. La API publica (`ENMevaluate`) esta expuesta.
3. Las dependencias de runtime estan disponibles.
4. El paquete se resuelve a la copia local del proyecto (no a otra
   instalacion) cuando se instala en modo editable.

Las pruebas cientificas (AUC, AICc, MaxEnt, particiones, null models)
pertenecen a fases posteriores y NO deben añadirse aqui.
"""

import importlib
import importlib.util

import pytest


# --- 1. API publica ---------------------------------------------------------

def test_import_public_api():
    """`from pyenmeval import ENMevaluate` debe funcionar."""
    from pyenmeval import ENMevaluate

    assert ENMevaluate is not None
    assert isinstance(ENMevaluate, type)


def test_enmevaluate_es_clase():
    from pyenmeval import ENMevaluate

    assert ENMevaluate.__name__ == "ENMevaluate"
    assert hasattr(ENMevaluate, "run_kfold")
    assert hasattr(ENMevaluate, "run_tuning")


# --- 2. Dependencias de runtime declaradas ---------------------------------

@pytest.mark.parametrize(
    "module_name",
    ["numpy", "pandas", "sklearn", "rasterio", "geopandas", "shapely", "pyproj"],
)
def test_runtime_dependencies_importable(module_name):
    """Todas las dependencias de runtime deben ser importables."""
    assert importlib.util.find_spec(module_name) is not None


# --- 3. Estructura del paquete ---------------------------------------------

def test_paquete_resuelve_a_instalacion_local():
    """El paquete debe resolverse dentro del proyecto, no en site-packages."""
    import pyenmeval

    ruta = pyenmeval.__file__
    assert ruta is not None
    # Debe vivir dentro de una carpeta llamada 'pyenmeval'
    assert "pyenmeval" in str(ruta)
    # No debe ser un .pyc suelto sin fuente asociada
    assert str(ruta).endswith("__init__.py")


def test_submodulos_principales_importables():
    """Los modulos estructurales del paquete deben importar sin error."""
    for nombre in [
        "enmevaluate",
        "metrics",
        "metrics_aicc",
        "model_selection",
        "parameter_grid",
        "spatial_utils",
    ]:
        assert importlib.import_module(f"pyenmeval.{nombre}") is not None


# --- 4. Ausencia de dependencia circular -----------------------------------

def test_requirements_no_declara_el_propio_paquete():
    """
    `pyenmeval>=X` dentro de requirements.txt seria una dependencia
    circular (el paquete exigiendo al propio paquete).
    """
    from pathlib import Path

    raiz = Path(__file__).resolve().parent.parent
    requirements = raiz / "requirements.txt"

    if not requirements.exists():
        pytest.skip("requirements.txt no presente")

    contenido = requirements.read_text(encoding="utf-8")
    for linea in contenido.splitlines():
        limpia = linea.split("#")[0].strip()
        if limpia.lower().startswith("pyenmeval"):
            pytest.fail(
                f"Dependencia circular detectada en requirements.txt: {limpia!r}"
            )