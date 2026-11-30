# src/utils.py
import contextlib
import sys

PISO_PROB = 1e-3  # piso de probabilidad para el log-score (igual para todos los modelos)


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


@contextlib.contextmanager
def capturar_reporte(ruta):
    """Todo lo que se imprima dentro del bloque va a la consola Y al archivo `ruta`."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    original = sys.stdout
    with open(ruta, "w", encoding="utf-8") as f:
        sys.stdout = _Tee(original, f)
        try:
            yield
        finally:
            sys.stdout = original


def progreso(msg: str):
    """Mensajes de avance: van a stderr, no ensucian el reporte."""
    print(msg, file=sys.stderr, flush=True)


def titulo(txt: str, ancho: int = 90, ch: str = "="):
    print("\n" + ch * ancho)
    print(txt)
    print(ch * ancho)
