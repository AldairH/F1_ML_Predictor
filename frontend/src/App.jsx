import React, { useState, useEffect, useCallback } from "react";
import {
  Trophy,
  Activity,
  Sliders,
  Flame,
  CheckCircle2,
  XCircle,
  Play,
  Plus,
  Trash2,
  BarChart3,
  RotateCcw,
  Wifi,
  WifiOff,
  RefreshCw,
  Gauge,
  TrendingUp,
  Award,
  Sun,
  Moon,
} from "lucide-react";

const API_URL = "http://127.0.0.1:8000/api";

const PILOTOS_PRESET_ACTUAL = [
  {
    piloto_id: "norris",
    piloto_codigo: "NOR",
    piloto_nombre: "Lando Norris",
    constructor_nombre: "McLaren",
    puntos_actuales: 322,
    ritmo_posicion_media: 1.9,
    parrilla_media: 1.8,
    tasa_dnf: 0.04,
  },
  {
    piloto_id: "max_verstappen",
    piloto_codigo: "VER",
    piloto_nombre: "Max Verstappen",
    constructor_nombre: "Red Bull",
    puntos_actuales: 315,
    ritmo_posicion_media: 2.1,
    parrilla_media: 2.2,
    tasa_dnf: 0.05,
  },
  {
    piloto_id: "leclerc",
    piloto_codigo: "LEC",
    piloto_nombre: "Charles Leclerc",
    constructor_nombre: "Ferrari",
    puntos_actuales: 298,
    ritmo_posicion_media: 2.5,
    parrilla_media: 2.1,
    tasa_dnf: 0.06,
  },
  {
    piloto_id: "piastri",
    piloto_codigo: "PIA",
    piloto_nombre: "Oscar Piastri",
    constructor_nombre: "McLaren",
    puntos_actuales: 280,
    ritmo_posicion_media: 3.2,
    parrilla_media: 3.4,
    tasa_dnf: 0.05,
  },
  {
    piloto_id: "hamilton",
    piloto_codigo: "HAM",
    piloto_nombre: "Lewis Hamilton",
    constructor_nombre: "Ferrari",
    puntos_actuales: 245,
    ritmo_posicion_media: 4.1,
    parrilla_media: 4.5,
    tasa_dnf: 0.06,
  },
  {
    piloto_id: "russell",
    piloto_codigo: "RUS",
    piloto_nombre: "George Russell",
    constructor_nombre: "Mercedes",
    puntos_actuales: 210,
    ritmo_posicion_media: 5.0,
    parrilla_media: 4.8,
    tasa_dnf: 0.08,
  },
];

const ESTILO_EQUIPO = (equipo = "", isDark = false) => {
  const eq = equipo.toLowerCase();
  if (eq.includes("ferrari"))
    return isDark
      ? { badge: "border-red-500/50 bg-red-500/15 text-red-400", bar: "bg-red-500" }
      : { badge: "border-red-300 bg-red-50 text-[#B91C1C]", bar: "bg-[#C8102E]" };
  if (eq.includes("mclaren"))
    return isDark
      ? { badge: "border-orange-500/50 bg-orange-500/15 text-orange-400", bar: "bg-orange-500" }
      : { badge: "border-orange-300 bg-orange-50 text-orange-800", bar: "bg-orange-600" };
  if (eq.includes("red bull"))
    return isDark
      ? { badge: "border-blue-500/50 bg-blue-500/15 text-blue-400", bar: "bg-blue-500" }
      : { badge: "border-blue-300 bg-blue-50 text-blue-900", bar: "bg-blue-700" };
  if (eq.includes("mercedes"))
    return isDark
      ? { badge: "border-teal-400/50 bg-teal-400/15 text-teal-300", bar: "bg-teal-400" }
      : { badge: "border-teal-300 bg-teal-50 text-teal-800", bar: "bg-teal-600" };
  if (eq.includes("aston"))
    return isDark
      ? { badge: "border-emerald-500/50 bg-emerald-500/15 text-emerald-400", bar: "bg-emerald-500" }
      : { badge: "border-emerald-300 bg-emerald-50 text-emerald-800", bar: "bg-emerald-700" };
  if (eq.includes("williams"))
    return isDark
      ? { badge: "border-sky-400/50 bg-sky-400/15 text-sky-300", bar: "bg-sky-400" }
      : { badge: "border-sky-300 bg-sky-50 text-sky-800", bar: "bg-sky-600" };
  if (eq.includes("alpine"))
    return isDark
      ? { badge: "border-pink-500/50 bg-pink-500/15 text-pink-400", bar: "bg-pink-500" }
      : { badge: "border-pink-300 bg-pink-50 text-pink-800", bar: "bg-pink-600" };
  if (eq.includes("haas"))
    return isDark
      ? { badge: "border-zinc-400/50 bg-zinc-400/15 text-zinc-200", bar: "bg-zinc-400" }
      : { badge: "border-zinc-300 bg-zinc-100 text-zinc-800", bar: "bg-zinc-600" };
  if (eq.includes("rb") || eq.includes("alphatauri") || eq.includes("racing bulls"))
    return isDark
      ? { badge: "border-indigo-400/50 bg-indigo-400/15 text-indigo-300", bar: "bg-indigo-400" }
      : { badge: "border-indigo-300 bg-indigo-50 text-indigo-800", bar: "bg-indigo-600" };
  if (eq.includes("sauber") || eq.includes("kick") || eq.includes("alfa"))
    return isDark
      ? { badge: "border-lime-400/50 bg-lime-400/15 text-lime-300", bar: "bg-lime-400" }
      : { badge: "border-lime-300 bg-lime-50 text-lime-800", bar: "bg-lime-600" };
  return isDark
    ? { badge: "border-zinc-600 bg-zinc-800 text-zinc-300", bar: "bg-zinc-500" }
    : { badge: "border-zinc-300 bg-zinc-100 text-zinc-700", bar: "bg-zinc-500" };
};

export default function App() {
  const [isDark, setIsDark] = useState(() => {
    const guardado = localStorage.getItem("f1_ml_theme");
    return guardado === "dark";
  });

  useEffect(() => {
    localStorage.setItem("f1_ml_theme", isDark ? "dark" : "light");
  }, [isDark]);

  const [tabActiva, setTabActiva] = useState("historico");
  const [apiOnline, setApiOnline] = useState(null);

  // Estados Pestaña 1: Explorador Histórico
  const [anio, setAnio] = useState(2025);
  const [rondasDisp, setRondasDisp] = useState([]);
  const [rondaSel, setRondaSel] = useState(18);
  const [soloVivos, setSoloVivos] = useState(true);
  const [pilotoFoco, setPilotoFoco] = useState("TODOS");
  const [dataHistorica, setDataHistorica] = useState(null);
  const [cargandoHist, setCargandoHist] = useState(false);

  // Estados Pestaña 2: Simulador Custom / Temporada Actual
  const [carrerasRest, setCarrerasRest] = useState(5);
  const [sprintsRest, setSprintsRest] = useState(2);
  const [nSimsCustom] = useState(5000);
  const [soloVivosCustom, setSoloVivosCustom] = useState(false);
  const [pilotosCustom, setPilotosCustom] = useState(PILOTOS_PRESET_ACTUAL);
  const [resCustom, setResCustom] = useState(null);
  const [cargandoCustom, setCargandoCustom] = useState(false);

  // Nuevo piloto para agregar a la parrilla custom
  const [nuevoPiloto, setNuevoPiloto] = useState({
    piloto_codigo: "",
    piloto_nombre: "",
    constructor_nombre: "",
    puntos_actuales: 150,
    ritmo_posicion_media: 6.0,
    parrilla_media: 6.0,
    tasa_dnf: 0.1,
  });

  // Estados Pestaña 3: Métricas del Informe
  const [metricasInforme, setMetricasInforme] = useState(null);

  // Cargar rondas con AbortController para evitar falsos desconectados
  const cargarRondas = useCallback(
    (signal) => {
      fetch(`${API_URL}/temporadas/${anio}/rondas`, { signal })
        .then((r) => {
          if (!r.ok) throw new Error("API Error");
          return r.json();
        })
        .then((d) => {
          setApiOnline(true);
          const lista = d.rondas || [];
          setRondasDisp(lista);
          const rDefault =
            anio === 2021 ? 15 : anio === 2025 ? 18 : Math.min(12, d.total_rondas || 12);
          setRondaSel(rDefault);
        })
        .catch((err) => {
          if (err.name === "AbortError") return;
          setApiOnline(false);
        });
    },
    [anio]
  );

  useEffect(() => {
    const controller = new AbortController();
    cargarRondas(controller.signal);
    return () => controller.abort();
  }, [cargarRondas]);

  // Simular corte histórico con AbortController
  useEffect(() => {
    if (!rondaSel) return;
    const controller = new AbortController();
    setCargandoHist(true);

    fetch(
      `${API_URL}/simular-historico/${anio}/${rondaSel}?solo_vivos=${soloVivos}&n_simulaciones=5000`,
      { signal: controller.signal }
    )
      .then((r) => {
        if (!r.ok) throw new Error("API Error");
        return r.json();
      })
      .then((d) => {
        setApiOnline(true);
        setDataHistorica(d);
        setCargandoHist(false);
      })
      .catch((err) => {
        if (err.name === "AbortError") return;
        setCargandoHist(false);
        fetch(`${API_URL}/resumen-metricas`)
          .then((res) => setApiOnline(res.ok))
          .catch(() => setApiOnline(false));
      });

    return () => controller.abort();
  }, [anio, rondaSel, soloVivos]);

  // Cargar métricas del informe
  const cargarMetricas = useCallback(() => {
    fetch(`${API_URL}/resumen-metricas`)
      .then((r) => {
        if (!r.ok) throw new Error("API Error");
        return r.json();
      })
      .then((d) => {
        setApiOnline(true);
        setMetricasInforme(d);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    cargarMetricas();
  }, [cargarMetricas]);

  const ejecutarSimulacionCustom = useCallback(() => {
    setCargandoCustom(true);
    fetch(`${API_URL}/simular-custom`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        carreras_restantes: Number(carrerasRest),
        sprints_restantes: Number(sprintsRest),
        n_simulaciones: Number(nSimsCustom),
        temperatura: 1.15,
        pilotos: pilotosCustom,
      }),
    })
      .then((r) => {
        if (!r.ok) throw new Error("API Error");
        return r.json();
      })
      .then((d) => {
        setApiOnline(true);
        setResCustom(d);
        setCargandoCustom(false);
      })
      .catch(() => {
        setCargandoCustom(false);
        fetch(`${API_URL}/resumen-metricas`)
          .then((res) => setApiOnline(res.ok))
          .catch(() => setApiOnline(false));
      });
  }, [carrerasRest, sprintsRest, nSimsCustom, pilotosCustom]);

  useEffect(() => {
    if (tabActiva === "custom" && !resCustom) {
      ejecutarSimulacionCustom();
    }
    if (tabActiva === "metricas" && !metricasInforme) {
      cargarMetricas();
    }
  }, [tabActiva, resCustom, metricasInforme, ejecutarSimulacionCustom, cargarMetricas]);

  const reintentarConexion = () => {
    cargarRondas();
    cargarMetricas();
  };

  const actualizarPilotoCustom = (idx, campo, valor) => {
    const copia = [...pilotosCustom];
    copia[idx][campo] =
      campo.includes("nombre") || campo.includes("codigo") ? valor : Number(valor);
    setPilotosCustom(copia);
  };

  const agregarPilotoCustom = (e) => {
    e.preventDefault();
    if (!nuevoPiloto.piloto_nombre) return;
    const id = nuevoPiloto.piloto_nombre.toLowerCase().replace(/\s+/g, "_");
    const cod =
      nuevoPiloto.piloto_codigo ||
      nuevoPiloto.piloto_nombre.substring(0, 3).toUpperCase();
    setPilotosCustom([
      ...pilotosCustom,
      { ...nuevoPiloto, piloto_id: id, piloto_codigo: cod },
    ]);
    setNuevoPiloto({
      piloto_codigo: "",
      piloto_nombre: "",
      constructor_nombre: "",
      puntos_actuales: 100,
      ritmo_posicion_media: 7.0,
      parrilla_media: 7.0,
      tasa_dnf: 0.1,
    });
  };

  const resultadosFiltrados =
    dataHistorica?.resultados?.filter((r) =>
      pilotoFoco === "TODOS" ? true : r.piloto_id === pilotoFoco
    ) || [];

  const detallePilotoSeleccionado =
    pilotoFoco !== "TODOS"
      ? dataHistorica?.resultados?.find((r) => r.piloto_id === pilotoFoco)
      : null;

  const maxTechoTabla =
    resultadosFiltrados.reduce((acc, r) => Math.max(acc, r.techo_maximo || 0), 1) || 1;

  // Clases reutilizables según tema (blanco suave #F4F4F5 en oscuro para evitar deslumbramiento)
  const cardBase = isDark
    ? "bg-[#12151E]/95 border border-zinc-800/90"
    : "bg-white border border-zinc-200";
  const textTitle = isDark ? "text-zinc-100" : "text-zinc-900";
  const textMuted = isDark ? "text-zinc-400" : "text-zinc-500";
  const inputBase = isDark
    ? "bg-zinc-900 border border-zinc-700 text-zinc-100 focus:border-red-500"
    : "bg-zinc-50 border border-zinc-300 text-zinc-900 focus:border-[#C8102E] focus:bg-white";
  const tableHeaderBg = isDark
    ? "border-b border-zinc-800 text-zinc-400 bg-zinc-900/70"
    : "border-b border-zinc-200 text-zinc-500 bg-zinc-50";
  const tableDivider = isDark ? "divide-zinc-800/60" : "divide-zinc-200/80";
  const rowHover = isDark ? "hover:bg-zinc-800/35" : "hover:bg-zinc-50/90";

  return (
    <div
      className={`min-h-screen flex flex-col transition-colors duration-200 ${
        isDark
          ? "theme-dark bg-[#090A0F] bg-checkered-dark text-zinc-100"
          : "theme-light bg-[#F5F5F4] bg-checkered-light text-zinc-900"
      }`}
    >
      {/* FRANJA SUPERIOR DE META DE CARRERAS (2 FILAS IGUALES DE 10px CADA UNA = h-5 / 20px) */}
      <div
        className={`h-5 w-full border-b ${
          isDark
            ? "strip-checkered-dark border-red-600/60"
            : "strip-checkered-light border-[#C8102E]"
        }`}
      />

      {/* HEADER NÍTIDO SIN DESLUMBRAMIENTO */}
      <header
        className={`border-b sticky top-0 z-30 transition-colors duration-200 ${
          isDark
            ? "border-zinc-800 bg-[#0D0F16]"
            : "border-zinc-200 bg-white"
        }`}
      >
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3.5 flex flex-col xl:flex-row xl:items-center xl:justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <div
              className={`w-1.5 h-10 rounded-full shrink-0 ${
                isDark ? "bg-red-600" : "bg-[#C8102E]"
              }`}
            />
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`text-[10px] font-semibold uppercase tracking-wider px-2 py-0.5 rounded border ${
                    isDark
                      ? "bg-red-600/15 text-red-400 border-red-500/30"
                      : "bg-red-50 text-[#B91C1C] border-red-200"
                  }`}
                >
                  LightGBM LambdaRank + Plackett-Luce MC
                </span>
                <span className={`text-[11px] font-mono-num ${textMuted}`}>
                  2014–2025 Hybrid Era
                </span>
                {apiOnline === true && (
                  <span
                    className={`inline-flex items-center gap-1.5 text-[10px] font-mono-num px-2 py-0.5 rounded-full border ${
                      isDark
                        ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/30"
                        : "bg-zinc-100 text-zinc-700 border-zinc-300"
                    }`}
                  >
                    <span
                      className={`w-1.5 h-1.5 rounded-full ${
                        isDark ? "bg-emerald-400" : "bg-emerald-600"
                      }`}
                    />
                    API Online
                  </span>
                )}
                {apiOnline === false && (
                  <span
                    className={`inline-flex items-center gap-1.5 text-[10px] font-mono-num px-2 py-0.5 rounded-full border ${
                      isDark
                        ? "bg-amber-500/10 text-amber-400 border-amber-500/30"
                        : "bg-red-50 text-[#B91C1C] border-red-200"
                    }`}
                  >
                    <WifiOff className="w-3 h-3" />
                    Backend Desconectado (:8000)
                  </span>
                )}
              </div>
              <h1
                className={`text-lg sm:text-xl font-bold tracking-normal mt-0.5 leading-snug truncate ${
                  isDark ? "text-zinc-100" : "text-zinc-900"
                }`}
              >
                Motor de Predicción de Campeonatos F1{" "}
                <span
                  className={`font-normal text-sm sm:text-base ${
                    isDark ? "text-zinc-400" : "text-zinc-500"
                  }`}
                >
                  | Antes y Después de ML
                </span>
              </h1>
            </div>
          </div>

          {/* NAVEGACIÓN COMPACTA + BOTÓN DE TEMA AL LADO */}
          <div className="flex items-center gap-2 shrink-0 overflow-x-auto">
            <nav
              className={`flex items-center p-1 rounded-lg border ${
                isDark
                  ? "bg-zinc-900 border-zinc-800"
                  : "bg-zinc-100 border-zinc-200"
              }`}
            >
              <button
                onClick={() => setTabActiva("historico")}
                className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-semibold whitespace-nowrap transition cursor-pointer ${
                  tabActiva === "historico"
                    ? isDark
                      ? "bg-red-600 text-zinc-100"
                      : "bg-[#C8102E] text-white"
                    : isDark
                    ? "text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800/60"
                    : "text-zinc-600 hover:text-zinc-900 hover:bg-white/70"
                }`}
              >
                <Activity className="w-3.5 h-3.5" />
                Backtest (2021–2025)
              </button>
              <button
                onClick={() => setTabActiva("custom")}
                className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-semibold whitespace-nowrap transition cursor-pointer ${
                  tabActiva === "custom"
                    ? isDark
                      ? "bg-red-600 text-zinc-100"
                      : "bg-[#C8102E] text-white"
                    : isDark
                    ? "text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800/60"
                    : "text-zinc-600 hover:text-zinc-900 hover:bg-white/70"
                }`}
              >
                <Sliders className="w-3.5 h-3.5" />
                Simulador "¿Y si...?"
              </button>
              <button
                onClick={() => setTabActiva("metricas")}
                className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-semibold whitespace-nowrap transition cursor-pointer ${
                  tabActiva === "metricas"
                    ? isDark
                      ? "bg-red-600 text-zinc-100"
                      : "bg-[#C8102E] text-white"
                    : isDark
                    ? "text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800/60"
                    : "text-zinc-600 hover:text-zinc-900 hover:bg-white/70"
                }`}
              >
                <BarChart3 className="w-3.5 h-3.5" />
                Métricas
              </button>
            </nav>

            {/* BOTÓN ALTERNAR TEMA CLARO / OSCURO JUNTO A LA BARRA */}
            <button
              onClick={() => setIsDark(!isDark)}
              title={
                isDark
                  ? "Cambiar a versión clara (Blanco/Rojo)"
                  : "Cambiar a versión oscura (Pit Wall)"
              }
              className={`h-[34px] px-2.5 rounded-lg border flex items-center gap-1.5 text-xs font-semibold whitespace-nowrap shrink-0 transition cursor-pointer ${
                isDark
                  ? "bg-zinc-900 border-zinc-700 text-zinc-200 hover:bg-zinc-800"
                  : "bg-white border-zinc-300 text-zinc-800 hover:bg-zinc-100"
              }`}
            >
              {isDark ? (
                <>
                  <Sun className="w-3.5 h-3.5 text-amber-400" />
                  <span>Claro</span>
                </>
              ) : (
                <>
                  <Moon className="w-3.5 h-3.5 text-[#C8102E]" />
                  <span>Oscuro</span>
                </>
              )}
            </button>
          </div>
        </div>
      </header>

      {/* ALERTA SI EL BACKEND PYTHON ESTÁ REALMENTE APAGADO */}
      {apiOnline === false && (
        <div className="max-w-7xl w-full mx-auto px-4 sm:px-6 pt-6">
          <div
            className={`rounded-xl p-4 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 border ${
              isDark
                ? "bg-amber-950/30 border-amber-500/40"
                : "bg-white border-l-4 border-l-[#C8102E] border-zinc-200"
            }`}
          >
            <div className="flex items-start gap-3">
              <WifiOff
                className={`w-5 h-5 shrink-0 mt-0.5 ${
                  isDark ? "text-amber-400" : "text-[#C8102E]"
                }`}
              />
              <div>
                <h3
                  className={`text-sm font-bold ${
                    isDark ? "text-amber-300" : "text-zinc-900"
                  }`}
                >
                  No se detecta el servidor del motor ML en http://127.0.0.1:8000
                </h3>
                <p className={`text-xs mt-0.5 ${isDark ? "text-zinc-300" : "text-zinc-600"}`}>
                  Abre una terminal en la carpeta raíz del proyecto, activa tu entorno virtual (
                  <code
                    className={`px-1.5 py-0.5 rounded ${
                      isDark
                        ? "text-amber-300 bg-black/40"
                        : "text-[#B91C1C] bg-red-50 border border-red-200"
                    }`}
                  >
                    venv\Scripts\activate
                  </code>
                  ) y arranca la API con Uvicorn / Python antes de reintentar.
                </p>
              </div>
            </div>
            <button
              onClick={reintentarConexion}
              className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg font-semibold text-xs transition shrink-0 cursor-pointer ${
                isDark
                  ? "bg-amber-500 hover:bg-amber-400 text-zinc-950 font-bold"
                  : "bg-[#C8102E] hover:bg-[#A60D26] text-white"
              }`}
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Reintentar conexión
            </button>
          </div>
        </div>
      )}

      {/* CONTENIDO PRINCIPAL */}
      <main className="max-w-7xl w-full mx-auto px-4 sm:px-6 py-7 flex-1">
        {/* ===================================================================
            PESTAÑA 1: BACKTEST HISTÓRICO & EXPLORADOR DE PILOTOS
        =================================================================== */}
        {tabActiva === "historico" && (
          <div className="space-y-6">
            {/* BARRA DE CONTROLES */}
            <div className={`${cardBase} rounded-2xl p-5`}>
              <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-end">
                {/* 1. TEMPORADA */}
                <div className="md:col-span-4">
                  <label
                    className={`block text-[11px] font-bold uppercase tracking-wider mb-2 ${textMuted}`}
                  >
                    1. Temporada Evaluada
                  </label>
                  <div className="grid grid-cols-5 gap-1.5">
                    {[2021, 2022, 2023, 2024, 2025].map((y) => (
                      <button
                        key={y}
                        onClick={() => {
                          setAnio(y);
                          setPilotoFoco("TODOS");
                        }}
                        className={`h-10 rounded-lg font-mono-num text-sm font-bold border transition cursor-pointer ${
                          anio === y
                            ? isDark
                              ? "bg-red-600 border-red-500 text-zinc-100"
                              : "bg-[#C8102E] border-[#C8102E] text-white"
                            : isDark
                            ? "bg-zinc-900/90 border-zinc-800 text-zinc-400 hover:border-zinc-600 hover:text-zinc-200"
                            : "bg-zinc-50 border-zinc-200 text-zinc-700 hover:border-zinc-400 hover:bg-white"
                        }`}
                      >
                        {y}
                      </button>
                    ))}
                  </div>
                </div>

                {/* 2. CORTE DE CARRERA */}
                <div className="md:col-span-3">
                  <label
                    className={`block text-[11px] font-bold uppercase tracking-wider mb-2 truncate ${textMuted}`}
                  >
                    2. Corte de Carrera (Ronda {rondaSel})
                  </label>
                  <select
                    value={rondaSel}
                    onChange={(e) => setRondaSel(Number(e.target.value))}
                    disabled={rondasDisp.length === 0}
                    className={`w-full h-10 rounded-lg px-3 text-sm focus:outline-none disabled:opacity-50 ${inputBase}`}
                  >
                    {rondasDisp.length === 0 ? (
                      <option value="">Cargando rondas...</option>
                    ) : (
                      rondasDisp.map((r) => (
                        <option key={r.ronda} value={r.ronda}>
                          Ronda {r.ronda} — {r.gp_nombre}
                        </option>
                      ))
                    )}
                  </select>
                </div>

                {/* 3. ENFOQUE EN PILOTO */}
                <div className="md:col-span-3">
                  <label
                    className={`block text-[11px] font-bold uppercase tracking-wider mb-2 truncate ${textMuted}`}
                  >
                    3. Enfoque en Piloto
                  </label>
                  <select
                    value={pilotoFoco}
                    onChange={(e) => setPilotoFoco(e.target.value)}
                    className={`w-full h-10 rounded-lg px-3 text-sm focus:outline-none ${inputBase}`}
                  >
                    <option value="TODOS">
                      Ver Todos ({soloVivos ? "Matemáticamente Vivos" : "Parrilla Completa"})
                    </option>
                    {dataHistorica?.resultados?.map((p) => (
                      <option key={p.piloto_id} value={p.piloto_id}>
                        {p.piloto_nombre} ({p.constructor_nombre}) — {p.puntos_actuales} pts
                      </option>
                    ))}
                  </select>
                </div>

                {/* 4. FILTRO MOTOR DETERMINISTA */}
                <div className="md:col-span-2">
                  <label
                    className={`flex items-center justify-between h-10 rounded-lg px-3 cursor-pointer transition border ${
                      isDark
                        ? "bg-zinc-900/90 border-zinc-800 hover:border-zinc-700"
                        : "bg-zinc-50 border-zinc-200 hover:border-zinc-300"
                    }`}
                  >
                    <div className="leading-tight">
                      <span
                        className={`text-[11px] font-bold block ${
                          isDark ? "text-zinc-200" : "text-zinc-800"
                        }`}
                      >
                        Solo Vivos
                      </span>
                      <span className="text-[10px] text-zinc-500 block">
                        Filtro det.
                      </span>
                    </div>
                    <input
                      type="checkbox"
                      checked={soloVivos}
                      onChange={(e) => setSoloVivos(e.target.checked)}
                      className={`w-4 h-4 rounded cursor-pointer ${
                        isDark ? "accent-red-600" : "accent-[#C8102E]"
                      }`}
                    />
                  </label>
                </div>
              </div>
            </div>

            {/* TARJETAS KPI DEL CORTE */}
            {dataHistorica && (
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                <div className={`${cardBase} rounded-2xl p-4`}>
                  <div className="flex items-center justify-between">
                    <span className={`text-[11px] uppercase font-bold tracking-wider ${textMuted}`}>
                      Gran Premio de Corte
                    </span>
                    <Gauge className={`w-4 h-4 ${textMuted}`} />
                  </div>
                  <p className={`font-f1 text-xl font-bold mt-1.5 truncate ${textTitle}`}>
                    {dataHistorica.gp_nombre}
                  </p>
                  <span className={`text-xs font-mono-num mt-0.5 block ${textMuted}`}>
                    Ronda {dataHistorica.ronda} de {rondasDisp.length}
                  </span>
                </div>

                <div className={`${cardBase} rounded-2xl p-4`}>
                  <div className="flex items-center justify-between">
                    <span className={`text-[11px] uppercase font-bold tracking-wider ${textMuted}`}>
                      Calendario Restante
                    </span>
                    <TrendingUp
                      className={`w-4 h-4 ${isDark ? "text-emerald-400" : "text-zinc-400"}`}
                    />
                  </div>
                  <p className={`text-xl font-bold mt-1.5 font-mono-num ${textTitle}`}>
                    {dataHistorica.carreras_restantes} GPs + {dataHistorica.sprints_restantes} Sprints
                  </p>
                  <span
                    className={`text-xs font-mono-num mt-0.5 block ${
                      isDark ? "text-emerald-400" : "text-zinc-600"
                    }`}
                  >
                    Máximo en juego: {dataHistorica.puntos_maximos_en_juego} pts
                  </span>
                </div>

                <div className={`${cardBase} rounded-2xl p-4`}>
                  <div className="flex items-center justify-between">
                    <span className={`text-[11px] uppercase font-bold tracking-wider ${textMuted}`}>
                      Supervivencia Matemática
                    </span>
                    <Wifi className={`w-4 h-4 ${textMuted}`} />
                  </div>
                  <p className={`text-xl font-bold mt-1.5 font-mono-num ${textTitle}`}>
                    {dataHistorica.pilotos_vivos} de {dataHistorica.total_pilotos} pilotos
                  </p>
                  <span className={`text-xs mt-0.5 block ${textMuted}`}>
                    Filtro base motor determinista
                  </span>
                </div>

                <div
                  className={`rounded-2xl p-4 ${
                    isDark
                      ? "bg-gradient-to-br from-red-950/50 via-[#12151E] to-[#12151E] border border-red-500/40"
                      : "bg-white border-t-4 border-t-[#C8102E] border border-zinc-200"
                  }`}
                >
                  <span
                    className={`text-[11px] uppercase font-bold tracking-wider flex items-center gap-1.5 ${
                      isDark ? "text-red-400" : "text-[#B91C1C]"
                    }`}
                  >
                    <Trophy className="w-3.5 h-3.5" /> Favorito ML + Monte Carlo
                  </span>
                  <p className={`font-f1 text-xl font-bold mt-1.5 truncate ${textTitle}`}>
                    {dataHistorica.resultados[0]?.piloto_nombre}
                  </p>
                  <span
                    className={`text-xs font-mono-num font-bold mt-0.5 block ${
                      isDark ? "text-amber-400" : "text-[#B91C1C]"
                    }`}
                  >
                    {(dataHistorica.resultados[0]?.prob_campeon_mc * 100).toFixed(2)}% prob. de título
                  </span>
                </div>
              </div>
            )}

            {/* TARJETA DESTACADA SI SE SELECCIONA UN PILOTO ESPECÍFICO */}
            {detallePilotoSeleccionado && (
              <div
                className={`rounded-2xl p-6 ${
                  isDark
                    ? "bg-gradient-to-r from-red-950/40 via-[#12151E] to-[#12151E] border border-red-500/40"
                    : "bg-white border-l-4 border-l-[#C8102E] border border-zinc-200"
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-4 mb-5">
                  <div>
                    <span
                      className={`text-[11px] uppercase font-bold tracking-widest px-2.5 py-1 rounded-md text-white ${
                        isDark ? "bg-red-600" : "bg-[#C8102E]"
                      }`}
                    >
                      Diagnóstico Individual de Telemetría
                    </span>
                    <h2 className={`font-f1 text-2xl sm:text-3xl font-bold mt-2 ${textTitle}`}>
                      {detallePilotoSeleccionado.piloto_nombre}{" "}
                      <span className={`font-normal text-lg ${textMuted}`}>
                        ({detallePilotoSeleccionado.constructor_nombre})
                      </span>
                    </h2>
                  </div>
                  <div
                    className={`rounded-xl px-5 py-3 text-right border ${
                      isDark ? "bg-black/40 border-zinc-800" : "bg-zinc-50 border-zinc-200"
                    }`}
                  >
                    <span className={`text-[11px] uppercase tracking-wider block ${textMuted}`}>
                      Probabilidad Real de Campeonato
                    </span>
                    <span
                      className={`text-3xl sm:text-4xl font-extrabold font-mono-num ${
                        isDark ? "text-emerald-400" : "text-[#C8102E]"
                      }`}
                    >
                      {(detallePilotoSeleccionado.prob_campeon_mc * 100).toFixed(2)}%
                    </span>
                  </div>
                </div>

                <div
                  className={`grid grid-cols-1 md:grid-cols-2 gap-4 pt-4 border-t ${
                    isDark ? "border-zinc-800/80" : "border-zinc-200"
                  }`}
                >
                  <div
                    className={`rounded-xl p-4 border ${
                      isDark ? "bg-zinc-900/90 border-zinc-800" : "bg-zinc-50 border-zinc-200"
                    }`}
                  >
                    <span
                      className={`text-xs font-bold uppercase block mb-1.5 ${
                        isDark ? "text-amber-400" : "text-zinc-700"
                      }`}
                    >
                      ANTES: Salida Motor Determinista (¿Qué necesita pasar?)
                    </span>
                    <p
                      className={`text-sm font-mono-num leading-relaxed ${
                        isDark ? "text-zinc-200" : "text-zinc-800"
                      }`}
                    >
                      {detallePilotoSeleccionado.condicion_determinista}
                    </p>
                    <p
                      className={`text-xs mt-3 pt-2 border-t ${
                        isDark ? "text-zinc-400 border-zinc-800/80" : "text-zinc-500 border-zinc-200"
                      }`}
                    >
                      Puntos actuales: <b className={textTitle}>{detallePilotoSeleccionado.puntos_actuales}</b> | Techo:{" "}
                      <b className={textTitle}>{detallePilotoSeleccionado.techo_maximo} pts</b> | Peso equiprobable:{" "}
                      <b className={isDark ? "text-amber-300" : textTitle}>
                        {(detallePilotoSeleccionado.prob_baseline_determinista * 100).toFixed(1)}%
                      </b>
                    </p>
                  </div>

                  <div
                    className={`rounded-xl p-4 border ${
                      isDark
                        ? "bg-zinc-900/90 border-zinc-800"
                        : "bg-red-50/40 border-red-200"
                    }`}
                  >
                    <span
                      className={`text-xs font-bold uppercase block mb-1.5 ${
                        isDark ? "text-emerald-400" : "text-[#B91C1C]"
                      }`}
                    >
                      DESPUÉS: LightGBM + Plackett-Luce + Monte Carlo
                    </span>
                    <p className={`text-sm ${isDark ? "text-zinc-200" : "text-zinc-800"}`}>
                      Puntos finales proyectados:{" "}
                      <span className={`font-mono-num font-bold text-base ${textTitle}`}>
                        {detallePilotoSeleccionado.pts_esperados_mc.toFixed(1)} pts
                      </span>{" "}
                      <span className={`text-xs font-mono-num block sm:inline ${textMuted}`}>
                        (Banda P10–P90: {detallePilotoSeleccionado.pts_p10_mc.toFixed(0)} a{" "}
                        {detallePilotoSeleccionado.pts_p90_mc.toFixed(0)} pts)
                      </span>
                    </p>
                    <p
                      className={`text-xs mt-3 pt-2 border-t ${
                        isDark
                          ? "text-zinc-400 border-zinc-800/80"
                          : "text-zinc-600 border-red-200/70"
                      }`}
                    >
                      Ponderado por forma reciente, potencia del constructor, historial de circuitos restantes y tasa de DNF.
                    </p>
                  </div>
                </div>
              </div>
            )}

            {/* TABLA COMPARATIVA ANTES VS DESPUÉS */}
            <div className={`${cardBase} rounded-2xl overflow-hidden`}>
              <div
                className={`px-6 py-4 border-b flex flex-wrap items-center justify-between gap-2 ${
                  isDark ? "border-zinc-800" : "border-zinc-200"
                }`}
              >
                <div>
                  <h3 className={`font-f1 font-bold text-lg ${textTitle}`}>
                    Tabla Comparativa: Motor Determinista vs. Motor Probabilístico ML + Monte Carlo
                  </h3>
                  <p className={`text-xs ${textMuted}`}>
                    Condiciones mínimas exactas frente a la probabilidad real simulada en 5,000 temporadas.
                  </p>
                </div>
                {cargandoHist && (
                  <span
                    className={`inline-flex items-center gap-2 text-xs px-3 py-1 rounded-full font-semibold border ${
                      isDark
                        ? "text-red-400 bg-red-500/10 border-red-500/30 animate-pulse"
                        : "text-[#B91C1C] bg-red-50 border-red-200"
                    }`}
                  >
                    <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                    Simulando 5,000 temporadas...
                  </span>
                )}
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className={`text-[11px] uppercase tracking-wider ${tableHeaderBg}`}>
                      <th className="py-3.5 px-4 w-14">Pos</th>
                      <th className="py-3.5 px-4">Piloto / Constructor</th>
                      <th className="py-3.5 px-4 text-right">Pts Actuales</th>
                      <th className="py-3.5 px-4 text-right">Techo Máx</th>
                      <th className="py-3.5 px-4">Condición Mínima (Determinista)</th>
                      <th className="py-3.5 px-4 text-right">Proyección (P10–P90)</th>
                      <th className="py-3.5 px-4 text-right">Base Det.</th>
                      <th className="py-3.5 px-4 w-56">Probabilidad Campeón (ML+MC)</th>
                    </tr>
                  </thead>
                  <tbody className={`divide-y text-sm ${tableDivider}`}>
                    {resultadosFiltrados.length === 0 ? (
                      <tr>
                        <td colSpan={8} className={`py-12 px-6 text-center ${textMuted}`}>
                          {cargandoHist
                            ? "Calculando simulaciones de Monte Carlo..."
                            : "No hay datos disponibles para mostrar. Verifica que el backend esté activo."}
                        </td>
                      </tr>
                    ) : (
                      resultadosFiltrados.map((r, idx) => {
                        const probPct = (r.prob_campeon_mc * 100).toFixed(2);
                        const detPct = (r.prob_baseline_determinista * 100).toFixed(1);
                        const estilo = ESTILO_EQUIPO(r.constructor_nombre, isDark);

                        const leftP10 = Math.min(100, (r.pts_p10_mc / maxTechoTabla) * 100);
                        const widthP90 = Math.max(
                          4,
                          ((r.pts_p90_mc - r.pts_p10_mc) / maxTechoTabla) * 100
                        );

                        return (
                          <tr key={r.piloto_id} className={`${rowHover} transition`}>
                            <td className={`py-3.5 px-4 font-mono-num font-bold ${textMuted}`}>
                              #{idx + 1}
                            </td>
                            <td className="py-3.5 px-4">
                              <div className="flex items-center gap-3">
                                <span
                                  className={`text-[11px] font-mono-num font-bold px-2 py-0.5 rounded border ${estilo.badge}`}
                                >
                                  {r.piloto_codigo}
                                </span>
                                <div>
                                  <div className={`font-bold flex items-center gap-1.5 ${textTitle}`}>
                                    {r.piloto_nombre}
                                    {r.matematicamente_vivo ? (
                                      <CheckCircle2
                                        className={`w-3.5 h-3.5 shrink-0 ${
                                          isDark ? "text-emerald-400" : "text-emerald-600"
                                        }`}
                                        title="Matemáticamente vivo"
                                      />
                                    ) : (
                                      <XCircle
                                        className={`w-3.5 h-3.5 shrink-0 ${
                                          isDark ? "text-zinc-600" : "text-zinc-400"
                                        }`}
                                        title="Eliminado matemáticamente"
                                      />
                                    )}
                                  </div>
                                  <div className={`text-xs ${textMuted}`}>
                                    {r.constructor_nombre}
                                  </div>
                                </div>
                              </div>
                            </td>
                            <td className={`py-3.5 px-4 text-right font-mono-num font-bold ${textTitle}`}>
                              {r.puntos_actuales.toFixed(1)}
                            </td>
                            <td className={`py-3.5 px-4 text-right font-mono-num ${textMuted}`}>
                              {r.techo_maximo.toFixed(1)}
                            </td>
                            <td
                              className={`py-3.5 px-4 text-xs max-w-xs leading-snug ${
                                isDark ? "text-zinc-300" : "text-zinc-700"
                              }`}
                            >
                              {r.condicion_determinista}
                            </td>
                            <td className="py-3.5 px-4 text-right font-mono-num">
                              <div className={`font-semibold ${textTitle}`}>
                                {r.pts_esperados_mc.toFixed(1)}{" "}
                                <span className={`text-xs font-normal ${textMuted}`}>
                                  ({r.pts_p10_mc.toFixed(0)}–{r.pts_p90_mc.toFixed(0)})
                                </span>
                              </div>
                              <div
                                className={`w-28 h-1.5 rounded-full ml-auto mt-1.5 relative overflow-hidden ${
                                  isDark ? "bg-zinc-800" : "bg-zinc-200"
                                }`}
                              >
                                <div
                                  className={`h-full rounded-full ${estilo.bar}`}
                                  style={{
                                    marginLeft: `${leftP10}%`,
                                    width: `${widthP90}%`,
                                  }}
                                />
                              </div>
                            </td>
                            <td className={`py-3.5 px-4 text-right font-mono-num ${textMuted}`}>
                              {detPct}%
                            </td>
                            <td className="py-3.5 px-4">
                              <div className="flex items-center gap-2.5">
                                <div
                                  className={`flex-1 h-2.5 rounded-full overflow-hidden ${
                                    isDark ? "bg-zinc-800/90" : "bg-zinc-200"
                                  }`}
                                >
                                  <div
                                    className={`h-full rounded-full transition-all duration-500 ${
                                      isDark
                                        ? "bg-gradient-to-r from-red-600 to-amber-400"
                                        : "bg-[#C8102E]"
                                    }`}
                                    style={{
                                      width: `${Math.min(100, Math.max(Number(probPct), 1.5))}%`,
                                    }}
                                  />
                                </div>
                                <span className={`font-mono-num font-bold w-16 text-right ${textTitle}`}>
                                  {probPct}%
                                </span>
                              </div>
                            </td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* ===================================================================
            PESTAÑA 2: SIMULADOR TEMPORADA ACTUAL / LABORATORIO "¿Y SI...?"
        =================================================================== */}
        {tabActiva === "custom" && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* COLUMNA IZQUIERDA: EDITOR DE PARRILLA Y PARÁMETROS */}
            <div className="lg:col-span-7 space-y-6">
              <div className={`${cardBase} rounded-2xl p-5`}>
                <div className="flex flex-wrap items-start justify-between gap-3 mb-4">
                  <div>
                    <h2 className={`font-f1 text-lg font-bold flex items-center gap-2 ${textTitle}`}>
                      <Flame className={`w-5 h-5 ${isDark ? "text-red-500" : "text-[#C8102E]"}`} />
                      Configurar Escenario "¿Y si...?" en Vivo
                    </h2>
                    <p className={`text-xs mt-0.5 ${textMuted}`}>
                      Ajusta puntos, ritmo reciente (1–20), parrilla media o tasa DNF y ejecuta el modelo LightGBM + Plackett-Luce.
                    </p>
                  </div>
                  <button
                    onClick={() => setPilotosCustom(PILOTOS_PRESET_ACTUAL)}
                    className={`text-xs flex items-center gap-1.5 px-3 py-1.5 rounded-lg border transition cursor-pointer ${
                      isDark
                        ? "text-zinc-300 hover:text-zinc-100 bg-zinc-900 hover:bg-zinc-800 border-zinc-700"
                        : "text-zinc-700 hover:text-zinc-900 bg-zinc-100 hover:bg-zinc-200 border-zinc-300"
                    }`}
                  >
                    <RotateCcw className="w-3.5 h-3.5" /> Resetear
                  </button>
                </div>

                {/* CONTROLES DE CALENDARIO */}
                <div
                  className={`grid grid-cols-1 sm:grid-cols-3 gap-3 mb-5 p-4 rounded-xl border ${
                    isDark ? "bg-zinc-900/80 border-zinc-800" : "bg-zinc-50 border-zinc-200"
                  }`}
                >
                  <div>
                    <label
                      className={`block text-[11px] uppercase font-bold ${
                        isDark ? "text-zinc-400" : "text-zinc-600"
                      }`}
                    >
                      Carreras Restantes (25 pts)
                    </label>
                    <input
                      type="number"
                      min="1"
                      max="24"
                      value={carrerasRest}
                      onChange={(e) => setCarrerasRest(e.target.value)}
                      className={`mt-1.5 w-full rounded-lg px-3 py-2 font-mono-num text-sm focus:outline-none ${
                        isDark
                          ? "bg-zinc-950 border border-zinc-700 text-zinc-100 focus:border-red-500"
                          : "bg-white border border-zinc-300 text-zinc-900 focus:border-[#C8102E]"
                      }`}
                    />
                  </div>
                  <div>
                    <label
                      className={`block text-[11px] uppercase font-bold ${
                        isDark ? "text-zinc-400" : "text-zinc-600"
                      }`}
                    >
                      Sprints Restantes (8 pts)
                    </label>
                    <input
                      type="number"
                      min="0"
                      max="6"
                      value={sprintsRest}
                      onChange={(e) => setSprintsRest(e.target.value)}
                      className={`mt-1.5 w-full rounded-lg px-3 py-2 font-mono-num text-sm focus:outline-none ${
                        isDark
                          ? "bg-zinc-950 border border-zinc-700 text-zinc-100 focus:border-red-500"
                          : "bg-white border border-zinc-300 text-zinc-900 focus:border-[#C8102E]"
                      }`}
                    />
                  </div>
                  <div className="flex flex-col justify-end">
                    <button
                      onClick={ejecutarSimulacionCustom}
                      disabled={cargandoCustom}
                      className={`w-full h-[38px] font-bold px-4 rounded-lg text-sm flex items-center justify-center gap-2 transition cursor-pointer disabled:opacity-60 ${
                        isDark
                          ? "bg-red-600 hover:bg-red-500 text-zinc-100"
                          : "bg-[#C8102E] hover:bg-[#A60D26] text-white"
                      }`}
                    >
                      <Play className="w-4 h-4 fill-current" />
                      {cargandoCustom ? "Simulando..." : "Simular Monte Carlo"}
                    </button>
                  </div>
                </div>

                {/* TABLA EDITABLE DE PILOTOS */}
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead>
                      <tr className={`uppercase text-[11px] ${tableHeaderBg}`}>
                        <th className="py-2.5 px-2">Piloto</th>
                        <th className="py-2.5 px-2">Equipo</th>
                        <th className="py-2.5 px-2">Puntos</th>
                        <th
                          className="py-2.5 px-2"
                          title="Posición media en las últimas 5 carreras (1.0 = Gana todo, 10.0 = Mitad de tabla)"
                        >
                          Ritmo (1-20)
                        </th>
                        <th className="py-2.5 px-2">Parrilla</th>
                        <th className="py-2.5 px-2">Tasa DNF</th>
                        <th className="py-2.5 px-1"></th>
                      </tr>
                    </thead>
                    <tbody className={`divide-y ${tableDivider}`}>
                      {pilotosCustom.map((p, i) => (
                        <tr key={p.piloto_id} className={rowHover}>
                          <td className={`py-2 px-2 font-semibold ${textTitle}`}>
                            {p.piloto_nombre}
                          </td>
                          <td className={`py-2 px-2 ${textMuted}`}>
                            {p.constructor_nombre}
                          </td>
                          <td className="py-2 px-2">
                            <input
                              type="number"
                              step="0.5"
                              value={p.puntos_actuales}
                              onChange={(e) =>
                                actualizarPilotoCustom(i, "puntos_actuales", e.target.value)
                              }
                              className={`w-20 rounded px-2 py-1 font-mono-num focus:outline-none ${
                                isDark
                                  ? "bg-zinc-900 border border-zinc-700 text-zinc-100 focus:border-red-500"
                                  : "bg-white border border-zinc-300 text-zinc-900 focus:border-[#C8102E]"
                              }`}
                            />
                          </td>
                          <td className="py-2 px-2">
                            <input
                              type="number"
                              step="0.2"
                              min="1"
                              max="20"
                              value={p.ritmo_posicion_media}
                              onChange={(e) =>
                                actualizarPilotoCustom(i, "ritmo_posicion_media", e.target.value)
                              }
                              className={`w-16 rounded px-2 py-1 font-mono-num focus:outline-none ${
                                isDark
                                  ? "bg-zinc-900 border border-zinc-700 text-emerald-400 focus:border-red-500"
                                  : "bg-white border border-zinc-300 text-zinc-900 focus:border-[#C8102E]"
                              }`}
                            />
                          </td>
                          <td className="py-2 px-2">
                            <input
                              type="number"
                              step="0.2"
                              min="1"
                              max="20"
                              value={p.parrilla_media}
                              onChange={(e) =>
                                actualizarPilotoCustom(i, "parrilla_media", e.target.value)
                              }
                              className={`w-16 rounded px-2 py-1 font-mono-num focus:outline-none ${
                                isDark
                                  ? "bg-zinc-900 border border-zinc-700 text-zinc-200 focus:border-red-500"
                                  : "bg-white border border-zinc-300 text-zinc-700 focus:border-[#C8102E]"
                              }`}
                            />
                          </td>
                          <td className="py-2 px-2">
                            <input
                              type="number"
                              step="0.01"
                              min="0"
                              max="0.5"
                              value={p.tasa_dnf}
                              onChange={(e) =>
                                actualizarPilotoCustom(i, "tasa_dnf", e.target.value)
                              }
                              className={`w-16 rounded px-2 py-1 font-mono-num focus:outline-none ${
                                isDark
                                  ? "bg-zinc-900 border border-zinc-700 text-amber-400 focus:border-red-500"
                                  : "bg-white border border-zinc-300 text-[#B91C1C] focus:border-[#C8102E]"
                              }`}
                            />
                          </td>
                          <td className="py-2 px-1 text-right">
                            <button
                              onClick={() =>
                                setPilotosCustom(pilotosCustom.filter((_, idx) => idx !== i))
                              }
                              className={`p-1 transition cursor-pointer ${
                                isDark
                                  ? "text-zinc-500 hover:text-red-400"
                                  : "text-zinc-400 hover:text-[#C8102E]"
                              }`}
                            >
                              <Trash2 className="w-4 h-4" />
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {/* AGREGAR NUEVO PILOTO A LA SIMULACIÓN */}
                <form
                  onSubmit={agregarPilotoCustom}
                  className={`mt-4 pt-4 border-t grid grid-cols-2 sm:grid-cols-6 gap-2 items-end ${
                    isDark ? "border-zinc-800" : "border-zinc-200"
                  }`}
                >
                  <input
                    type="text"
                    placeholder="Nombre Piloto"
                    value={nuevoPiloto.piloto_nombre}
                    onChange={(e) =>
                      setNuevoPiloto({ ...nuevoPiloto, piloto_nombre: e.target.value })
                    }
                    className={`col-span-2 rounded-lg px-2.5 py-1.5 text-xs focus:outline-none ${inputBase}`}
                  />
                  <input
                    type="text"
                    placeholder="Equipo (ej. Ferrari)"
                    value={nuevoPiloto.constructor_nombre}
                    onChange={(e) =>
                      setNuevoPiloto({ ...nuevoPiloto, constructor_nombre: e.target.value })
                    }
                    className={`rounded-lg px-2.5 py-1.5 text-xs focus:outline-none ${inputBase}`}
                  />
                  <input
                    type="number"
                    placeholder="Puntos"
                    value={nuevoPiloto.puntos_actuales}
                    onChange={(e) =>
                      setNuevoPiloto({
                        ...nuevoPiloto,
                        puntos_actuales: Number(e.target.value),
                      })
                    }
                    className={`rounded-lg px-2.5 py-1.5 text-xs font-mono-num focus:outline-none ${inputBase}`}
                  />
                  <input
                    type="number"
                    step="0.5"
                    placeholder="Ritmo (1-20)"
                    value={nuevoPiloto.ritmo_posicion_media}
                    onChange={(e) =>
                      setNuevoPiloto({
                        ...nuevoPiloto,
                        ritmo_posicion_media: Number(e.target.value),
                      })
                    }
                    className={`rounded-lg px-2.5 py-1.5 text-xs font-mono-num focus:outline-none ${inputBase}`}
                  />
                  <button
                    type="submit"
                    className={`text-xs font-semibold py-1.5 px-3 rounded-lg flex items-center justify-center gap-1 transition cursor-pointer ${
                      isDark
                        ? "bg-zinc-800 hover:bg-zinc-700 text-zinc-100 border border-zinc-700"
                        : "bg-zinc-900 hover:bg-zinc-800 text-white"
                    }`}
                  >
                    <Plus className="w-3.5 h-3.5" /> Añadir
                  </button>
                </form>
              </div>
            </div>

            {/* COLUMNA DERECHA: RESULTADOS EN VIVO */}
            <div className="lg:col-span-5 space-y-4">
              <div className={`${cardBase} rounded-2xl p-5`}>
                <div className="flex items-center justify-between mb-3">
                  <div>
                    <span
                      className={`text-[11px] font-bold uppercase tracking-wider ${
                        isDark ? "text-red-400" : "text-[#B91C1C]"
                      }`}
                    >
                      Motor Plackett-Luce + Monte Carlo
                    </span>
                    <h3 className={`font-f1 text-xl font-bold ${textTitle}`}>
                      Probabilidades de Campeonato
                    </h3>
                  </div>
                  <label
                    className={`flex items-center gap-2 text-xs cursor-pointer px-3 py-1.5 rounded-lg border ${
                      isDark
                        ? "text-zinc-300 bg-zinc-900 border-zinc-800"
                        : "text-zinc-700 bg-zinc-100 border-zinc-200"
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={soloVivosCustom}
                      onChange={(e) => setSoloVivosCustom(e.target.checked)}
                      className={isDark ? "accent-red-600" : "accent-[#C8102E]"}
                    />
                    Solo vivos ({resCustom?.pilotos_vivos || 0})
                  </label>
                </div>

                {resCustom && (
                  <div className="space-y-3 mt-4">
                    {resCustom.resultados
                      .filter((r) => (soloVivosCustom ? r.matematicamente_vivo : true))
                      .map((r) => {
                        const prob = (r.prob_campeon_mc * 100).toFixed(2);
                        const probWinGP = (r.prob_victoria_gp_pl * 100).toFixed(1);
                        const estilo = ESTILO_EQUIPO(r.constructor_nombre, isDark);
                        return (
                          <div
                            key={r.piloto_id}
                            className={`p-4 rounded-xl border transition ${
                              r.matematicamente_vivo
                                ? isDark
                                  ? "bg-zinc-900/90 border-zinc-800 hover:border-zinc-700"
                                  : "bg-zinc-50 border-zinc-200 hover:border-zinc-300"
                                : isDark
                                ? "bg-zinc-950/60 border-zinc-900 opacity-55"
                                : "bg-zinc-100/60 border-zinc-200 opacity-55"
                            }`}
                          >
                            <div className="flex items-center justify-between">
                              <div className="flex items-center gap-2">
                                <span
                                  className={`text-xs font-mono-num font-bold px-2 py-0.5 rounded border ${estilo.badge}`}
                                >
                                  {r.piloto_codigo}
                                </span>
                                <span className={`font-bold ${textTitle}`}>
                                  {r.piloto_nombre}
                                </span>
                                {!r.matematicamente_vivo && (
                                  <span
                                    className={`text-[10px] px-2 py-0.5 rounded ${
                                      isDark
                                        ? "bg-zinc-800 text-zinc-400"
                                        : "bg-zinc-200 text-zinc-600"
                                    }`}
                                  >
                                    ELIMINADO
                                  </span>
                                )}
                              </div>
                              <span
                                className={`text-xl font-extrabold font-mono-num ${
                                  isDark ? "text-emerald-400" : "text-[#C8102E]"
                                }`}
                              >
                                {prob}%
                              </span>
                            </div>

                            <div
                              className={`w-full h-2 rounded-full overflow-hidden my-2.5 ${
                                isDark ? "bg-zinc-800" : "bg-zinc-200"
                              }`}
                            >
                              <div
                                className={`h-full transition-all duration-500 ${
                                  isDark
                                    ? "bg-gradient-to-r from-red-600 to-emerald-400"
                                    : "bg-[#C8102E]"
                                }`}
                                style={{ width: `${Math.min(100, Number(prob))}%` }}
                              />
                            </div>

                            <div className={`grid grid-cols-3 gap-2 text-[11px] font-mono-num ${textMuted}`}>
                              <div>
                                Actual: <b className={textTitle}>{r.puntos_actuales} pts</b>
                              </div>
                              <div>
                                Esp. Final:{" "}
                                <b className={textTitle}>
                                  {r.pts_esperados_mc.toFixed(0)} pts
                                </b>
                              </div>
                              <div>
                                Win/GP:{" "}
                                <b className={isDark ? "text-amber-400" : "text-[#B91C1C]"}>
                                  {probWinGP}%
                                </b>
                              </div>
                            </div>

                            <div
                              className={`mt-2 pt-2 border-t text-[11px] ${
                                isDark
                                  ? "border-zinc-800/80 text-zinc-300"
                                  : "border-zinc-200 text-zinc-700"
                              }`}
                            >
                              <span className="text-zinc-500 font-semibold">
                                Determinista:{" "}
                              </span>
                              {r.condicion_determinista}
                            </div>
                          </div>
                        );
                      })}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* ===================================================================
            PESTAÑA 3: MÉTRICAS DE VALIDACIÓN (SECCIÓN 6 DEL DOCUMENTO)
        =================================================================== */}
        {tabActiva === "metricas" && (
          <div className="space-y-6">
            {!metricasInforme ? (
              <div className={`${cardBase} rounded-2xl p-10 text-center text-sm ${textMuted}`}>
                Cargando métricas de validación y calibración del modelo...
              </div>
            ) : (
              <>
                {/* GRÁFICAS COMPARATIVAS */}
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  <div className={`${cardBase} rounded-2xl p-6`}>
                    <div className="flex items-center gap-2 mb-1">
                      <Award className={`w-5 h-5 ${isDark ? "text-emerald-400" : "text-[#C8102E]"}`} />
                      <h3 className={`font-f1 text-lg font-bold ${textTitle}`}>
                        Comparativa Visual: Brier multiclase (Menor = Mejor Calibración)
                      </h3>
                    </div>
                    <p className={`text-xs mb-5 ${textMuted}`}>
                      Error cuadrático medio sobre el vector completo de probabilidades de título (2021–2025).
                    </p>
                    <div className="space-y-4">
                      {metricasInforme.campeonato_global.map((m) => {
                        const maxBrier = Math.max(
                          ...metricasInforme.campeonato_global.map((x) => x.Brier_Score),
                          0.01
                        );
                        const pct = (m.Brier_Score / maxBrier) * 100;
                        const esPropuesto = m.Modelo.includes("4.");
                        return (
                          <div key={m.Modelo}>
                            <div className="flex justify-between text-xs mb-1">
                              <span
                                className={
                                  esPropuesto
                                    ? isDark
                                      ? "font-bold text-emerald-400"
                                      : "font-bold text-[#B91C1C]"
                                    : isDark
                                    ? "text-zinc-300"
                                    : "text-zinc-700"
                                }
                              >
                                {m.Modelo}
                              </span>
                              <span className={`font-mono-num font-bold ${textTitle}`}>
                                {m.Brier_Score.toFixed(4)}
                              </span>
                            </div>
                            <div
                              className={`w-full h-3 rounded-full overflow-hidden border ${
                                isDark ? "bg-zinc-900 border-zinc-800" : "bg-zinc-100 border-zinc-200"
                              }`}
                            >
                              <div
                                className={`h-full rounded-full ${
                                  esPropuesto
                                    ? isDark
                                      ? "bg-gradient-to-r from-emerald-600 to-emerald-400"
                                      : "bg-[#C8102E]"
                                    : isDark
                                    ? "bg-zinc-600"
                                    : "bg-zinc-400"
                                }`}
                                style={{ width: `${pct}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  <div className={`${cardBase} rounded-2xl p-6`}>
                    <div className="flex items-center gap-2 mb-1">
                      <Trophy className={`w-5 h-5 ${isDark ? "text-amber-400" : "text-[#C8102E]"}`} />
                      <h3 className={`font-f1 text-lg font-bold ${textTitle}`}>
                        Top-1 Accuracy por Gran Premio (Ganador de Carrera)
                      </h3>
                    </div>
                    <p className={`text-xs mb-5 ${textMuted}`}>
                      Porcentaje de acierto exacto del ganador en 114 Grandes Premios evaluados.
                    </p>
                    <div className="space-y-4">
                      {metricasInforme.ranking_macro.map((m) => {
                        const esPropuesto = m.Modelo.includes("6.");
                        return (
                          <div key={m.Modelo}>
                            <div className="flex justify-between text-xs mb-1">
                              <span
                                className={
                                  esPropuesto
                                    ? isDark
                                      ? "font-bold text-red-400"
                                      : "font-bold text-[#B91C1C]"
                                    : isDark
                                    ? "text-zinc-300"
                                    : "text-zinc-700"
                                }
                              >
                                {m.Modelo}
                              </span>
                              <span className={`font-mono-num font-bold ${textTitle}`}>
                                {m.Top1_Acc.toFixed(2)}%
                              </span>
                            </div>
                            <div
                              className={`w-full h-3 rounded-full overflow-hidden border ${
                                isDark ? "bg-zinc-900 border-zinc-800" : "bg-zinc-100 border-zinc-200"
                              }`}
                            >
                              <div
                                className={`h-full rounded-full ${
                                  esPropuesto
                                    ? isDark
                                      ? "bg-gradient-to-r from-red-600 to-amber-400"
                                      : "bg-[#C8102E]"
                                    : isDark
                                    ? "bg-zinc-600"
                                    : "bg-zinc-400"
                                }`}
                                style={{ width: `${Math.min(100, m.Top1_Acc)}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>

                {/* TABLA 1 */}
                <div className={`${cardBase} rounded-2xl p-6`}>
                  <h2 className={`font-f1 text-lg font-bold mb-1 ${textTitle}`}>
                    1. Evaluación Learning to Rank por Carrera (114 Grandes Premios, 2021–2025)
                  </h2>
                  <p className={`text-xs mb-4 ${textMuted}`}>
                    Comparativa entre Heurísticas, Clasificador Base (LGBMClassifier) y el modelo propuesto LightGBM LambdaRank.
                  </p>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left border-collapse text-sm">
                      <thead>
                        <tr className={`text-xs uppercase ${tableHeaderBg}`}>
                          <th className="py-3 px-4">Modelo Evaluado</th>
                          <th className="py-3 px-4 text-right">NDCG@10</th>
                          <th className="py-3 px-4 text-right">NDCG@20</th>
                          <th className="py-3 px-4 text-right">Correlación Spearman</th>
                          <th className="py-3 px-4 text-right">Top-1 Accuracy (Ganador GP)</th>
                        </tr>
                      </thead>
                      <tbody className={`divide-y font-mono-num ${tableDivider}`}>
                        {metricasInforme.ranking_macro.map((m) => (
                          <tr
                            key={m.Modelo}
                            className={
                              m.Modelo.includes("6.")
                                ? isDark
                                  ? "bg-red-600/10 font-bold text-zinc-100"
                                  : "bg-red-50/70 font-bold text-zinc-900"
                                : isDark
                                ? "text-zinc-300"
                                : "text-zinc-700"
                            }
                          >
                            <td className="py-3 px-4 font-sans">{m.Modelo}</td>
                            <td className="py-3 px-4 text-right">{m["NDCG@10"].toFixed(4)}</td>
                            <td className="py-3 px-4 text-right">{m["NDCG@20"].toFixed(4)}</td>
                            <td className="py-3 px-4 text-right">{m.Spearman_rho.toFixed(4)}</td>
                            <td
                              className={`py-3 px-4 text-right font-bold ${
                                isDark ? "text-emerald-400" : "text-[#B91C1C]"
                              }`}
                            >
                              {m.Top1_Acc.toFixed(2)}%
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* TABLA 2 */}
                <div className={`${cardBase} rounded-2xl p-6`}>
                  <h2 className={`font-f1 text-lg font-bold mb-1 ${textTitle}`}>
                    2. Calibración de Probabilidad de Campeonato (Brier multiclase y -log P(campeón) Global 2021–2025)
                  </h2>
                  <p className={`text-xs mb-4 ${textMuted}`}>
                    Un menor Brier multiclase (error cuadrático sobre el vector completo de pilotos) y un menor -log P(campeón) (sorpresa logarítmica sobre el ganador real) comprueban matemáticamente la mejora frente al motor determinista actual y al baseline del líder en puntos.
                  </p>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left border-collapse text-sm">
                      <thead>
                        <tr className={`text-xs uppercase ${tableHeaderBg}`}>
                          <th className="py-3 px-4">Enfoque de Predicción</th>
                          <th className="py-3 px-4 text-right">Brier multiclase (↓)</th>
                          <th className="py-3 px-4 text-right">-log P(campeón) (↓)</th>
                          <th className="py-3 px-4 text-right">Prob. Media Asignada al Campeón Real</th>
                        </tr>
                      </thead>
                      <tbody className={`divide-y font-mono-num ${tableDivider}`}>
                        {metricasInforme.campeonato_global.map((m) => (
                          <tr
                            key={m.Modelo}
                            className={
                              m.Modelo.includes("4.")
                                ? isDark
                                  ? "bg-emerald-500/10 font-bold text-zinc-100"
                                  : "bg-red-50/70 font-bold text-zinc-900"
                                : isDark
                                ? "text-zinc-300"
                                : "text-zinc-700"
                            }
                          >
                            <td className="py-3 px-4 font-sans">{m.Modelo}</td>
                            <td
                              className={`py-3 px-4 text-right font-bold ${
                                isDark ? "text-amber-400" : "text-[#B91C1C]"
                              }`}
                            >
                              {m.Brier_Score.toFixed(4)}
                            </td>
                            <td
                              className={`py-3 px-4 text-right font-bold ${
                                isDark ? "text-emerald-400" : "text-zinc-900"
                              }`}
                            >
                              {m.Log_Loss.toFixed(4)}
                            </td>
                            <td className="py-3 px-4 text-right">
                              {m.Prob_Media_Campeon.toFixed(2)}%
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            )}
          </div>
        )}
      </main>
    </div>
  );
}