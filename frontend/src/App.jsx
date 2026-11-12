// frontend/src/App.jsx
import React, { useState, useEffect } from "react";
import {
  Trophy,
  Activity,
  Cpu,
  Sliders,
  Flame,
  CheckCircle2,
  XCircle,
  Play,
  Plus,
  Trash2,
  BarChart3,
  ShieldAlert,
  Sparkles,
  RotateCcw,
} from "lucide-react";

const API_URL = "http://127.0.0.1:8000/api";

// Plantilla pre-cargada para la pestaña de Temporada Actual / Laboratorio Custom
const PILOTOS_PRESET_ACTUAL = [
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

const COLOR_EQUIPO = (equipo = "") => {
  const eq = equipo.toLowerCase();
  if (eq.includes("ferrari")) return "border-red-600 bg-red-600/10 text-red-400";
  if (eq.includes("mclaren")) return "border-orange-500 bg-orange-500/10 text-orange-400";
  if (eq.includes("red bull")) return "border-blue-600 bg-blue-600/10 text-blue-400";
  if (eq.includes("mercedes")) return "border-teal-400 bg-teal-400/10 text-teal-300";
  if (eq.includes("aston")) return "border-emerald-600 bg-emerald-600/10 text-emerald-400";
  return "border-zinc-600 bg-zinc-800 text-zinc-300";
};

export default function App() {
  const [tabActiva, setTabActiva] = useState("historico");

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
  const [nSimsCustom, setNSimsCustom] = useState(5000);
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

  // Cargar lista de rondas cuando cambia el año
  useEffect(() => {
    fetch(`${API_URL}/temporadas/${anio}/rondas`)
      .then((r) => r.json())
      .then((d) => {
        setRondasDisp(d.rondas || []);
        const rDefault = anio === 2021 ? 15 : anio === 2025 ? 18 : Math.min(12, d.total_rondas);
        setRondaSel(rDefault);
      })
      .catch((err) => console.error("Error conectando con API:", err));
  }, [anio]);

  // Ejecutar simulación histórica cuando cambia año, ronda o filtro soloVivos
  useEffect(() => {
    if (!rondaSel) return;
    setCargandoHist(true);
    fetch(
      `${API_URL}/simular-historico/${anio}/${rondaSel}?solo_vivos=${soloVivos}&n_simulaciones=5000`
    )
      .then((r) => r.json())
      .then((d) => {
        setDataHistorica(d);
        setCargandoHist(false);
      })
      .catch(() => setCargandoHist(false));
  }, [anio, rondaSel, soloVivos]);

  // Cargar métricas globales al montar
  useEffect(() => {
    fetch(`${API_URL}/resumen-metricas`)
      .then((r) => r.json())
      .then((d) => setMetricasInforme(d))
      .catch(() => {});
  }, []);

  // Ejecutar simulador custom
  const ejecutarSimulacionCustom = () => {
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
      .then((r) => r.json())
      .then((d) => {
        setResCustom(d);
        setCargandoCustom(false);
      })
      .catch(() => setCargandoCustom(false));
  };

  useEffect(() => {
    if (tabActiva === "custom" && !resCustom) {
      ejecutarSimulacionCustom();
    }
  }, [tabActiva]);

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

  return (
    <div className="min-h-screen bg-[#090A0F] text-zinc-100 flex flex-col">
      {/* HEADER ESTILO F1 PIT WALL */}
      <header className="border-b border-zinc-800/80 bg-[#0E1017]/90 backdrop-blur sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-6 py-4 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-2 h-8 bg-red-600 rounded-full" />
            <div>
              <div className="flex items-center gap-2">
                <span className="text-xs font-bold uppercase tracking-widest px-2 py-0.5 rounded bg-red-600/20 text-red-400 border border-red-500/30">
                  LightGBM LambdaRank + Plackett-Luce MC
                </span>
                <span className="text-xs text-zinc-500 font-mono-num">
                  2014–2025 Hybrid Era
                </span>
              </div>
              <h1 className="text-xl font-extrabold tracking-tight text-white mt-0.5">
                Motor de Predicción de Campeonatos F1{" "}
                <span className="text-zinc-400 font-normal text-base">
                  | Antes y Después de Machine Learning
                </span>
              </h1>
            </div>
          </div>

          {/* NAVEGACIÓN DE PESTAÑAS */}
          <nav className="flex bg-zinc-900/90 p-1 rounded-xl border border-zinc-800">
            <button
              onClick={() => setTabActiva("historico")}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold transition ${
                tabActiva === "historico"
                  ? "bg-red-600 text-white shadow-lg shadow-red-600/25"
                  : "text-zinc-400 hover:text-white"
              }`}
            >
              <Activity className="w-4 h-4" />
              Backtest & Explorador (2021–2025)
            </button>
            <button
              onClick={() => setTabActiva("custom")}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold transition ${
                tabActiva === "custom"
                  ? "bg-red-600 text-white shadow-lg shadow-red-600/25"
                  : "text-zinc-400 hover:text-white"
              }`}
            >
              <Sliders className="w-4 h-4" />
              Simulador Temporada Actual / "¿Y si...?"
            </button>
            <button
              onClick={() => setTabActiva("metricas")}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold transition ${
                tabActiva === "metricas"
                  ? "bg-red-600 text-white shadow-lg shadow-red-600/25"
                  : "text-zinc-400 hover:text-white"
              }`}
            >
              <BarChart3 className="w-4 h-4" />
              Métricas del Informe
            </button>
          </nav>
        </div>
      </header>

      {/* CONTENIDO PRINCIPAL */}
      <main className="max-w-7xl w-full mx-auto px-6 py-8 flex-1">
        {/* ===================================================================
            PESTAÑA 1: BACKTEST HISTÓRICO & EXPLORADOR DE PILOTOS
        =================================================================== */}
        {tabActiva === "historico" && (
          <div className="space-y-6">
            {/* BARRA DE CONTROLES */}
            <div className="bg-[#12151E] border border-zinc-800/90 rounded-2xl p-5 grid grid-cols-1 md:grid-cols-4 gap-4 items-end">
              <div>
                <label className="block text-xs font-semibold uppercase tracking-wider text-zinc-400 mb-2">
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
                      className={`py-2 rounded-lg font-mono-num text-sm font-bold border transition ${
                        anio === y
                          ? "bg-red-600 border-red-500 text-white"
                          : "bg-zinc-900 border-zinc-800 text-zinc-400 hover:border-zinc-700"
                      }`}
                    >
                      {y}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <label className="block text-xs font-semibold uppercase tracking-wider text-zinc-400 mb-2">
                  2. Corte de Carrera (Ronda {rondaSel})
                </label>
                <select
                  value={rondaSel}
                  onChange={(e) => setRondaSel(Number(e.target.value))}
                  className="w-full bg-zinc-900 border border-zinc-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-red-500"
                >
                  {rondasDisp.map((r) => (
                    <option key={r.ronda} value={r.ronda}>
                      Ronda {r.ronda} — {r.gp_nombre}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs font-semibold uppercase tracking-wider text-zinc-400 mb-2">
                  3. Enfoque en Piloto
                </label>
                <select
                  value={pilotoFoco}
                  onChange={(e) => setPilotoFoco(e.target.value)}
                  className="w-full bg-zinc-900 border border-zinc-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-red-500"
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

              <div className="flex items-center justify-between bg-zinc-900/90 border border-zinc-800 rounded-xl px-4 py-2.5">
                <div>
                  <span className="text-xs font-bold text-zinc-200 block">
                    Filtro Motor Determinista
                  </span>
                  <span className="text-[11px] text-zinc-400">
                    Solo pilotos matemáticamente vivos
                  </span>
                </div>
                <input
                  type="checkbox"
                  checked={soloVivos}
                  onChange={(e) => setSoloVivos(e.target.checked)}
                  className="w-5 h-5 accent-red-600 rounded cursor-pointer"
                />
              </div>
            </div>

            {/* TARJETAS KPI DEL CORTE */}
            {dataHistorica && (
              <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
                <div className="bg-[#12151E] border border-zinc-800/80 rounded-xl p-4">
                  <span className="text-xs text-zinc-400 uppercase font-semibold">
                    Gran Premio de Corte
                  </span>
                  <p className="text-lg font-bold text-white mt-1 truncate">
                    {dataHistorica.gp_nombre}
                  </p>
                  <span className="text-xs text-zinc-500 font-mono-num">
                    Ronda {dataHistorica.ronda} de {rondasDisp.length}
                  </span>
                </div>

                <div className="bg-[#12151E] border border-zinc-800/80 rounded-xl p-4">
                  <span className="text-xs text-zinc-400 uppercase font-semibold">
                    Calendario Restante
                  </span>
                  <p className="text-lg font-bold text-white mt-1 font-mono-num">
                    {dataHistorica.carreras_restantes} GPs + {dataHistorica.sprints_restantes} Sprints
                  </p>
                  <span className="text-xs text-emerald-400 font-mono-num">
                    Máximo en juego: {dataHistorica.puntos_maximos_en_juego} pts
                  </span>
                </div>

                <div className="bg-[#12151E] border border-zinc-800/80 rounded-xl p-4">
                  <span className="text-xs text-zinc-400 uppercase font-semibold">
                    Supervivencia Matemática
                  </span>
                  <p className="text-lg font-bold text-white mt-1 font-mono-num">
                    {dataHistorica.pilotos_vivos} de {dataHistorica.total_pilotos} pilotos vivos
                  </p>
                  <span className="text-xs text-zinc-500">
                    Filtro base del motor determinista
                  </span>
                </div>

                <div className="bg-[#12151E] border border-red-500/30 rounded-xl p-4">
                  <span className="text-xs text-red-400 uppercase font-semibold flex items-center gap-1.5">
                    <Trophy className="w-3.5 h-3.5" /> Favorito ML + Monte Carlo
                  </span>
                  <p className="text-lg font-bold text-white mt-1 truncate">
                    {dataHistorica.resultados[0]?.piloto_nombre}
                  </p>
                  <span className="text-xs font-mono-num text-amber-400 font-semibold">
                    {(dataHistorica.resultados[0]?.prob_campeon_mc * 100).toFixed(2)}% prob. de título
                  </span>
                </div>
              </div>
            )}

            {/* TARJETA DESTACADA SI SE SELECCIONA UN PILOTO ESPECÍFICO */}
            {detallePilotoSeleccionado && (
              <div className="bg-gradient-to-r from-red-950/40 via-[#12151E] to-[#12151E] border border-red-500/40 rounded-2xl p-6">
                <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
                  <div>
                    <span className="text-xs uppercase font-bold tracking-wider px-2.5 py-1 rounded bg-red-600 text-white">
                      Diagnóstico Individual Piloto
                    </span>
                    <h2 className="text-2xl font-extrabold text-white mt-2">
                      {detallePilotoSeleccionado.piloto_nombre}{" "}
                      <span className="text-zinc-400 font-normal text-lg">
                        ({detallePilotoSeleccionado.constructor_nombre})
                      </span>
                    </h2>
                  </div>
                  <div className="text-right">
                    <span className="text-xs text-zinc-400 uppercase block">
                      Probabilidad Real de Campeonato (Monte Carlo)
                    </span>
                    <span className="text-4xl font-extrabold font-mono-num text-emerald-400">
                      {(detallePilotoSeleccionado.prob_campeon_mc * 100).toFixed(2)}%
                    </span>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-4 border-t border-zinc-800">
                  <div className="bg-zinc-900/80 border border-zinc-800 rounded-xl p-4">
                    <span className="text-xs font-bold uppercase text-amber-400 block mb-1">
                      ANTES: Salida Motor Determinista (¿Qué necesita pasar?)
                    </span>
                    <p className="text-sm text-zinc-200 font-mono-num">
                      {detallePilotoSeleccionado.condicion_determinista}
                    </p>
                    <p className="text-xs text-zinc-400 mt-2">
                      Puntos actuales: <b>{detallePilotoSeleccionado.puntos_actuales}</b> | Techo matemático:{" "}
                      <b>{detallePilotoSeleccionado.techo_maximo} pts</b> | Peso equiprobable determinista:{" "}
                      <b>{(detallePilotoSeleccionado.prob_baseline_determinista * 100).toFixed(1)}%</b>
                    </p>
                  </div>

                  <div className="bg-zinc-900/80 border border-zinc-800 rounded-xl p-4">
                    <span className="text-xs font-bold uppercase text-emerald-400 block mb-1">
                      DESPUÉS: Salida LightGBM + Plackett-Luce + Monte Carlo (¿Qué tan probable es?)
                    </span>
                    <p className="text-sm text-zinc-200">
                      Puntos finales proyectados:{" "}
                      <span className="font-mono-num font-bold text-white">
                        {detallePilotoSeleccionado.pts_esperados_mc.toFixed(1)} pts
                      </span>{" "}
                      <span className="text-xs text-zinc-400 font-mono-num">
                        (Banda P10–P90: {detallePilotoSeleccionado.pts_p10_mc.toFixed(0)} a{" "}
                        {detallePilotoSeleccionado.pts_p90_mc.toFixed(0)} pts)
                      </span>
                    </p>
                    <p className="text-xs text-zinc-400 mt-2">
                      Ponderado por forma reciente, potencia del constructor, historial de circuitos restantes y tasa de DNF.
                    </p>
                  </div>
                </div>
              </div>
            )}

            {/* TABLA COMPARATIVA ANTES VS DESPUÉS */}
            <div className="bg-[#12151E] border border-zinc-800/90 rounded-2xl overflow-hidden">
              <div className="px-6 py-4 border-b border-zinc-800 flex items-center justify-between">
                <div>
                  <h3 className="font-bold text-white text-base">
                    Tabla Comparativa: Motor Determinista Actual vs. Motor Probabilístico ML + Monte Carlo
                  </h3>
                  <p className="text-xs text-zinc-400">
                    Comparación directa de condiciones mínimas exactas frente a la probabilidad real simulada en 5,000 temporadas.
                  </p>
                </div>
                {cargandoHist && (
                  <span className="text-xs text-red-400 animate-pulse font-semibold">
                    Simulando 5,000 temporadas...
                  </span>
                )}
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="border-b border-zinc-800 text-[11px] uppercase tracking-wider text-zinc-400 bg-zinc-900/50">
                      <th className="py-3.5 px-4">Pos</th>
                      <th className="py-3.5 px-4">Piloto / Constructor</th>
                      <th className="py-3.5 px-4 text-right">Pts Actuales</th>
                      <th className="py-3.5 px-4 text-right">Techo Máx</th>
                      <th className="py-3.5 px-4">Condición Mínima (Motor Determinista)</th>
                      <th className="py-3.5 px-4 text-right">Pts Proyectados (P10–P90)</th>
                      <th className="py-3.5 px-4 text-right">Base Det.</th>
                      <th className="py-3.5 px-4 w-52">Probabilidad Campeón (ML+MC)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-800/60 text-sm">
                    {resultadosFiltrados.map((r, idx) => {
                      const probPct = (r.prob_campeon_mc * 100).toFixed(2);
                      const detPct = (r.prob_baseline_determinista * 100).toFixed(1);
                      return (
                        <tr
                          key={r.piloto_id}
                          className="hover:bg-zinc-800/30 transition"
                        >
                          <td className="py-3.5 px-4 font-mono-num text-zinc-400 font-bold">
                            #{idx + 1}
                          </td>
                          <td className="py-3.5 px-4">
                            <div className="flex items-center gap-2.5">
                              <span
                                className={`text-[11px] font-mono-num font-bold px-2 py-0.5 rounded border ${COLOR_EQUIPO(
                                  r.constructor_nombre
                                )}`}
                              >
                                {r.piloto_codigo}
                              </span>
                              <div>
                                <div className="font-bold text-white flex items-center gap-1.5">
                                  {r.piloto_nombre}
                                  {r.matematicamente_vivo ? (
                                    <CheckCircle2
                                      className="w-3.5 h-3.5 text-emerald-400"
                                      title="Matemáticamente vivo"
                                    />
                                  ) : (
                                    <XCircle
                                      className="w-3.5 h-3.5 text-zinc-600"
                                      title="Eliminado matemáticamente"
                                    />
                                  )}
                                </div>
                                <div className="text-xs text-zinc-400">
                                  {r.constructor_nombre}
                                </div>
                              </div>
                            </div>
                          </td>
                          <td className="py-3.5 px-4 text-right font-mono-num font-bold text-white">
                            {r.puntos_actuales.toFixed(1)}
                          </td>
                          <td className="py-3.5 px-4 text-right font-mono-num text-zinc-400">
                            {r.techo_maximo.toFixed(1)}
                          </td>
                          <td className="py-3.5 px-4 text-xs text-zinc-300 max-w-xs">
                            {r.condicion_determinista}
                          </td>
                          <td className="py-3.5 px-4 text-right font-mono-num text-zinc-200">
                            {r.pts_esperados_mc.toFixed(1)}{" "}
                            <span className="text-xs text-zinc-500">
                              ({r.pts_p10_mc.toFixed(0)}–{r.pts_p90_mc.toFixed(0)})
                            </span>
                          </td>
                          <td className="py-3.5 px-4 text-right font-mono-num text-zinc-400">
                            {detPct}%
                          </td>
                          <td className="py-3.5 px-4">
                            <div className="flex items-center gap-2">
                              <div className="flex-1 h-2.5 bg-zinc-800 rounded-full overflow-hidden">
                                <div
                                  className="h-full bg-gradient-to-r from-red-600 to-amber-400 rounded-full transition-all duration-500"
                                  style={{ width: `${Math.min(100, Math.max(probPct, 1))}%` }}
                                />
                              </div>
                              <span className="font-mono-num font-bold text-white w-16 text-right">
                                {probPct}%
                              </span>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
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
              <div className="bg-[#12151E] border border-zinc-800 rounded-2xl p-5">
                <div className="flex items-center justify-between mb-4">
                  <div>
                    <h2 className="text-base font-bold text-white flex items-center gap-2">
                      <Flame className="w-4 h-4 text-red-500" />
                      Configurar Datos de la Temporada Actual / Escenario "¿Y si...?"
                    </h2>
                    <p className="text-xs text-zinc-400">
                      Modifica puntos actuales, ritmo reciente (posición media 1–20), clasificación o tasa de abandonos y ejecuta el modelo LightGBM + Plackett-Luce en vivo.
                    </p>
                  </div>
                  <button
                    onClick={() => setPilotosCustom(PILOTOS_PRESET_ACTUAL)}
                    className="text-xs text-zinc-400 hover:text-white flex items-center gap-1 bg-zinc-900 px-3 py-1.5 rounded-lg border border-zinc-800"
                  >
                    <RotateCcw className="w-3.5 h-3.5" /> Resetear
                  </button>
                </div>

                {/* CONTROLES DE CALENDARIO */}
                <div className="grid grid-cols-3 gap-3 mb-5 bg-zinc-900/70 p-3.5 rounded-xl border border-zinc-800/80">
                  <div>
                    <label className="block text-[11px] uppercase font-bold text-zinc-400">
                      Carreras Restantes (25 pts)
                    </label>
                    <input
                      type="number"
                      min="1"
                      max="24"
                      value={carrerasRest}
                      onChange={(e) => setCarrerasRest(e.target.value)}
                      className="mt-1 w-full bg-zinc-950 border border-zinc-700 rounded-lg px-3 py-1.5 font-mono-num text-sm text-white"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] uppercase font-bold text-zinc-400">
                      Sprints Restantes (8 pts)
                    </label>
                    <input
                      type="number"
                      min="0"
                      max="6"
                      value={sprintsRest}
                      onChange={(e) => setSprintsRest(e.target.value)}
                      className="mt-1 w-full bg-zinc-950 border border-zinc-700 rounded-lg px-3 py-1.5 font-mono-num text-sm text-white"
                    />
                  </div>
                  <div className="flex flex-col justify-end">
                    <button
                      onClick={ejecutarSimulacionCustom}
                      disabled={cargandoCustom}
                      className="w-full bg-red-600 hover:bg-red-500 text-white font-bold py-2 px-4 rounded-lg text-sm flex items-center justify-center gap-2 shadow-lg shadow-red-600/25 transition cursor-pointer"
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
                      <tr className="border-b border-zinc-800 text-zinc-400 uppercase">
                        <th className="py-2 px-2">Piloto</th>
                        <th className="py-2 px-2">Equipo</th>
                        <th className="py-2 px-2">Puntos</th>
                        <th className="py-2 px-2" title="Posición media en las últimas 5 carreras (1.0 = Gana todo, 10.0 = Mitad de tabla)">
                          Ritmo Pos (1-20)
                        </th>
                        <th className="py-2 px-2">Parrilla Media</th>
                        <th className="py-2 px-2">Tasa DNF</th>
                        <th className="py-2 px-1"></th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-zinc-800/60">
                      {pilotosCustom.map((p, i) => (
                        <tr key={p.piloto_id}>
                          <td className="py-2 px-2 font-semibold text-white">
                            {p.piloto_nombre}
                          </td>
                          <td className="py-2 px-2 text-zinc-400">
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
                              className="w-20 bg-zinc-900 border border-zinc-700 rounded px-2 py-1 font-mono-num text-white"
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
                              className="w-16 bg-zinc-900 border border-zinc-700 rounded px-2 py-1 font-mono-num text-emerald-400"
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
                              className="w-16 bg-zinc-900 border border-zinc-700 rounded px-2 py-1 font-mono-num text-zinc-200"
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
                              className="w-16 bg-zinc-900 border border-zinc-700 rounded px-2 py-1 font-mono-num text-amber-400"
                            />
                          </td>
                          <td className="py-2 px-1 text-right">
                            <button
                              onClick={() =>
                                setPilotosCustom(pilotosCustom.filter((_, idx) => idx !== i))
                              }
                              className="text-zinc-500 hover:text-red-400 p-1"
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
                  className="mt-4 pt-4 border-t border-zinc-800 grid grid-cols-2 sm:grid-cols-6 gap-2 items-end"
                >
                  <input
                    type="text"
                    placeholder="Nombre Piloto"
                    value={nuevoPiloto.piloto_nombre}
                    onChange={(e) =>
                      setNuevoPiloto({ ...nuevoPiloto, piloto_nombre: e.target.value })
                    }
                    className="col-span-2 bg-zinc-900 border border-zinc-700 rounded-lg px-2.5 py-1.5 text-xs text-white"
                  />
                  <input
                    type="text"
                    placeholder="Equipo (ej. Ferrari)"
                    value={nuevoPiloto.constructor_nombre}
                    onChange={(e) =>
                      setNuevoPiloto({ ...nuevoPiloto, constructor_nombre: e.target.value })
                    }
                    className="bg-zinc-900 border border-zinc-700 rounded-lg px-2.5 py-1.5 text-xs text-white"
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
                    className="bg-zinc-900 border border-zinc-700 rounded-lg px-2.5 py-1.5 text-xs font-mono-num text-white"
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
                    className="bg-zinc-900 border border-zinc-700 rounded-lg px-2.5 py-1.5 text-xs font-mono-num text-white"
                  />
                  <button
                    type="submit"
                    className="bg-zinc-800 hover:bg-zinc-700 text-white text-xs font-semibold py-1.5 px-3 rounded-lg flex items-center justify-center gap-1 border border-zinc-700"
                  >
                    <Plus className="w-3.5 h-3.5" /> Añadir
                  </button>
                </form>
              </div>
            </div>

            {/* COLUMNA DERECHA: RESULTADOS EN VIVO */}
            <div className="lg:col-span-5 space-y-4">
              <div className="bg-[#12151E] border border-zinc-800 rounded-2xl p-5">
                <div className="flex items-center justify-between mb-3">
                  <div>
                    <span className="text-xs font-bold uppercase text-red-400">
                      Salida del Motor Plackett-Luce + Monte Carlo
                    </span>
                    <h3 className="text-lg font-extrabold text-white">
                      Probabilidades de Campeonato en Vivo
                    </h3>
                  </div>
                  <label className="flex items-center gap-2 text-xs text-zinc-400 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={soloVivosCustom}
                      onChange={(e) => setSoloVivosCustom(e.target.checked)}
                      className="accent-red-600"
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
                        return (
                          <div
                            key={r.piloto_id}
                            className={`p-4 rounded-xl border ${
                              r.matematicamente_vivo
                                ? "bg-zinc-900/90 border-zinc-800"
                                : "bg-zinc-950/60 border-zinc-900 opacity-60"
                            }`}
                          >
                            <div className="flex items-center justify-between">
                              <div className="flex items-center gap-2">
                                <span
                                  className={`text-xs font-mono-num font-bold px-2 py-0.5 rounded border ${COLOR_EQUIPO(
                                    r.constructor_nombre
                                  )}`}
                                >
                                  {r.piloto_codigo}
                                </span>
                                <span className="font-bold text-white">
                                  {r.piloto_nombre}
                                </span>
                                {!r.matematicamente_vivo && (
                                  <span className="text-[10px] bg-zinc-800 text-zinc-400 px-2 py-0.5 rounded">
                                    ELIMINADO MAT.
                                  </span>
                                )}
                              </div>
                              <span className="text-xl font-extrabold font-mono-num text-emerald-400">
                                {prob}%
                              </span>
                            </div>

                            <div className="w-full h-2 bg-zinc-800 rounded-full overflow-hidden my-2.5">
                              <div
                                className="h-full bg-gradient-to-r from-red-600 to-emerald-400"
                                style={{ width: `${Math.min(100, prob)}%` }}
                              />
                            </div>

                            <div className="grid grid-cols-3 gap-2 text-[11px] text-zinc-400 font-mono-num">
                              <div>
                                Actual: <b className="text-white">{r.puntos_actuales} pts</b>
                              </div>
                              <div>
                                Esp. Final:{" "}
                                <b className="text-white">
                                  {r.pts_esperados_mc.toFixed(0)} pts
                                </b>
                              </div>
                              <div>
                                Win/GP (PL): <b className="text-amber-400">{probWinGP}%</b>
                              </div>
                            </div>

                            <div className="mt-2 pt-2 border-t border-zinc-800/80 text-[11px] text-zinc-300">
                              <span className="text-zinc-500 font-semibold">
                                Motor Determinista:{" "}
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
        {tabActiva === "metricas" && metricasInforme && (
          <div className="space-y-6">
            <div className="bg-[#12151E] border border-zinc-800 rounded-2xl p-6">
              <h2 className="text-lg font-bold text-white mb-1">
                1. Evaluación Learning to Rank por Carrera (114 Grandes Premios, 2021–2025)
              </h2>
              <p className="text-xs text-zinc-400 mb-4">
                Comparativa entre Heurísticas, Clasificador Base (LGBMClassifier) y el modelo propuesto LightGBM LambdaRank.
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-sm">
                  <thead>
                    <tr className="border-b border-zinc-800 text-xs uppercase text-zinc-400 bg-zinc-900/60">
                      <th className="py-3 px-4">Modelo Evaluado</th>
                      <th className="py-3 px-4 text-right">NDCG@10</th>
                      <th className="py-3 px-4 text-right">NDCG@20</th>
                      <th className="py-3 px-4 text-right">Correlación Spearman</th>
                      <th className="py-3 px-4 text-right">Top-1 Accuracy (Ganador GP)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-800/60 font-mono-num">
                    {metricasInforme.ranking_macro.map((m) => (
                      <tr
                        key={m.Modelo}
                        className={
                          m.Modelo.includes("6.")
                            ? "bg-red-600/10 font-bold text-white"
                            : "text-zinc-300"
                        }
                      >
                        <td className="py-3 px-4 font-sans">{m.Modelo}</td>
                        <td className="py-3 px-4 text-right">{m["NDCG@10"].toFixed(4)}</td>
                        <td className="py-3 px-4 text-right">{m["NDCG@20"].toFixed(4)}</td>
                        <td className="py-3 px-4 text-right">{m.Spearman_rho.toFixed(4)}</td>
                        <td className="py-3 px-4 text-right text-emerald-400">
                          {m.Top1_Acc.toFixed(2)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="bg-[#12151E] border border-zinc-800 rounded-2xl p-6">
              <h2 className="text-lg font-bold text-white mb-1">
                2. Calibración de Probabilidad de Campeonato (Brier Score y Log-Loss Global 2021–2025)
              </h2>
              <p className="text-xs text-zinc-400 mb-4">
                Menor Brier Score y menor Log-Loss comprueban matemáticamente la mejora frente al motor determinista actual y al baseline del líder en puntos.
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-sm">
                  <thead>
                    <tr className="border-b border-zinc-800 text-xs uppercase text-zinc-400 bg-zinc-900/60">
                      <th className="py-3 px-4">Enfoque de Predicción</th>
                      <th className="py-3 px-4 text-right">Brier Score (↓)</th>
                      <th className="py-3 px-4 text-right">Log-Loss (↓)</th>
                      <th className="py-3 px-4 text-right">Prob. Media Asignada al Campeón Real</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-800/60 font-mono-num">
                    {metricasInforme.campeonato_global.map((m) => (
                      <tr
                        key={m.Modelo}
                        className={
                          m.Modelo.includes("4.")
                            ? "bg-emerald-500/10 font-bold text-white"
                            : "text-zinc-300"
                        }
                      >
                        <td className="py-3 px-4 font-sans">{m.Modelo}</td>
                        <td className="py-3 px-4 text-right text-amber-400">
                          {m.Brier_Score.toFixed(4)}
                        </td>
                        <td className="py-3 px-4 text-right text-emerald-400">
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
          </div>
        )}
      </main>
    </div>
  );
}