import { useState, useEffect, useCallback, useMemo, useRef } from "react";
import { Play, Plus, Trash2, WifiOff, RefreshCw } from "lucide-react";
import "./pitwall.css";

const API = "http://127.0.0.1:8000/api";
const YEARS = [2021, 2022, 2023, 2024, 2025];

const TEAMS = [
  ["ferrari", "#e8002d"], ["mclaren", "#ff8000"], ["red bull", "#3671c6"], ["mercedes", "#27f4d2"],
  ["aston", "#229971"], ["williams", "#64c4ff"], ["alpine", "#ff87bc"], ["haas", "#b6babd"],
  ["racing bulls", "#6692ff"], ["alphatauri", "#5e8faa"], ["rb", "#6692ff"],
  ["sauber", "#52e252"], ["kick", "#52e252"], ["alfa", "#a42134"],
];
const teamColor = (t = "") => (TEAMS.find(([k]) => t.toLowerCase().includes(k)) || [0, "#71717a"])[1];

const get = (url, opts) =>
  fetch(url, opts).then((r) => {
    if (!r.ok) throw new Error("API");
    return r.json();
  });
const ping = (cb) => get(`${API}/resumen-metricas`).then(() => cb(true), () => cb(false));
const pct = (v, d = 1) => (v * 100).toFixed(d);
const num = (v, d = 0) => (v == null ? "—" : Number(v).toFixed(d));

const mk = (piloto_id, piloto_codigo, piloto_nombre, constructor_nombre, puntos_actuales, ritmo_posicion_media, parrilla_media, tasa_dnf) =>
  ({ piloto_id, piloto_codigo, piloto_nombre, constructor_nombre, puntos_actuales, ritmo_posicion_media, parrilla_media, tasa_dnf });
const PRESET = [
  mk("norris", "NOR", "Lando Norris", "McLaren", 322, 1.9, 1.8, 0.04),
  mk("max_verstappen", "VER", "Max Verstappen", "Red Bull", 315, 2.1, 2.2, 0.05),
  mk("leclerc", "LEC", "Charles Leclerc", "Ferrari", 298, 2.5, 2.1, 0.06),
  mk("piastri", "PIA", "Oscar Piastri", "McLaren", 280, 3.2, 3.4, 0.05),
  mk("hamilton", "HAM", "Lewis Hamilton", "Ferrari", 245, 4.1, 4.5, 0.06),
  mk("russell", "RUS", "George Russell", "Mercedes", 210, 5.0, 4.8, 0.08),
];
const BLANK = { piloto_codigo: "", piloto_nombre: "", constructor_nombre: "", puntos_actuales: 100, ritmo_posicion_media: 7, parrilla_media: 7, tasa_dnf: 0.1 };

/* ---------- Fila de la torre de tiempos ---------- */
function Row({ r, pos, open, onToggle }) {
  const prob = r.prob_campeon_mc * 100;
  const base = r.prob_baseline_determinista != null ? r.prob_baseline_determinista * 100 : null;
  const delta = base != null ? prob - base : null;
  const span = (r.techo_maximo || 0) - r.puntos_actuales;
  const at = (v) => Math.max(0, Math.min(100, ((v - r.puntos_actuales) / span) * 100));
  return (
    <div className={`row ${r.matematicamente_vivo === false ? "dead" : ""}`} style={{ "--team": teamColor(r.constructor_nombre) }}>
      <button className="rm" onClick={onToggle} aria-expanded={open}>
        <span className="pos num">{pos}</span>
        <span className="code num">{r.piloto_codigo}</span>
        <span className="who"><b>{r.piloto_nombre}</b><small>{r.constructor_nombre}</small></span>
        <span className="pts"><b className="num">{num(r.puntos_actuales)}</b><small>PTS</small></span>
        <span className="meter">
          <span className="track"><i style={{ width: `${prob}%` }} />{base != null && <span className="mk" style={{ left: `${base}%` }} />}</span>
          {base != null && (
            <small className="num">
              MATEMÁTICA {base.toFixed(1)}% · <span className={delta >= 0 ? "up" : "down"}>{delta >= 0 ? "▲ +" : "▼ "}{delta.toFixed(1)}</span>
            </small>
          )}
        </span>
        <span className="prob num">{prob.toFixed(1)}<em>%</em></span>
      </button>
      {open && (
        <div className="detail">
          <div><h4>Para ser campeón necesita</h4><p>{r.condicion_determinista || "—"}</p></div>
          <div><h4>Techo máximo posible</h4><p className="num">{num(r.techo_maximo)} pts</p></div>
          {r.pts_esperados_mc != null && (
            <div className="tele">
              <h4>Proyección final (modelo)</h4>
              <p className="num">{num(r.pts_esperados_mc, 1)} pts{r.pts_p10_mc != null && ` · rango ${num(r.pts_p10_mc)}–${num(r.pts_p90_mc)}`}</p>
              {span > 0 && r.pts_p10_mc != null && (
                <div className="range">
                  <i style={{ left: `${at(r.pts_p10_mc)}%`, width: `${Math.max(2, at(r.pts_p90_mc) - at(r.pts_p10_mc))}%` }} />
                  <b style={{ left: `${at(r.pts_esperados_mc)}%` }} />
                </div>
              )}
            </div>
          )}
          {r.prob_victoria_gp_pl != null && <div><h4>Probabilidad de ganar el próximo GP</h4><p className="num">{pct(r.prob_victoria_gp_pl)}%</p></div>}
        </div>
      )}
    </div>
  );
}

function Tower({ rows, empty }) {
  const [open, setOpen] = useState(null);
  if (!rows.length) return <div className="empty">{empty}</div>;
  return rows.map((r, i) => (
    <Row key={r.piloto_id} r={r} pos={i + 1} open={open === r.piloto_id} onToggle={() => setOpen(open === r.piloto_id ? null : r.piloto_id)} />
  ));
}

const byProb = (a, b) => b.prob_campeon_mc - a.prob_campeon_mc || b.puntos_actuales - a.puntos_actuales;
const Stat = ({ k, v }) => <div className="stat"><span>{k}</span><b className="num">{v}</b></div>;

function Legend() {
  return (
    <div className="panel">
      <div className="ph"><span>Cómo leer la torre</span></div>
      <div className="legend">
        <div><b>Número grande:</b> probabilidad de ser campeón según el modelo ML + Monte Carlo (5,000 temporadas simuladas).</div>
        <div><span className="dot" style={{ background: "var(--amb)" }} />La <b>marca ámbar</b> es lo que diría solo la matemática, sin ML. La flecha muestra cuánto cambia el modelo esa estimación.</div>
        <div>Haz clic en un piloto para ver qué necesita exactamente para ser campeón.</div>
      </div>
    </div>
  );
}

/* ---------- Pestaña 1: backtest histórico ---------- */
function RaceLeds({ ronda, total }) {
  const n = total || 24;
  return (
    <div className="leds" role="img" aria-label={`Ronda ${ronda} de ${n}`} title={`Ronda ${ronda} de ${n}`}>
      {Array.from({ length: n }, (_, i) => (
        <span key={i} className={i + 1 < ronda ? "done" : i + 1 === ronda ? "now" : ""} />
      ))}
    </div>
  );
}

function Backtest({ tick, onOnline, onProgress }) {
  const [anio, setAnio] = useState(2025);
  const [rondas, setRondas] = useState([]);
  const [ronda, setRonda] = useState(18);
  const [vivos, setVivos] = useState(true);
  const [foco, setFoco] = useState("TODOS");
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const c = new AbortController();
    get(`${API}/temporadas/${anio}/rondas`, { signal: c.signal })
      .then((d) => {
        onOnline(true);
        setRondas(d.rondas || []);
        setRonda(anio === 2021 ? 15 : anio === 2025 ? 18 : Math.min(12, d.total_rondas || 12));
      })
      .catch((e) => e.name !== "AbortError" && onOnline(false));
    return () => c.abort();
  }, [anio, tick, onOnline]);

  useEffect(() => {
    if (!ronda) return;
    const c = new AbortController();
    setBusy(true);
    get(`${API}/simular-historico/${anio}/${ronda}?solo_vivos=${vivos}&n_simulaciones=5000`, { signal: c.signal })
      .then((d) => { onOnline(true); setData(d); setBusy(false); })
      .catch((e) => { if (e.name !== "AbortError") { setBusy(false); ping(onOnline); } });
    return () => c.abort();
  }, [anio, ronda, vivos, tick, onOnline]);

  useEffect(() => {
    onProgress({ ronda: data?.ronda ?? ronda, total: rondas.length });
  }, [data, ronda, rondas, onProgress]);

  const todos = useMemo(() => [...(data?.resultados || [])].sort(byProb), [data]);
  const rows = todos.filter((r) => foco === "TODOS" || r.piloto_id === foco);
  const top = todos[0];

  return (
    <>
      <div className="panel ctl">
        <div>
          <span className="lb">1 · Temporada</span>
          <div className="chips">{YEARS.map((y) => <button key={y} className={y === anio ? "on" : ""} onClick={() => { setAnio(y); setFoco("TODOS"); }}>{y}</button>)}</div>
        </div>
        <div>
          <span className="lb">2 · Corte de carrera</span>
          <select className="in" value={ronda} disabled={!rondas.length} onChange={(e) => setRonda(Number(e.target.value))}>
            {rondas.length ? rondas.map((r) => <option key={r.ronda} value={r.ronda}>Ronda {r.ronda} — {r.gp_nombre}</option>) : <option>Cargando…</option>}
          </select>
        </div>
        <div>
          <span className="lb">3 · Enfoque en piloto</span>
          <select className="in" value={foco} onChange={(e) => setFoco(e.target.value)}>
            <option value="TODOS">Todos</option>
            {todos.map((r) => <option key={r.piloto_id} value={r.piloto_id}>{r.piloto_nombre}</option>)}
          </select>
        </div>
        <label className="chk"><input type="checkbox" checked={vivos} onChange={(e) => setVivos(e.target.checked)} />Solo pilotos con opción matemática</label>
      </div>

      {top && (
        <div className="radio">
          <span className="tag num">RADIO · RONDA {data.ronda}</span>
          <p>
            {top.piloto_nombre} tiene {pct(top.prob_campeon_mc)}% de ser campeón
            {top.prob_baseline_determinista != null && <> (la matemática sola le daba {pct(top.prob_baseline_determinista)}%)</>}.
          </p>
          <small>
            Quedan {data.carreras_restantes} GP + {data.sprints_restantes} sprints, con hasta {data.puntos_maximos_en_juego} puntos en juego.{" "}
            {data.pilotos_vivos} de {data.total_pilotos} pilotos aún pueden ser campeones.
          </small>
        </div>
      )}

      <div className="cols">
        <div className="panel">
          <div className="ph"><span>Torre de campeonato · ordenada por probabilidad</span><span className="num">{busy ? "SIMULANDO…" : `${rows.length} PILOTOS`}</span></div>
          <Tower rows={rows} empty={busy ? "Calculando simulaciones de Monte Carlo…" : "Sin datos. Verifica que el backend esté activo."} />
        </div>
        <div style={{ display: "grid", gap: 16 }}>
          {data && (
            <div className="panel">
              <div className="ph"><span>Estado de carrera</span></div>
              <Stat k="Último GP" v={data.gp_nombre} />
              <Stat k="Ronda" v={`${data.ronda} / ${rondas.length || "—"}`} />
              <Stat k="Quedan" v={`${data.carreras_restantes} GP + ${data.sprints_restantes} S`} />
              <Stat k="Puntos en juego" v={data.puntos_maximos_en_juego} />
              <Stat k="Pilotos vivos" v={`${data.pilotos_vivos} / ${data.total_pilotos}`} />
            </div>
          )}
          <Legend />
        </div>
      </div>
    </>
  );
}

/* ---------- Pestaña 2: simulador "¿Y si...?" ---------- */
function Simulador({ active, onOnline }) {
  const [gp, setGp] = useState(5);
  const [sp, setSp] = useState(2);
  const [pil, setPil] = useState(PRESET);
  const [res, setRes] = useState(null);
  const [busy, setBusy] = useState(false);
  const [vivos, setVivos] = useState(false);
  const [nuevo, setNuevo] = useState(BLANK);
  const started = useRef(false);

  const run = useCallback(() => {
    setBusy(true);
    get(`${API}/simular-custom`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ carreras_restantes: +gp, sprints_restantes: +sp, n_simulaciones: 5000, temperatura: 1.15, pilotos: pil }),
    })
      .then((d) => { setRes(d); onOnline(true); })
      .catch(() => ping(onOnline))
      .finally(() => setBusy(false));
  }, [gp, sp, pil, onOnline]);

  useEffect(() => {
    if (active && !started.current) { started.current = true; run(); }
  }, [active, run]);

  const edit = (i, k, v) =>
    setPil((p) => p.map((x, j) => (j === i ? { ...x, [k]: ["piloto_codigo", "piloto_nombre", "constructor_nombre"].includes(k) ? v : Number(v) } : x)));
  const add = (e) => {
    e.preventDefault();
    const n = nuevo.piloto_nombre.trim();
    if (!n) return;
    setPil((p) => [...p, { ...nuevo, piloto_id: n.toLowerCase().replace(/\s+/g, "_"), piloto_codigo: (nuevo.piloto_codigo || n.slice(0, 3)).toUpperCase() }]);
    setNuevo(BLANK);
  };
  const rows = [...(res?.resultados || [])].sort(byProb).filter((r) => !vivos || r.matematicamente_vivo);

  return (
    <>
      <div className="cols">
        <div className="panel">
          <div className="ph"><span>Resultado de la simulación</span><span className="num">{busy ? "SIMULANDO…" : `${rows.length} PILOTOS`}</span></div>
          {res?.advertencia && <div className="nota">{res.advertencia}</div>}
          <Tower rows={rows} empty={busy ? "Calculando…" : "Configura la parrilla y pulsa Simular."} />
        </div>
        <div style={{ display: "grid", gap: 16 }}>
          <div className="panel">
            <div className="ph"><span>Escenario</span></div>
            <div className="ctl" style={{ flexDirection: "column", alignItems: "stretch" }}>
              <div><span className="lb">Grandes Premios restantes</span><input className="in num" type="number" min="0" value={gp} onChange={(e) => setGp(e.target.value)} /></div>
              <div><span className="lb">Sprints restantes</span><input className="in num" type="number" min="0" value={sp} onChange={(e) => setSp(e.target.value)} /></div>
              <label className="chk"><input type="checkbox" checked={vivos} onChange={(e) => setVivos(e.target.checked)} />Solo vivos ({res?.pilotos_vivos ?? 0})</label>
              <button className="btn" onClick={run} disabled={busy}><Play size={14} />Simular</button>
              <button className="btn ghost" onClick={() => setPil(PRESET)}>Restablecer parrilla</button>
            </div>
          </div>
          <Legend />
        </div>
      </div>

      <div className="panel">
        <div className="ph"><span>Parrilla editable · cambia puntos, ritmo, parrilla o abandonos y vuelve a simular</span></div>
        <div className="scroll">
          <table className="tbl">
            <thead><tr><th>Cód</th><th>Piloto</th><th>Equipo</th><th className="r">Pts</th><th className="r">Ritmo</th><th className="r">Parrilla</th><th className="r">DNF</th><th /></tr></thead>
            <tbody>
              {pil.map((p, i) => (
                <tr key={p.piloto_id}>
                  <td className="num" style={{ color: teamColor(p.constructor_nombre), fontWeight: 700 }}>{p.piloto_codigo}</td>
                  <td>{p.piloto_nombre}</td>
                  <td className="mut">{p.constructor_nombre}</td>
                  {["puntos_actuales", "ritmo_posicion_media", "parrilla_media", "tasa_dnf"].map((k) => (
                    <td key={k} className="r"><input className="in num" type="number" step={k === "tasa_dnf" ? 0.01 : 0.1} value={p[k]} onChange={(e) => edit(i, k, e.target.value)} /></td>
                  ))}
                  <td className="r"><button className="btn ghost" aria-label="Quitar piloto" onClick={() => setPil((x) => x.filter((_, j) => j !== i))}><Trash2 size={13} /></button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <form className="add" onSubmit={add}>
          <div><span className="lb">Piloto</span><input className="in" value={nuevo.piloto_nombre} onChange={(e) => setNuevo({ ...nuevo, piloto_nombre: e.target.value })} /></div>
          <div><span className="lb">Equipo</span><input className="in" value={nuevo.constructor_nombre} onChange={(e) => setNuevo({ ...nuevo, constructor_nombre: e.target.value })} /></div>
          <div><span className="lb">Puntos</span><input className="in num" type="number" style={{ width: 90 }} value={nuevo.puntos_actuales} onChange={(e) => setNuevo({ ...nuevo, puntos_actuales: Number(e.target.value) })} /></div>
          <button className="btn ghost" type="submit"><Plus size={14} />Agregar piloto</button>
        </form>
      </div>
    </>
  );
}

/* ---------- Pestaña 3: métricas del informe ---------- */
function Tabla({ titulo, nota, rows, cols, hi }) {
  return (
    <div className="panel">
      <div className="ph"><span>{titulo}</span></div>
      <p className="nota">{nota}</p>
      <div className="scroll">
        <table className="tbl">
          <thead><tr><th>Modelo</th>{cols.map((c) => <th key={c.k} className="r">{c.h}</th>)}</tr></thead>
          <tbody>
            {rows.map((m) => (
              <tr key={m.Modelo} className={hi(m.Modelo) ? "hi" : ""}>
                <td>{m.Modelo}</td>
                {cols.map((c) => <td key={c.k} className="r num">{c.f(m[c.k])}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function Metricas({ m }) {
  if (!m) return <div className="panel empty">Sin métricas. Verifica que el backend esté activo.</div>;
  const d4 = (v) => v.toFixed(4);
  return (
    <>
      <Tabla
        titulo="1 · ¿Qué tan bien predice al ganador de cada GP? (114 GP, 2021–2025)"
        nota="Compara heurísticas simples, un clasificador base y el modelo propuesto (LightGBM LambdaRank). Más alto es mejor en todas las columnas."
        rows={m.ranking_macro}
        hi={(x) => x.includes("6.")}
        cols={[
          { h: "NDCG@10", k: "NDCG@10", f: d4 },
          { h: "NDCG@20", k: "NDCG@20", f: d4 },
          { h: "Spearman ρ", k: "Spearman_rho", f: d4 },
          { h: "Top-1 acierto", k: "Top1_Acc", f: (v) => <><span className="bar"><i style={{ width: `${Math.min(100, v)}%` }} /></span>{v.toFixed(2)}%</> },
        ]}
      />
      <Tabla
        titulo="2 · Calidad de las probabilidades de campeonato (2021–2025)."
        nota="Brier multiclase y -log P(campeón) miden el error de las probabilidades: más bajo es mejor. La última columna es la probabilidad media asignada al campeón real; no penaliza la confianza equivocada, así que léela junto con las otras dos. Solo hay 5 campeonatos: diferencias pequeñas no son concluyentes."
        rows={m.campeonato_global}
        hi={(x) => x.includes("4.")}
        cols={[
          { h: "Brier multiclase (↓)", k: "Brier_Score", f: d4 },
          { h: "-log P(campeón) (↓)", k: "Log_Loss", f: d4 },
          { h: "Prob. media al campeón real", k: "Prob_Media_Campeon", f: (v) => `${v.toFixed(2)}%` },
        ]}
      />
    </>
  );
}

/* ---------- App ---------- */
const TABS = [["bt", "BACKTEST"], ["sim", "SIMULADOR"], ["met", "MÉTRICAS"]];

export default function App() {
  const [tab, setTab] = useState("bt");
  const [simple, setSimple] = useState(false);
  const [online, setOnline] = useState(null);
  const [tick, setTick] = useState(0);
  const [met, setMet] = useState(null);
  const [prog, setProg] = useState({ ronda: 0, total: 0 });

  useEffect(() => {
    get(`${API}/resumen-metricas`).then((d) => { setMet(d); setOnline(true); }).catch(() => {});
  }, [tick]);

  return (
    <div className={`pw ${simple ? "simple" : ""}`}>
      <RaceLeds ronda={prog.ronda} total={prog.total} />
      <header className="hd">
        <div className="brand">
          <i />
          <div><small>Pit wall · LightGBM LambdaRank + Monte Carlo</small><h1>Predictor de campeonatos F1</h1></div>
        </div>
        <span className={`led ${online === false ? "off" : online ? "on" : ""}`} />
        <span className="st num">{online === false ? "BACKEND OFF" : online ? "API ONLINE" : "CONECTANDO"}</span>
        <nav className="nav">
          {TABS.map(([k, l]) => <button key={k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>{l}</button>)}
        </nav>
        <div className="seg" title="Vista simple oculta la telemetría avanzada">
          <button className={!simple ? "on" : ""} onClick={() => setSimple(false)}>PITWALL</button>
          <button className={simple ? "on" : ""} onClick={() => setSimple(true)}>SIMPLE</button>
        </div>
      </header>

      <main className="wrap">
        {online === false && (
          <div className="warn">
            <span><WifiOff size={14} style={{ verticalAlign: -2 }} /> No se detecta el motor ML en {API.replace("/api", "")}. Activa tu entorno y arranca la API con Uvicorn.</span>
            <button className="btn ghost" onClick={() => setTick((t) => t + 1)}><RefreshCw size={14} />Reintentar</button>
          </div>
        )}
        <section hidden={tab !== "bt"} style={{ display: tab === "bt" ? "grid" : "none", gap: 16 }}><Backtest tick={tick} onOnline={setOnline} onProgress={setProg} /></section>
        <section hidden={tab !== "sim"} style={{ display: tab === "sim" ? "grid" : "none", gap: 16 }}><Simulador active={tab === "sim"} onOnline={setOnline} /></section>
        <section hidden={tab !== "met"} style={{ display: tab === "met" ? "grid" : "none", gap: 16 }}><Metricas m={met} /></section>
      </main>
    </div>
  );
}