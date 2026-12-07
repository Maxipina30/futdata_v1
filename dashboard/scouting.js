
"use strict";

const data = JSON.parse(document.getElementById("scouting-data").textContent);
const testDates = Object.keys(data.historicalTests).sort().reverse();
const leagues = {
  ARG1: "Argentina", BRA1: "Brasil", CHL1: "Chile", COL1: "Colombia",
  ECU1: "Ecuador", ES1: "España", FR1: "Francia", GB1: "Inglaterra",
  IT1: "Italia", L1: "Alemania", NL1: "Países Bajos", PO1: "Portugal", URU1: "Uruguay"
};
const roles = {
  G: ["ARQ", "Arquero"], D: ["DEF", "Defensa"], M: ["MED", "Mediocampista"],
  F: ["DEL", "Delantero"], Unknown: ["—", "Sin posición verificada"]
};
const models = {
  xgboost: "XGBoost", random_forest: "Random Forest", hist_gradient: "HistGradientBoosting",
  ridge: "Ridge", logistic: "Regresión logística", forest: "Random Forest", boosting: "HistGradientBoosting"
};
const PAGE_SIZE = 14;
const SAVED_KEY = "futdata.scouting.saved";
const $ = id => document.getElementById(id);
const dialog = $("player-dialog");
const state = { page: 1, view: "explorar" };

function normalize(value) {
  return (value ?? "").normalize("NFD").replace(/\p{M}+/gu, "").toLocaleLowerCase("es");
}

const chileAliases = {
  "Colo-Colo": ["Colo-Colo", "CSD Colo-Colo"],
  "Universidad Católica": ["U. Católica", "Universidad Católica", "CD Universidad Católica"],
  "Universidad de Chile": ["U. de Chile", "Universidad de Chile", "Club Universidad de Chile"],
  "Everton de Viña del Mar": ["Everton", "CD Everton", "Everton de Viña del Mar"],
  "Huachipato": ["Huachipato", "CD Huachipato", "Huachipato FC"],
  "Coquimbo Unido": ["Coquimbo", "Coquimbo Unido"],
  "Deportes Iquique": ["Iquique", "Deportes Iquique", "Club Deportes Iquique"],
  "Deportes Limache": ["Limache", "Deportes Limache"],
  "Unión La Calera": ["La Calera", "Unión La Calera"],
  "Deportes La Serena": ["La Serena", "Deportes La Serena", "CD La Serena"],
  "Ñublense": ["Ñublense", "CD Ñublense"],
  "Cobresal": ["Cobresal", "CD Cobresal"],
  "O’Higgins": ["O'Higgins", "CD O'Higgins"],
  "Palestino": ["Palestino", "CD Palestino"],
  "Unión Española": ["Union Española", "Unión Española"]
};
const knownChileClubs = new Map(
  Object.entries(chileAliases).flatMap(([display, aliases]) => aliases.map(alias => [normalize(alias), display]))
);

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, char => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[char]);
}

function readSaved() {
  try {
    const items = JSON.parse(localStorage.getItem(SAVED_KEY) ?? "[]");
    return new Set(Array.isArray(items) ? items.filter(item => typeof item === "string") : []);
  } catch {
    return new Set();
  }
}

const saved = readSaved();
const directory = new Map();
for (const player of data.players) {
  const originalClub = player.club;
  if (player.league === "CHL1") player.club = knownChileClubs.get(normalize(player.club)) || player.club;
  player.clubKey = player.league + ":" + normalize(player.club);
  player.search = normalize(player.name + " " + player.club + " " + originalClub);
  directory.set(player.id, player);
}

const integer = new Intl.NumberFormat("es-CL");
const decimal = new Intl.NumberFormat("es-CL", { maximumFractionDigits: 1 });
const probability = new Intl.NumberFormat("es-CL", { style: "percent", maximumFractionDigits: 1 });
const readingDate = new Intl.DateTimeFormat("es-CL", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });

function dateLabel(value) {
  return readingDate.format(new Date(value + "T00:00:00Z"));
}

function leagueLabel(code) { return leagues[code] || code; }
function roleLabel(code) { return roles[code] || roles.Unknown; }

function money(value) {
  if (value == null) return "—";
  const rounded = Math.abs(value);
  const sign = value < 0 ? "−" : "";
  if (rounded >= 1_000_000) return sign + "€" + decimal.format(rounded / 1_000_000) + " M";
  if (rounded >= 1_000) return sign + "€" + decimal.format(rounded / 1_000) + " mil";
  return sign + "€" + integer.format(rounded);
}

function signed(value) {
  if (value == null) return "—";
  return (value > 0 ? "+" : "") + probability.format(value);
}

function initials(name) {
  const words = name.trim().split(/\s+/);
  return (words[0][0] + (words.at(-1) === words[0] ? "" : words.at(-1)[0])).toLocaleUpperCase("es");
}

function sorted(items, title = value => value) {
  return [...new Set(items)].sort((a, b) => title(a).localeCompare(title(b), "es"));
}

function options(control, emptyLabel, values, label) {
  const old = control.value;
  const placeholder = new Option(emptyLabel, "");
  control.replaceChildren(placeholder, ...values.map(value => new Option(label(value), value)));
  control.value = values.includes(old) ? old : "";
}

function refreshClubs() {
  const league = $("league").value;
  const players = data.players.filter(player => !league || player.league === league);
  const names = new Map(players.map(player => [player.clubKey, player.club]));
  options($("club"), "Todos los clubes", sorted(names.keys(), key => names.get(key)), key => names.get(key));
}

function refreshFilters() {
  const { players } = data;
  options($("league"), "Todas las ligas", sorted(players.map(player => player.league), leagueLabel), leagueLabel);
  const positionCodes = Object.keys(roles).filter(code => players.some(player => player.position === code));
  options($("position"), "Todas las posiciones", positionCodes, code => roleLabel(code)[1]);
  options($("nationality"), "Todas las nacionalidades", sorted(players.flatMap(player => player.nationalities)), value => value);
  refreshClubs();
  $("cutoff").dateTime = data.cutoff;
  $("cutoff").textContent = dateLabel(data.cutoff);
  $("hero-state").textContent = data.schedule === "semiannual" ? "Pronóstico con rendimiento de 12 meses" : "Pronóstico vigente";
  $("horizon-text").textContent = "Horizonte · " + dateLabel(data.horizon);
  const clubs = new Set(players.map(player => player.clubKey)).size;
  const domesticLeagues = new Set(players.map(player => player.league)).size;
  $("overview").innerHTML = [
    [players.length, "Jugadores en el corte"], [domesticLeagues, "Ligas evaluadas"], [clubs, "Clubes al corte"]
  ].map(([n, label]) => `<div class="overview-item"><strong>${integer.format(n)}</strong><span>${label}</span></div>`).join("");
}

const probabilityColumns = {
  up: { key: "up", label: "Prob. de subir", description: "Probabilidad de cualquier subida de valor a 12 meses" },
  p50: { key: "up50", label: "Prob. de subir ≥50%", description: "Probabilidad de que el valor suba al menos 50% a 12 meses" },
  p100: { key: "up100", label: "Prob. de duplicar", description: "Probabilidad de que el valor se duplique o más a 12 meses" },
};

const orderings = {
  gain: player => -(player.gain ?? -Infinity),
  euroGain: player => player.current == null || player.estimated == null ? Infinity : player.current - player.estimated,
  value: player => -(player.current ?? -Infinity),
  affordable: player => player.current ?? Infinity,
  young: player => player.age ?? Infinity
};

function bounds(minId, maxId) {
  const minimum = $(minId).value;
  const maximum = $(maxId).value;
  return [minimum === "" ? -Infinity : Number(minimum), maximum === "" ? Infinity : Number(maximum)];
}

function filtered() {
  const words = normalize($("query").value).trim().split(/\s+/).filter(Boolean);
  const league = $("league").value;
  const club = $("club").value;
  const role = $("position").value;
  const nationality = $("nationality").value;
  const [ageMin, ageMax] = bounds("age-min","age-max");
  const [priceMin, priceMax] = bounds("price-min","price-max");
  $("range-error").hidden = ageMin <= ageMax && priceMin <= priceMax;
  if (ageMin > ageMax || priceMin > priceMax) return [];
  return data.players.filter(player =>
    (state.view !== "guardados" || saved.has(player.id)) &&
    (!league || player.league === league) &&
    (!club || player.clubKey === club) &&
    (!role || player.position === role) &&
    (!nationality || player.nationalities.includes(nationality)) &&
    (ageMin === -Infinity && ageMax === Infinity || (player.age != null && player.age >= ageMin && player.age <= ageMax)) &&
    (priceMin === -Infinity && priceMax === Infinity || (player.current != null && player.current >= priceMin && player.current <= priceMax)) &&
    words.every(word => player.search.includes(word))
  );
}

function bookmark(player) {
  const isSaved = saved.has(player.id);
  const label = (isSaved ? "Quitar a " : "Guardar a ") + player.name;
  return `<button class="bookmark" type="button" data-save="${escapeHtml(player.id)}"
                  aria-label="${escapeHtml(label)}" title="${escapeHtml(label)}"
                  aria-pressed="${isSaved}">${isSaved ? "★" : "☆"}</button>`;
}

function gainClass(value) {
  if (value > 0) return "positive";
  if (value < 0) return "negative";
  return "neutral";
}

function rowMarkup(player, probabilityKey) {
  const role = roleLabel(player.position);
  const chance = player[probabilityKey];
  const chanceLabel = chance == null ? "—" : probability.format(chance);
  return `<tr>
    <th scope="row" class="player-column"><button class="player-cell" type="button" data-open="${escapeHtml(player.id)}">
      <span class="player-initials" aria-hidden="true">${escapeHtml(initials(player.name))}</span>
      <span><span class="player-name">${escapeHtml(player.name)}</span><span class="club-name">${escapeHtml(player.club)}</span><span class="compact-context">${escapeHtml(leagueLabel(player.league))} · ${escapeHtml(role[0])}</span></span>
    </button></th>
    <td class="league-name">${escapeHtml(leagueLabel(player.league))}</td>
    <td><span class="position" title="${escapeHtml(role[1])}" aria-label="${escapeHtml(role[1])}">${escapeHtml(role[0])}</span></td>
    <td class="num">${player.age == null ? "—" : integer.format(Math.floor(player.age))}</td>
    <td class="num" title="€${integer.format(player.current)}">${money(player.current)}</td>
    <td class="num"><span class="prob-cell"><span class="prob-track" aria-hidden="true"><i style="width:${100 * (chance ?? 0)}%"></i></span>${chanceLabel}</span></td>
    <td class="num ${gainClass(player.gain)}">${signed(player.gain)}
      <small class="gain-amount">${player.estimated >= player.current ? "+" : ""}${money(player.estimated - player.current)}</small></td>
    <td>${bookmark(player)}</td>
  </tr>`;
}

function renderCatalog() {
  const candidates = filtered();
  const minimum = $("min-gain").value;
  const order = $("order").value;
  const column = probabilityColumns[order] ?? probabilityColumns.up;
  const scorer = orderings[order] ?? (player => -(player[column.key] ?? -1));
  const records = candidates.filter(player => !minimum || (player.gain != null &&
    (minimum === "positive" ? player.gain > 0 : player.gain >= Number(minimum))));
  records.sort((a, b) => scorer(a) - scorer(b) || (b.gain ?? -Infinity) - (a.gain ?? -Infinity) ||
    a.name.localeCompare(b.name, "es"));
  $("probability-heading").textContent = column.label;
  $("probability-heading").title = column.description;
  const pages = Math.max(1, Math.ceil(records.length / PAGE_SIZE));
  state.page = Math.min(Math.max(state.page, 1), pages);
  const begin = (state.page - 1) * PAGE_SIZE;
  const end = Math.min(records.length, begin + PAGE_SIZE);
  const savedView = state.view === "guardados";
  $("catalog-title").textContent = savedView ? "Lista de seguimiento" : "Jugadores";
  $("result-count").textContent = integer.format(records.length) +
    (records.length === 1 ? " jugador coincide" : " jugadores coinciden");
  $("player-rows").innerHTML = records.slice(begin, end).map(player => rowMarkup(player, column.key)).join("");
  $("table-wrap").hidden = !records.length;
  $("pagination").hidden = !records.length;
  $("empty").hidden = Boolean(records.length);
  if (!records.length) {
    const noneSaved = savedView && !saved.size;
    const missingGain = Boolean(minimum && candidates.length);
    $("empty-title").textContent = noneSaved ? "Tu lista está vacía" :
      missingGain ? "Nadie alcanza la subida estimada mínima" : "Sin resultados";
    let description = "Prueba ampliando los rangos o cambia los filtros.";
    if (noneSaved) description = "Guarda jugadores con la estrella para volver a sus fichas.";
    if (missingGain) {
      const bestGain = candidates.reduce((best, player) => Math.max(best, player.gain ?? -Infinity), -Infinity);
      description = Number.isFinite(bestGain)
        ? "El mayor cambio estimado con los demás filtros es " + signed(bestGain) + "."
        : "Los jugadores que coinciden con los demás filtros no tienen una estimación de cambio.";
    }
    $("empty-description").textContent = description;
    $("empty-action").textContent = noneSaved ? "Explorar jugadores" : missingGain ? "Quitar subida mínima" : "Limpiar filtros";
    $("empty-action").dataset.action = noneSaved ? "explore" : missingGain ? "clear-gain" : "clear";
  }
  $("page-range").textContent = records.length ? `${integer.format(begin + 1)}–${integer.format(end)} de ${integer.format(records.length)}` : "";
  $("page-label").textContent = `${state.page} / ${pages}`;
  $("previous").disabled = state.page === 1;
  $("next").disabled = state.page === pages;
}

function stat(label, value) {
  return `<div class="stat-line"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`;
}

function metric(label, value, detail = "") {
  return `<div class="card metric"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong>
            ${detail ? `<small>${escapeHtml(detail)}</small>` : ""}</div>`;
}

function renderMethods() {
  const auditDate = $("method-cut").value;
  const test = data.historicalTests[auditDate];
  $("method-period").textContent = "Prueba de " + dateLabel(auditDate) + " a " + dateLabel(test.horizon) +
    (test.seasonalHoldout ? " · Corte de diciembre reservado para evaluar" : "");
  $("forecast-scope").textContent = "Plantillas y tasaciones de Transfermarkt para " + integer.format(data.players.length) +
    " jugadores en " + new Set(data.players.map(player => player.league)).size + " ligas, con corte al " +
    dateLabel(data.cutoff) + " y horizonte al " + dateLabel(data.horizon) + ".";
  $("forecast-history").textContent = data.schedule === "semiannual"
    ? "El modelo usa cortes de enero y julio, cada uno con 12 meses de rendimiento previo y 12 meses de resultados. " +
      integer.format(data.playersWithForm) + " jugadores del pronóstico tienen partidos enlazados en SofaScore. " +
      "En el entrenamiento, " + integer.format(data.trainWithForm) + " de " + integer.format(data.trainingRows) +
      " observaciones tienen rendimiento enlazado."
    : "El historial previo de tasación está disponible para " +
      integer.format(data.playersWithMom) + " jugadores. Las estadísticas deportivas recientes aún están en captura.";
  $("cohort-card").hidden = !test.affordableYouth;
  if (test.affordableYouth) {
    const slice = test.affordableYouth.direction;
    const groupText = "Subieron " + integer.format(slice.positive) + " de " + integer.format(slice.rows) +
      " jugadores del grupo (" + probability.format(slice.positive / slice.rows) + ").";
    const list = test.affordableYouth.shortlist;
    const rankingText = list ? " Entre los " + list.players + " primeros por aumento estimado en euros, " +
      list.raised + " subieron (" + probability.format(list.raised / list.players) + "). Su cambio mediano observado fue de " +
      money(list.median_gain_eur) + "." : "";
    const errorText = " El error medio del cambio estimado para el grupo fue de " +
      decimal.format(test.affordableYouth.magnitude.mae_pp) + " puntos porcentuales.";
    $("cohort-result").textContent = groupText + rankingText + errorText;
  }
  renderTest(test);
  const previousLeague = $("jump-league").value;
  $("jump-league").replaceChildren(new Option("Todas las ligas", ""),
    ...sorted(Object.keys(test.leagues), leagueLabel).map(code => new Option(leagueLabel(code), code)));
  if (Object.hasOwn(test.leagues, previousLeague)) $("jump-league").value = previousLeague;
  renderJumps();
}

function renderJumps() {
  const test = data.historicalTests[$("method-cut").value];
  const league = $("jump-league").value;
  $("jump-results").innerHTML = [["rise_25", "≥25%"], ["rise_50", "≥50%"], ["rise_100", "≥100%"]].map(([key, label]) => {
    const jump = test.jumps[key];
    const result = league ? jump.leagues[league] : jump;
    return `<tr><th scope="row">${label}</th>
      <td class="num">${integer.format(result.positives)} de ${integer.format(result.rows)}</td>
      <td class="num">${integer.format(result.top_hits)} de ${integer.format(result.top_n)}</td>
      <td class="num">${integer.format(result.point_hits)} de ${integer.format(result.point_alerts)}</td>
      <td class="num">${result.ap == null ? "—" : decimal.format(result.ap * 100) + "%"}</td></tr>`;
  }).join("");
}

function renderTest(data) {
  $("metric-grid").innerHTML = [
    metric("Jugadores evaluados", integer.format(data.seen), data.playersWithForm == null
      ? "Prueba posterior al entrenamiento" : integer.format(data.playersWithForm) + " con rendimiento de SofaScore"),
    metric("Precisión al marcar subidas", probability.format(data.precision), `${integer.format(data.found)} de ${integer.format(data.alerted)} marcados`),
    metric("Subidas detectadas", probability.format(data.recall), `${integer.format(data.found)} de ${integer.format(data.raised)} subidas reales`),
    metric("Error medio de magnitud", decimal.format(data.mae) + " pp", "Cambio estimado frente al real")
  ].join("");

  $("classifier-results").innerHTML = `<div class="stat-list">
    ${stat("Modelo elegido", models[data.classifier] || data.classifier)}
    ${stat("Entrenamiento", integer.format(data.trainPlayers) + " jugadores · " + integer.format(data.trainRows) + " filas")}
    ${stat("Umbral de probabilidad para marcar «Sube»", probability.format(data.threshold))}
    ${stat("Marcados que bajaron / mantuvieron su valor", integer.format(data.lowered) + " / " + integer.format(data.flat))}
    ${stat("Average precision (AP) · mayor es mejor", data.ap.toLocaleString("es-CL", {minimumFractionDigits: 3, maximumFractionDigits: 3}))}
    ${stat("Brier · menor es mejor", data.brier.toLocaleString("es-CL", {minimumFractionDigits: 3, maximumFractionDigits: 3}))}
  </div>`;
  $("regressor-results").innerHTML = `<div class="stat-list">
    ${stat("Modelo elegido", models[data.regressor] || data.regressor)}
    ${stat("Error mediano", decimal.format(data.medianError) + " pp")}
    ${stat("Cobertura observada del rango del 80%", probability.format(data.intervalCoverage))}
    ${data.marketReference == null ? "" : stat("Error del modelo de referencia de mercado", decimal.format(data.marketReference) + " pp")}
    ${stat("Error si se pronostica que el valor queda igual", decimal.format(data.noChangeReference) + " pp")}
    ${stat("Cortes de validación previos", data.validationCuts.map(dateLabel).join(" · "))}
  </div>`;
  $("league-results").innerHTML = sorted(Object.keys(data.leagues), leagueLabel).map(code => {
    const detail = data.leagues[code];
    return `<tr><td>${escapeHtml(leagueLabel(code))}</td>
      <td class="num">${integer.format(detail.rows)}</td><td class="num">${integer.format(detail.positive)}</td>
      <td class="num">${integer.format(detail.alerted)}</td><td class="num">${integer.format(detail.true_positive)}</td>
      <td class="num">${probability.format(detail.precision)}</td><td class="num">${probability.format(detail.recall)}</td></tr>`;
  }).join("");
}

function chart(player) {
  const max = Math.max(player.current ?? 0, player.estimated ?? 0, 1);
  const items = [["Tasación actual", player.current, ""], ["Estimado", player.estimated, "estimated"]];
  return items.map(([label, value, kind]) => `<div class="chart-row"><span>${label}</span>
    <div class="chart-track" aria-hidden="true"><i class="${kind}" style="width:${100 * (value ?? 0) / max}%"></i></div>
    <strong>${money(value)}</strong></div>`).join("");
}

function renderDetail(player) {
  const role = roleLabel(player.position)[1];
  const age = player.age == null ? "" : " · " + integer.format(Math.floor(player.age)) + " años";
  const team = escapeHtml(player.club) + " · " + escapeHtml(leagueLabel(player.league));
  const atCut = dateLabel(data.cutoff);
  const horizon = dateLabel(data.horizon);
  const nationalities = player.nationalities.length ? " · " + escapeHtml(player.nationalities.join(" / ")) : "";
  const related = data.players.filter(other => other.id !== player.id && other.position === player.position &&
    other.league === player.league &&
    (player.age == null || other.age == null || Math.abs(player.age - other.age) <= 4))
    .sort((a, b) => (b.up ?? 0) - (a.up ?? 0)).slice(0, 4);
  const relatedMarkup = related.length ? `<section class="detail-section"><h3>Otros perfiles de esta liga y posición</h3>
    <div class="related">${related.map(other => `<button type="button" data-open="${escapeHtml(other.id)}">${escapeHtml(other.name)}</button>`).join("")}</div></section>` : "";
  $("player-detail").innerHTML = `<article class="detail">
    <div class="detail-identity">
      <div class="player-initials" aria-hidden="true">${escapeHtml(initials(player.name))}</div>
      <div><h2 id="detail-title" tabindex="-1">${escapeHtml(player.name)}</h2>
      <p class="detail-meta">${team}<br>${escapeHtml(role)}${age}${nationalities}</p></div>
      ${bookmark(player)}
    </div>
    <p class="detail-date">Pronóstico del ${atCut} al ${horizon}</p>
    <div class="detail-highlights">
      ${metric("Prob. de subir", player.up == null ? "—" : probability.format(player.up), "De cualquier magnitud")}
      ${metric("Valor estimado", money(player.estimated))}
      ${metric("Cambio central", signed(player.gain))}
    </div>
    <section class="detail-section">
      <h3>Valor de mercado</h3>
      <p>Rango estimado del 80% · <strong>${money(player.lower)}–${money(player.upper)}</strong></p>
      ${chart(player)}
      <p>Valores en euros. El resultado del pronóstico se podrá observar al cierre del horizonte.</p>
    </section>
    ${data.schedule === "semiannual" ? `<section class="detail-section">
      <h3>Rendimiento en los últimos 12 meses</h3>
      <p>${player.matches12m == null ? "Sin partidos de SofaScore vinculados para este jugador en la ventana."
        : integer.format(player.matches12m) + " partidos · " + integer.format(player.minutes12m) + " minutos" +
          (player.rating12m == null ? "" : " · Nota media " + decimal.format(player.rating12m))}</p>
    </section>` : ""}
    <section class="detail-section">
      <h3>Probabilidad de una subida fuerte</h3>
      <p>Probabilidad de alcanzar cada subida en 12 meses. La ficha muestra por separado el cambio estimado.</p>
      <div class="prob-bands">
        ${[["Subir ≥25%", player.up25], ["Subir ≥50%", player.up50], ["Duplicar valor", player.up100]]
          .map(([label, value]) => `<div>${label}<strong>${value == null ? "—" : probability.format(value)}</strong></div>`).join("")}
      </div>
    </section>
    ${relatedMarkup}
  </article>`;
}

function openPlayer(id) {
  const player = directory.get(id);
  if (!player) return;
  renderDetail(player);
  if (!dialog.open) {
    dialog.showModal();
    dialog.scrollTop = 0;
  } else {
    dialog.scrollTop = 0;
    $("detail-title").focus();
  }
}

function toggleSaved(id) {
  const player = directory.get(id);
  if (!player) return;
  if (saved.has(id)) saved.delete(id);
  else saved.add(id);
  try { localStorage.setItem(SAVED_KEY, JSON.stringify([...saved])); } catch { /* File viewers can restrict storage. */ }
  updateSavedCount();
  if (state.view === "guardados" && !dialog.open) {
    renderCatalog();
    $("catalog-title").setAttribute("tabindex", "-1");
    $("catalog-title").focus();
  } else {
    for (const button of document.querySelectorAll("[data-save]")) {
      if (button.dataset.save !== id) continue;
      const isSaved = saved.has(id);
      const action = (isSaved ? "Quitar a " : "Guardar a ") + player.name;
      button.setAttribute("aria-pressed", isSaved);
      button.setAttribute("aria-label", action);
      button.title = action;
      button.textContent = isSaved ? "★" : "☆";
    }
  }
}

function updateSavedCount() {
  $("saved-count").textContent = saved.size;
  $("saved-count").hidden = !saved.size;
}

function switchView() {
  const route = location.hash.slice(1);
  state.view = ["explorar", "guardados", "metodologia"].includes(route) ? route : "explorar";
  state.page = 1;
  const isMethods = state.view === "metodologia";
  $("catalog-view").hidden = isMethods;
  $("methods-view").hidden = !isMethods;
  for (const link of document.querySelectorAll("[data-view-link]")) {
    if (link.dataset.viewLink === state.view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (isMethods) renderMethods();
  else renderCatalog();
}

function resetFilters() {
  for (const id of ["query","league","club","position","nationality","age-min","age-max","price-min","price-max","min-gain"]) $(id).value = "";
  refreshClubs();
  state.page = 1;
  renderCatalog();
}

$("method-cut").replaceChildren(...testDates.map(date => new Option(dateLabel(date),date)));
$("method-cut").addEventListener("change",renderMethods);
$("jump-league").addEventListener("change", renderJumps);
for (const id of ["query","league","club","position","nationality","age-min","age-max","price-min","price-max","min-gain","order"]) {
  const type = $(id).tagName === "INPUT" ? "input" : "change";
  $(id).addEventListener(type, () => {
    if (id === "league") refreshClubs();
    state.page = 1;
    renderCatalog();
  });
}
$("previous").addEventListener("click", () => { state.page--; renderCatalog(); });
$("next").addEventListener("click", () => { state.page++; renderCatalog(); });
$("reset").addEventListener("click", resetFilters);
$("empty-action").addEventListener("click", () => {
  const action = $("empty-action").dataset.action;
  if (action === "explore") location.hash = "explorar";
  else if (action === "clear-gain") {
    $("min-gain").value = "";
    renderCatalog();
    $("min-gain").focus();
  } else resetFilters();
});
dialog.addEventListener("click", event => {
  if (event.target !== dialog) return;
  const rect = dialog.getBoundingClientRect();
  if (event.clientX < rect.left || event.clientX > rect.right) dialog.close();
});
dialog.addEventListener("close", () => {
  if (state.view === "guardados") renderCatalog();
});
document.addEventListener("click", event => {
  const open = event.target.closest("[data-open]");
  const save = event.target.closest("[data-save]");
  if (open) openPlayer(open.dataset.open);
  if (save) toggleSaved(save.dataset.save);
});
window.addEventListener("hashchange", switchView);

refreshFilters();
updateSavedCount();
switchView();

