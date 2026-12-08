"use strict";

const $ = (id) => document.getElementById(id);
const form = $("analysis-form");
const demo = JSON.parse($("example-data").textContent);
const companies = new Map(Object.entries(demo.companies));
const palette = ["#614dc1", "#087d77", "#a36814", "#356eb3", "#a74072", "#62712d"];
const pageSize = 10;
const dateFormat = new Intl.DateTimeFormat("en-US", {
  month: "short", day: "numeric", year: "numeric", timeZone: "UTC",
});
const canvas = $("cluster-map");
let result;
let members = [];
let page = 0;
let mapTargets = [];
let hoveredGroup = null;
let previousSource = form.elements.source.value;
let liveDates = [$("start").value, $("end").value];
let csvDates = ["", ""];
let stockDirectory;
let directoryRequest;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function groupColor(id) {
  return palette[(id - 1) % palette.length];
}

function groupName(id) {
  return `Cluster ${String(id).padStart(2, "0")}`;
}

function formatCorrelation(value) {
  return value == null ? "—" : value.toFixed(2);
}

function groupDot(id) {
  const dot = node("span", null, "cluster-dot");
  dot.style.setProperty("--group-color", groupColor(id));
  dot.setAttribute("aria-hidden", "true");
  return dot;
}

function updateThreshold() {
  $("threshold-value").textContent = Number($("threshold").value).toFixed(2);
}

function presetStart(period, through) {
  const end = new Date(through + "T00:00:00Z");
  const year = end.getUTCFullYear();
  if (period === "ytd") return `${year}-01-01`;
  const month = end.getUTCMonth() - Number(period);
  const lastDay = new Date(Date.UTC(year, month + 1, 0)).getUTCDate();
  return new Date(Date.UTC(year, month, Math.min(end.getUTCDate(), lastDay)))
    .toISOString().slice(0, 10);
}

function updateDatePresets() {
  const through = $("end").value;
  for (const button of $("date-presets").querySelectorAll("button")) {
    const active = through && $("start").value === presetStart(button.dataset.period, through);
    button.setAttribute("aria-pressed", String(Boolean(active)));
  }
}

function updateSource() {
  const source = form.elements.source.value;
  const isCsv = source === "csv";
  const isWatchlist = source === "watchlist";
  if (isCsv !== (previousSource === "csv")) {
    if (isCsv) liveDates = [$("start").value, $("end").value];
    else csvDates = [$("start").value, $("end").value];
    const [start, end] = isCsv ? csvDates : liveDates;
    $("start").value = start;
    $("end").value = end;
  }
  previousSource = source;
  $("index-help").hidden = source !== "index";
  $("watchlist-fields").hidden = !isWatchlist;
  $("tickers").disabled = !isWatchlist;
  $("tickers").required = isWatchlist;
  $("csv-fields").hidden = !isCsv;
  $("prices").disabled = !isCsv;
  $("prices").required = isCsv;
  $("date-help").hidden = !isCsv;
  $("start").required = !isCsv;
  $("end").required = !isCsv;
  $("run-error").hidden = true;
  updateDatePresets();
}

function searchKey(value) {
  return value.toUpperCase().replace(/[^\p{L}\p{N}]+/gu, "");
}

function companyKey(ticker) {
  return ticker.toUpperCase().replace(/\.([ABC])$/, "-$1");
}

function stockLabel(ticker) {
  const company = companies.get(companyKey(ticker));
  return company ? `${company} (${ticker})` : ticker;
}

function loadStockDirectory() {
  directoryRequest ??= fetch(form.dataset.directory)
    .then((response) => {
      if (!response.ok) throw new Error();
      return response.json();
    })
    .then((stocks) => {
      stockDirectory = stocks;
      for (const { ticker, company } of stocks) companies.set(companyKey(ticker), company);
    })
    .catch((error) => {
      directoryRequest = undefined;
      throw error;
    });
  return directoryRequest;
}

function chooseStock(ticker) {
  const selected = $("tickers").value.trim().split(/[,\s]+/).filter(Boolean);
  if (!selected.some((symbol) => searchKey(symbol) === searchKey(ticker))) {
    $("tickers").value = [...selected, ticker].join(", ");
  }
  $("stock-search").value = "";
  $("stock-matches").hidden = true;
  $("stock-status").textContent = `Added ${ticker}.`;
  $("stock-search").focus();
}

function showStockMatches() {
  const query = $("stock-search").value.trim();
  const words = query.split(/\s+/).map(searchKey).filter(Boolean);
  const list = $("stock-matches");
  list.replaceChildren();
  list.hidden = true;
  if (!words.length) return;
  const tickerQuery = words.join("");
  const matches = stockDirectory.flatMap(({ ticker, company }) => {
    const symbol = searchKey(ticker);
    const name = searchKey(company);
    if (symbol === tickerQuery) return [{ ticker, company, score: 0 }];
    if (symbol.startsWith(tickerQuery)) return [{ ticker, company, score: 1 }];
    if (words.every((word) => name.includes(word))) return [{ ticker, company, score: 2 }];
    return [];
  }).sort((left, right) => left.score - right.score || left.ticker.localeCompare(right.ticker)).slice(0, 7);
  $("stock-status").textContent = matches.length ? "" : "No matches in the current S&P 500.";
  for (const { ticker, company } of matches) {
    const item = node("li");
    const button = node("button");
    button.type = "button";
    button.append(node("strong", ticker), node("span", company));
    button.addEventListener("click", () => chooseStock(ticker));
    item.append(button);
    list.append(item);
  }
  list.hidden = !matches.length;
}

async function searchStocks() {
  $("stock-status").textContent = "";
  if (!$("stock-search").value.trim()) {
    $("stock-matches").hidden = true;
    return;
  }
  if (!stockDirectory) {
    $("stock-status").textContent = "Loading S&P 500 stocks…";
    try {
      await loadStockDirectory();
    } catch {
      if ($("stock-search").value.trim()) {
        $("stock-status").textContent = "Directory unavailable. Enter ticker symbols directly below.";
      }
      return;
    }
  }
  showStockMatches();
}

function groupOptions() {
  const options = [new Option("All tickers", "all")];
  for (const group of result.clusters) options.push(new Option(groupName(group.id), group.id));
  if (result.solitary.length) options.push(new Option("Unclustered", "solitary"));
  if (result.excluded.length) options.push(new Option("Excluded", "excluded"));
  $("member-filter").replaceChildren(...options);
}

function renderGroupPreview(preview, group) {
  const labels = group.members.slice(0, 3).map(({ ticker }) => node("span", stockLabel(ticker)));
  if (group.members.length > labels.length) {
    labels.push(node("span", `+${group.members.length - labels.length} more`));
  }
  preview.replaceChildren(...labels);
}

function renderGroups() {
  const buttons = result.clusters.map((group) => {
    const button = node("button", null, "cluster-button");
    button.type = "button";
    button.dataset.group = group.id;
    const label = node("span");
    const preview = node("small", null, "group-members");
    renderGroupPreview(preview, group);
    label.append(node("strong", groupName(group.id)), preview);
    const stats = node("span", formatCorrelation(group.correlation), "group-stats");
    stats.append(node("small", `${group.members.length} stocks`));
    button.append(groupDot(group.id), label, stats);
    button.setAttribute("aria-label", `${groupName(group.id)}, ${group.members.length} stocks, average correlation ${formatCorrelation(group.correlation)}`);
    button.addEventListener("click", () => selectGroup(String(group.id), true));
    return button;
  });
  $("cluster-list").replaceChildren(...buttons);
  $("groups-empty").hidden = Boolean(buttons.length);
  $("show-solitary").hidden = !result.solitary.length;
  $("show-solitary").textContent = `View ${result.solitary.length} unclustered ${result.solitary.length === 1 ? "stock" : "stocks"}`;
}

function renderMembers() {
  const scope = $("member-filter").value;
  const query = $("ticker-search").value.trim().toUpperCase();
  const matches = members.filter(({ ticker, group }) =>
    (scope === "all" || String(group) === scope) && stockLabel(ticker).toUpperCase().includes(query),
  );
  page = Math.min(page, Math.max(0, Math.ceil(matches.length / pageSize) - 1));
  const first = page * pageSize;
  const visible = matches.slice(first, first + pageSize);
  const rows = visible.map(({ ticker, group, correlation }) => {
    const row = node("tr");
    const label = node("td");
    if (typeof group === "number") {
      label.append(groupDot(group), groupName(group));
    } else {
      label.textContent = group === "solitary" ? "Unclustered" : "Excluded";
    }
    row.append(node("td", stockLabel(ticker)), label, node("td", formatCorrelation(correlation), "numeric"));
    return row;
  });
  if (!rows.length) {
    const row = node("tr");
    const cell = node("td", "No tickers match this filter.");
    cell.colSpan = 3;
    row.append(cell);
    rows.push(row);
  }
  $("member-rows").replaceChildren(...rows);
  $("table-status").textContent = matches.length
    ? `Showing ${first + 1}–${first + visible.length} of ${matches.length} tickers`
    : "0 tickers";
  $("prev-page").disabled = page === 0;
  $("next-page").disabled = first + visible.length >= matches.length;

  const cluster = result.clusters.find(({ id }) => String(id) === scope);
  if (cluster) {
    const { tickers, correlation } = cluster.strongest;
    $("member-summary").textContent =
      `Strongest pair · ${tickers.map(stockLabel).join(" and ")} (${formatCorrelation(correlation)})`;
  } else if (scope === "excluded") {
    $("member-summary").textContent = `Excluded for unavailable prices, fewer than ${result.overlap} usable returns, or no return variation.`;
  } else if (scope === "solitary") {
    $("member-summary").textContent = "Each of these stocks formed its own single-stock group.";
  } else {
    $("member-summary").textContent = "Search the universe or filter to a cluster.";
  }
}

function selectGroup(group, reveal = false) {
  $("member-filter").value = group;
  if (reveal) $("ticker-search").value = "";
  page = 0;
  for (const button of $("cluster-list").children) {
    button.setAttribute("aria-pressed", String(button.dataset.group === group));
  }
  $("show-solitary").setAttribute("aria-pressed", String(group === "solitary"));
  renderMembers();
  drawMap();
  if (reveal) $("members-title").scrollIntoView({ block: "nearest" });
}

function showResult(data) {
  result = data;
  hoveredGroup = null;
  canvas.style.cursor = "";
  members = [
    ...data.clusters.flatMap((group) => group.members.map((member) => ({ ...member, group: group.id }))),
    ...data.solitary.map((ticker) => ({ ticker, group: "solitary", correlation: null })),
    ...data.excluded.map((ticker) => ({ ticker, group: "excluded", correlation: null })),
  ].sort((left, right) => left.ticker.localeCompare(right.ticker));
  $("result-source").textContent = data.source;
  const formatDate = (value) => dateFormat.format(new Date(value));
  $("result-dates").textContent = `Prices ${formatDate(data.from)} – ${formatDate(data.through)}`;
  $("result-threshold").textContent = `Threshold ${formatCorrelation(data.threshold)}`;
  const windowNotes = [];
  if (data.requested_start && data.requested_end) {
    windowNotes.push(`Requested ${formatDate(data.requested_start)} – ${formatDate(data.requested_end)}`);
  } else if (data.requested_start) {
    windowNotes.push(`Requested from ${formatDate(data.requested_start)}`);
  } else if (data.requested_end) {
    windowNotes.push(`Requested through ${formatDate(data.requested_end)}`);
  }
  windowNotes.push(`${data.sessions} trading dates`, `Minimum ${data.overlap} shared returns${data.automatic_overlap ? " (auto)" : ""}`);
  if (data.sessions <= 30) windowNotes.push("Short samples can produce unstable correlations.");
  $("result-window-note").textContent = windowNotes.join(" · ");
  $("map-empty").textContent = data.analyzed === 1
    ? "One stock was analyzed. At least two stocks with enough overlapping prices are needed to form a cluster."
    : "No multi-stock clusters in this window. Try a lower threshold or choose more stocks.";
  $("metric-analyzed").textContent = data.analyzed;
  $("metric-coverage").textContent = `Of ${data.requested} requested · ${data.excluded.length} excluded`;
  $("metric-clusters").textContent = data.clusters.length;
  $("metric-solitary").textContent = data.solitary.length;
  $("metric-correlation").textContent = formatCorrelation(data.correlation);
  $("ticker-search").value = "";
  groupOptions();
  renderGroups();
  selectGroup("all");
  if (data !== demo && !stockDirectory) {
    loadStockDirectory().then(() => {
      if (result !== data) return;
      for (const [index, preview] of [...$("cluster-list").querySelectorAll(".group-members")].entries()) {
        renderGroupPreview(preview, data.clusters[index]);
      }
      renderMembers();
    }).catch(() => {
      // Results remain usable with ticker symbols if the directory is unavailable.
    });
  }
}

function circle(context, x, y, radius) {
  context.beginPath();
  context.arc(x, y, radius, 0, Math.PI * 2);
}

function mapGroup(context, group, x, y, radius, featured) {
  const color = groupColor(group.id);
  circle(context, x, y, radius);
  context.fillStyle = color + (featured ? "29" : "13");
  context.fill();
  context.strokeStyle = color + (featured ? "cf" : "55");
  context.lineWidth = featured ? 2 : 1;
  context.stroke();
  const count = group.members.length;
  if (count <= 10) {
    const ringSize = count > 4 ? count - 1 : count;
    const positions = new Map();
    group.members.forEach(({ ticker }, index) => {
      const angle = index * 2 * Math.PI / ringSize - Math.PI / 2 + group.id * 0.4;
      const distance = index === ringSize ? 0 : radius * (count <= 2 ? 0.42 : 0.66);
      positions.set(ticker, [x + Math.cos(angle) * distance, y + Math.sin(angle) * distance]);
    });
    context.lineWidth = 1;
    context.strokeStyle = color + "83";
    context.beginPath();
    for (const [left, right] of group.links) {
      context.moveTo(...positions.get(left));
      context.lineTo(...positions.get(right));
    }
    context.stroke();
    for (const [dotX, dotY] of positions.values()) {
      circle(context, dotX, dotY, 4.5);
      context.fillStyle = color;
      context.fill();
      context.strokeStyle = "#ffffff";
      context.stroke();
    }
  } else {
    context.fillStyle = color;
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.font = "750 22px system-ui, sans-serif";
    context.fillText(count, x, y);
  }
  context.fillStyle = color;
  context.font = "750 12px system-ui, sans-serif";
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillText(groupName(group.id), x, y + radius + 15);
}

function drawMap() {
  if (!result) return;
  const { width, height } = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width * pixelRatio);
  canvas.height = Math.round(height * pixelRatio);
  const context = canvas.getContext("2d");
  if (!context) return;
  context.scale(pixelRatio, pixelRatio);
  mapTargets = [];
  const groups = result.clusters.slice(0, width >= 520 ? 6 : 4);
  $("map-empty").hidden = Boolean(groups.length);
  $("map-wrap").nextElementSibling.hidden = !groups.length;
  const mapHint = $("map-title").nextElementSibling;
  mapHint.textContent = groups.length < result.clusters.length
    ? `Showing the ${groups.length} largest groups. Use the breakdown to see all clusters.`
    : "Select a group to explore its members.";
  if (!groups.length) return;

  const columns = groups.length > 4 ? 3 : Math.min(groups.length, 2);
  const rows = Math.ceil(groups.length / columns);
  const cellWidth = width / columns;
  const cellHeight = height / rows;
  const selected = $("member-filter").value;
  groups.forEach((group, index) => {
    const row = Math.floor(index / columns);
    const rowCount = Math.min(columns, groups.length - row * columns);
    const x = width / 2 + ((index % columns) - (rowCount - 1) / 2) * cellWidth * 0.85;
    const y = (row + 0.45) * cellHeight;
    const relativeSize = Math.sqrt(group.members.length / groups[0].members.length);
    const radius = Math.min(cellWidth * 0.27, cellHeight * 0.33, 28 + 26 * relativeSize);
    mapGroup(context, group, x, y, radius, group.id === hoveredGroup || String(group.id) === selected);
    mapTargets.push({ id: group.id, x, y, radius });
  });
}

function hitGroup(event) {
  const { left, top } = canvas.getBoundingClientRect();
  return mapTargets.find(({ x, y, radius }) =>
    Math.hypot(event.clientX - left - x, event.clientY - top - y) <= radius,
  );
}

function csvCell(value) {
  let text = String(value ?? "");
  if (typeof value === "string" && /^[\s]*[=+@-]|^[\t\r\n]/.test(text)) text = "'" + text;
  return '"' + text.replaceAll('"', '""') + '"';
}

function downloadCsv(name, rows) {
  const content = rows.map((row) => row.map(csvCell).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob(["\uFEFF", content], { type: "text/csv;charset=utf-8" }));
  const link = node("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

form.addEventListener("change", (event) => {
  if (event.target.name === "source") updateSource();
});
form.addEventListener("invalid", (event) => {
  const details = event.target.closest("details");
  if (details) details.open = true;
}, true);
$("date-presets").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-period]");
  if (!button) return;
  const through = $("end").value || $("end").defaultValue;
  $("start").value = presetStart(button.dataset.period, through);
  $("end").value = through;
  updateDatePresets();
});
$("start").addEventListener("input", updateDatePresets);
$("end").addEventListener("input", updateDatePresets);
$("stock-search").addEventListener("input", searchStocks);
$("stock-search").addEventListener("focus", () => {
  if (stockDirectory) showStockMatches();
});
$("stock-search").addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    if (!$("stock-matches").hidden) $("stock-matches").querySelector("button")?.click();
  }
  if (event.key === "Escape") $("stock-matches").hidden = true;
});
document.addEventListener("focusin", (event) => {
  if (event.target !== $("stock-search") && !$("stock-matches").contains(event.target)) {
    $("stock-matches").hidden = true;
  }
});
$("threshold").addEventListener("input", updateThreshold);
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const data = new FormData(form);
  $("analysis-controls").disabled = true;
  $("load-demo").disabled = true;
  $("run-error").hidden = true;
  $("run-label").textContent = "Running analysis…";
  $("run-status").textContent = data.get("source") === "index"
    ? "Downloading S&P 500 prices. This can take a few minutes."
    : "Preparing prices and finding clusters…";
  try {
    const response = await fetch(form.action, { method: "POST", body: data });
    if (response.status === 413) throw new Error("Use a CSV smaller than 20 MB.");
    if (!response.headers.get("content-type")?.includes("application/json")) {
      throw new Error("The analysis did not finish. Check the app is running and try again.");
    }
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "The analysis did not finish.");
    showResult(payload);
    $("run-status").textContent = `Analysis complete. ${payload.analyzed} stocks analyzed.`;
    if (window.matchMedia("(max-width: 675px)").matches) {
      $("results").scrollIntoView({ block: "start" });
    }
  } catch (error) {
    $("run-status").textContent = "";
    $("run-error").textContent = error instanceof TypeError
      ? "Could not reach the app. Check that it is running and try again."
      : error.message;
    $("run-error").hidden = false;
  } finally {
    $("analysis-controls").disabled = false;
    $("load-demo").disabled = false;
    $("run-label").textContent = "Run analysis";
  }
});

$("load-demo").addEventListener("click", () => {
  showResult(demo);
  $("run-error").hidden = true;
  $("run-status").textContent = "Demo loaded.";
});
$("open-method").addEventListener("click", () => $("method-dialog").showModal());
$("show-solitary").addEventListener("click", () => selectGroup("solitary", true));
$("member-filter").addEventListener("change", (event) => selectGroup(event.target.value));
$("ticker-search").addEventListener("input", () => {
  page = 0;
  renderMembers();
});
$("next-page").addEventListener("click", () => {
  page++;
  renderMembers();
});
$("prev-page").addEventListener("click", () => {
  page--;
  renderMembers();
});
$("export-results").addEventListener("click", () => {
  const header = ["Ticker", "Group", "Average correlation with peers", "Source", "Requested from", "Requested through", "Prices from", "Prices through", "Trading dates", "Threshold", "Minimum shared returns"];
  const rows = members.map(({ ticker, group, correlation }) => [
    ticker, typeof group === "number" ? groupName(group) : group === "solitary" ? "Unclustered" : "Excluded",
    correlation, result.source, result.requested_start, result.requested_end,
    result.from, result.through, result.sessions, result.threshold, result.overlap,
  ]);
  downloadCsv(`equity-clusters-${result.through}.csv`, [header, ...rows]);
});
$("csv-template").addEventListener("click", () => {
  downloadCsv("adjusted-prices-template.csv", [
    ["Date", "AAA", "BBB"], ["2024-01-02", 100, 50], ["2024-01-03", 102, 51],
    ["2024-01-04", 101, 50.5], ["2024-01-05", 104, 52],
  ]);
});
canvas.addEventListener("pointermove", (event) => {
  const group = hitGroup(event)?.id ?? null;
  canvas.style.cursor = group == null ? "" : "pointer";
  if (group !== hoveredGroup) {
    hoveredGroup = group;
    drawMap();
  }
});
canvas.addEventListener("pointerleave", () => {
  hoveredGroup = null;
  canvas.style.cursor = "";
  drawMap();
});
canvas.addEventListener("click", (event) => {
  const group = hitGroup(event);
  if (group) selectGroup(String(group.id), true);
});

new ResizeObserver(drawMap).observe(canvas);
updateSource();
updateThreshold();
showResult(demo);
