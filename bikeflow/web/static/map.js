/* Risk map: loads GET /risk, draws one marker per station, shows details, weather and counts.
   The counts are toggle buttons that filter the markers by risk level. When the page has the
   what-if panel (BIKEFLOW_WHAT_IF_ENABLED), its sliders replace the forecast weather. */
(function () {
  "use strict";

  var F = window.BikeFlowFormat;
  var CENTER = [40.725, -74.045];
  var ZOOM = 13;
  var LEVEL_ORDER = { high: 3, medium: 2, low: 1 };
  var LEVEL_TEXT = { high: "High", medium: "Medium", low: "Low" };
  var CATEGORIES = ["high", "medium", "low", "inactive"];
  var WHAT_IF_DEBOUNCE_MS = 300;

  var el = {
    horizon: document.getElementById("horizon"),
    refresh: document.getElementById("refresh"),
    meta: document.getElementById("meta"),
    state: document.getElementById("state"),
    weather: document.getElementById("weather"),
    weatherMain: document.getElementById("weather-main"),
    weatherHours: document.getElementById("weather-hours"),
    weatherNote: document.getElementById("weather-note"),
    panel: document.getElementById("panel"),
    panelBody: document.getElementById("panel-body"),
    panelClose: document.getElementById("panel-close"),
    filterButtons: document.querySelectorAll("#summary [data-filter]"),
    filterStatus: document.getElementById("filter-status"),
    // What-if elements exist only when the mode is enabled.
    whatIf: document.getElementById("what-if"),
    whatIfToggle: document.getElementById("what-if-toggle"),
    whatIfClose: document.getElementById("what-if-close"),
    whatIfReset: document.getElementById("what-if-reset"),
    whatIfBanner: document.getElementById("what-if-banner"),
    whatIfBannerValues: document.getElementById("what-if-banner-values"),
    sliders: document.querySelectorAll("#what-if input[type=range]"),
  };
  var narrow = window.matchMedia("(max-width: 700px)");

  var map = L.map("map", { zoomControl: true }).setView(CENTER, ZOOM);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  }).addTo(map);

  var layer = L.layerGroup().addTo(map);
  var markers = {};       // station_id -> Leaflet marker
  var stations = {};      // station_id -> station of the last response
  var selectedId = null;
  var current = null;     // last successful response
  var requestNo = 0;
  var filter = {};        // active risk categories; none = show all
  var whatIf = null;      // { temperature_c, precipitation_mm, wind_speed_ms } or null for the forecast
  var liveWeather = null; // first hour of the last forecast (not what-if) response
  var debounceTimer = null;

  /* ------------------------------------------------------------------ loading */

  function riskUrl(minutes) {
    var params = [];
    if (minutes) params.push("minutes=" + encodeURIComponent(minutes));
    if (whatIf) {
      Object.keys(whatIf).forEach(function (key) {
        params.push(key + "=" + encodeURIComponent(whatIf[key]));
      });
    }
    return "/risk" + (params.length ? "?" + params.join("&") : "");
  }

  /* quiet: keep the map visible while loading (slider changes), only the meta line says so. */
  function load(minutes, quiet) {
    var no = ++requestNo;
    if (quiet && current) el.meta.textContent = "Recalculating…";
    else showLoading();
    el.refresh.disabled = true;
    var url = riskUrl(minutes);
    fetch(url, { headers: { Accept: "application/json" } })
      .then(function (response) {
        return response.json().catch(function () { return {}; }).then(function (body) {
          return { status: response.status, body: body };
        });
      })
      .then(function (result) {
        if (no !== requestNo) return;  // a newer request was started
        if (result.status === 200) {
          render(result.body);
          hideState();
        } else {
          showError(result.status, result.body && result.body.detail);
        }
      })
      .catch(function (error) {
        if (no === requestNo) showError(0, String(error));
      })
      .finally(function () {
        if (no === requestNo) el.refresh.disabled = false;
      });
  }

  function showLoading() {
    el.state.hidden = false;
    el.state.innerHTML =
      '<div class="state-card"><span class="spinner" aria-hidden="true"></span>' +
      "<p>Loading live station state and forecast…</p></div>";
    el.meta.textContent = "Loading forecast…";
  }

  function hideState() {
    el.state.hidden = true;
    el.state.innerHTML = "";
  }

  function showError(status, detail) {
    var html;
    if (status === 503) {
      html =
        "<h2>No trained models yet</h2>" +
        "<p>The forecast needs a completed pipeline run with trained models.</p>" +
        '<p><a class="btn btn-primary" href="/ui/runs">Go to runs and start the pipeline</a></p>';
    } else {
      var title = status === 502 ? "Live data unavailable" : "Could not load the forecast";
      if (status === 403) title = "What-if mode is disabled";
      html =
        "<h2>" + title + "</h2>" +
        "<p>" + F.escapeHtml(detail || "The server did not answer.") + "</p>" +
        '<p><button type="button" class="btn btn-primary" data-retry>Retry</button></p>';
    }
    el.state.hidden = false;
    el.state.innerHTML = '<div class="state-card" role="alert">' + html + "</div>";
    var retry = el.state.querySelector("[data-retry]");
    if (retry) retry.addEventListener("click", function () { load(selectedMinutes()); });
    el.meta.textContent = current ? "Showing the previous forecast." : "No forecast.";
  }

  /* ------------------------------------------------------------------ rendering */

  function render(data) {
    current = data;
    ensureHorizonOption(data.horizon_minutes);
    renderMeta(data);
    renderWeather(data);
    if (!data.what_if && data.weather && data.weather.length) {
      liveWeather = data.weather[0];
      if (!whatIf) setSliders(liveWeather);
    }
    renderWhatIfState(data);
    renderMarkers(data.stations);
    renderCounts(data.stations);
    applyFilter();
    // The open panel stays open even if its station is filtered out: it was chosen explicitly.
    if (selectedId && stations[selectedId]) openPanel(selectedId, false);
    else if (selectedId) closePanel();
  }

  function ensureHorizonOption(minutes) {
    var value = String(minutes);
    var exists = Array.prototype.some.call(el.horizon.options, function (o) { return o.value === value; });
    if (!exists) {
      var option = new Option(minutes + " min", value);
      el.horizon.add(option);
      var sorted = Array.prototype.slice.call(el.horizon.options).sort(function (a, b) { return a.value - b.value; });
      sorted.forEach(function (o) { el.horizon.add(o); });
    }
    el.horizon.value = value;
  }

  function renderMeta(data) {
    el.meta.innerHTML =
      "Generated " + F.escapeHtml(F.localTime(data.generated_at)) +
      " · next " + data.horizon_minutes + " min" +
      ' · models from <a href="/ui/runs/' + encodeURIComponent(data.run_id) + '">run #' + F.escapeHtml(data.run_id) + "</a>";
  }

  function category(s) {
    return s.status !== "active" || !s.risk_level ? "inactive" : s.risk_level;
  }

  function renderCounts(list) {
    var counts = { high: 0, medium: 0, low: 0, inactive: 0 };
    list.forEach(function (s) { counts[category(s)] += 1; });
    Object.keys(counts).forEach(function (key) {
      var node = document.querySelector('[data-count="' + key + '"]');
      if (node) node.textContent = F.number(counts[key]);
    });
  }

  function markerClass(s) {
    var classes = ["risk-marker"];
    if (s.status !== "active" || !s.risk_level) classes.push("risk-inactive");
    else {
      classes.push("risk-" + s.risk_level);
      if (s.risk_level !== "low") classes.push("dir-" + s.risk_direction);
    }
    if (!s.known_to_model) classes.push("unknown");
    if (s.station_id === selectedId) classes.push("selected");
    return classes.join(" ");
  }

  function markerLetter(s) {
    if (s.status !== "active" || !s.risk_level) return "×";
    if (s.risk_level === "low") return "";
    return s.risk_direction === "full" ? "F" : "E";
  }

  function riskText(s) {
    if (s.status !== "active" || !s.risk_level) return "inactive";
    if (s.risk_level === "low") return "low risk";
    return s.risk_level + " risk of " + s.risk_direction;
  }

  function icon(s) {
    return L.divIcon({
      className: "risk-icon",
      html: '<div class="' + markerClass(s) + '">' + markerLetter(s) + "</div>",
      iconSize: [22, 22],
      iconAnchor: [11, 11],
    });
  }

  function renderMarkers(list) {
    layer.clearLayers();
    markers = {};
    stations = {};
    list.forEach(function (s) {
      stations[s.station_id] = s;
      var level = s.status === "active" ? (LEVEL_ORDER[s.risk_level] || 0) : 0;
      var marker = L.marker([s.lat, s.lon], {
        icon: icon(s),
        title: s.name + " (" + s.station_id + "): " + riskText(s),
        keyboard: true,
        riseOnHover: true,
        zIndexOffset: level * 100,
      });
      marker.on("click", function () { openPanel(s.station_id, true); });
      markers[s.station_id] = marker;
    });
  }

  /* ------------------------------------------------------------------ risk filter */

  function filterActive() {
    return CATEGORIES.some(function (c) { return filter[c]; });
  }

  function isShown(s) {
    return !filterActive() || !!filter[category(s)];
  }

  function applyFilter() {
    var total = 0;
    var shown = 0;
    Object.keys(markers).forEach(function (id) {
      total += 1;
      var visible = isShown(stations[id]);
      if (visible) shown += 1;
      if (visible && !layer.hasLayer(markers[id])) layer.addLayer(markers[id]);
      else if (!visible && layer.hasLayer(markers[id])) layer.removeLayer(markers[id]);
    });
    var any = filterActive();
    Array.prototype.forEach.call(el.filterButtons, function (button) {
      var key = button.getAttribute("data-filter");
      var pressed = key === "all" ? !any : !!filter[key];
      button.setAttribute("aria-pressed", pressed ? "true" : "false");
    });
    el.filterStatus.textContent = any && current
      ? "Showing " + F.number(shown) + " of " + F.number(total) + " stations"
      : "";
  }

  function toggleFilter(key) {
    if (key === "all") filter = {};
    else filter[key] = !filter[key];
    applyFilter();
  }

  function renderWeather(data) {
    var hours = data.weather || [];
    if (!hours.length) {
      el.weather.hidden = true;
      return;
    }
    var first = hours[0];
    var title = el.weather.querySelector(".widget-title");
    if (title) title.textContent = data.what_if ? "Hypothetical weather (what-if)" : "Weather in the forecast";
    el.weather.classList.toggle("is-what-if", !!data.what_if);
    el.weatherMain.innerHTML =
      (data.what_if ? '<span class="tag what-if-tag">hypothetical</span>' : "") +
      '<span class="temp">' + F.number(first.temperature_c, 1) + " °C</span>" +
      '<span class="wx">' + F.number(first.precipitation_mm, 1) + " mm · " + F.number(first.wind_speed_ms, 1) + " m/s wind</span>";
    el.weatherHours.innerHTML = hours.map(function (h, i) {
      return "<li><span>" + F.escapeHtml(F.localTime(h.hour_start)) + (i === 0 ? " (now)" : "") +
        " · " + Math.round(h.minutes) + " min</span><span>" +
        F.number(h.temperature_c, 1) + "° · " + F.number(h.precipitation_mm, 1) + " mm · " +
        F.number(h.wind_speed_ms, 1) + " m/s</span></li>";
    }).join("");
    el.weatherNote.textContent = data.what_if
      ? "Values set with the what-if sliders, used for every hour instead of the forecast."
      : "One regional weather point (" + data.weather_latitude.toFixed(2) + ", " +
        data.weather_longitude.toFixed(2) + "): the same for all stations.";
    el.weather.hidden = false;
  }

  /* ------------------------------------------------------------------ station panel */

  function probability(label, value, kind) {
    var width = value === null || value === undefined ? 0 : Math.max(0, Math.min(1, value)) * 100;
    return '<div class="prob"><div class="prob-head"><span>' + label + "</span><b>" + F.percent(value) + "</b></div>" +
      '<div class="prob-bar ' + kind + '" role="presentation"><span style="--w:' + width.toFixed(1) + '%"></span></div></div>';
  }

  function stat(label, value) {
    return '<div class="stat"><dt>' + label + "</dt><dd>" + value + "</dd></div>";
  }

  function panelHtml(s) {
    var html =
      '<h2 id="panel-title">' + F.escapeHtml(s.name) + "</h2>" +
      '<p class="panel-sub">Station ' + F.escapeHtml(s.station_id) + " · reported " + F.escapeHtml(F.localTime(s.last_reported)) + "</p>" +
      '<dl class="panel-grid">' +
      stat("Bikes now", F.number(s.bikes_available)) +
      stat("Docks now", F.number(s.docks_available)) +
      stat("Capacity", F.number(s.capacity)) +
      "</dl>";

    if (s.status !== "active" || !s.risk_level) {
      return html + '<p class="panel-note"><b>Inactive:</b> the station is not renting or returning bikes now, so nothing is predicted for it.</p>';
    }

    var minutes = current ? current.horizon_minutes : "";
    var badgeClass = "risk-" + s.risk_level;
    var badgeText = s.risk_level === "low" ? "Low risk" : LEVEL_TEXT[s.risk_level] + " risk of " + s.risk_direction;
    html += '<p><span class="risk-badge ' + badgeClass + '">' + badgeText + "</span></p>";
    if (!s.known_to_model) {
      html += '<p class="panel-note"><b>New station:</b> the model has no history for it, so this is a network-average forecast.</p>';
    }
    if (current && current.what_if) {
      html += '<p class="panel-note"><b>What-if weather:</b> flows are computed for the weather set with the sliders, not the forecast.</p>';
    }
    html +=
      "<h3>Next " + minutes + " min</h3>" +
      '<dl class="panel-grid">' +
      stat("Departures", F.number(s.expected_departures, 1)) +
      stat("Arrivals", F.number(s.expected_arrivals, 1)) +
      stat("Bikes then", F.number(s.expected_bikes, 1)) +
      "</dl>" +
      probability("P(empty): no bikes left", s.p_empty, "empty") +
      probability("P(full): no free docks", s.p_full, "full") +
      '<p class="muted tiny">Expected values; probabilities assume random (Poisson) departures and arrivals around them.</p>';
    return html;
  }

  function openPanel(id, focus) {
    var s = stations[id];
    if (!s) return;
    var previous = selectedId;
    selectedId = id;
    // On a phone both are bottom sheets: the station panel replaces the what-if panel.
    if (focus && narrow.matches) setWhatIfOpen(false);
    el.panelBody.innerHTML = panelHtml(s);
    el.panel.hidden = false;
    [previous, id].forEach(function (key) {
      if (key && markers[key] && stations[key]) markers[key].setIcon(icon(stations[key]));
    });
    map.invalidateSize();
    if (focus) el.panel.focus();
  }

  function closePanel() {
    var previous = selectedId;
    selectedId = null;
    el.panel.hidden = true;
    if (previous && markers[previous]) {
      markers[previous].setIcon(icon(stations[previous]));
      var node = markers[previous].getElement();
      if (node) node.focus();
    }
    map.invalidateSize();
  }

  /* ------------------------------------------------------------------ what-if weather */

  function clamp(value, input) {
    var min = parseFloat(input.min);
    var max = parseFloat(input.max);
    var step = parseFloat(input.step) || 1;
    var rounded = Math.round(value / step) * step;
    return Math.max(min, Math.min(max, rounded));
  }

  function sliderValues() {
    var values = {};
    Array.prototype.forEach.call(el.sliders, function (input) {
      values[input.getAttribute("data-param")] = parseFloat(input.value);
    });
    return values;
  }

  function sliderLabel(input) {
    var value = parseFloat(input.value);
    var decimals = parseFloat(input.step) < 1 ? 1 : 0;
    return F.number(value, decimals) + " " + input.getAttribute("data-unit");
  }

  function updateSliderLabels() {
    Array.prototype.forEach.call(el.sliders, function (input) {
      var output = document.getElementById(input.id + "-value");
      var text = sliderLabel(input);
      if (output) output.textContent = text;
      input.setAttribute("aria-valuetext", text);
    });
  }

  /* Put the sliders on the given weather (clamped to the slider ranges) without loading. */
  function setSliders(weather) {
    if (!el.whatIf) return;
    Array.prototype.forEach.call(el.sliders, function (input) {
      var value = weather[input.getAttribute("data-param")];
      if (typeof value === "number") input.value = String(clamp(value, input));
    });
    updateSliderLabels();
  }

  function renderWhatIfState(data) {
    if (!el.whatIf) return;
    var active = !!data.what_if;
    el.whatIfBanner.hidden = !active;
    el.whatIfReset.disabled = !whatIf;
    el.whatIfToggle.classList.toggle("is-active", active);
    if (active && data.weather && data.weather.length) {
      var w = data.weather[0];
      el.whatIfBannerValues.textContent =
        F.number(w.temperature_c, 1) + " °C · " + F.number(w.precipitation_mm, 1) + " mm/h · " +
        F.number(w.wind_speed_ms, 1) + " m/s for the whole horizon; station state is live.";
    }
  }

  function setWhatIfOpen(open) {
    if (!el.whatIf) return;
    el.whatIf.hidden = !open;
    el.whatIfToggle.setAttribute("aria-expanded", open ? "true" : "false");
    el.weather.classList.toggle("what-if-open", open);
  }

  function onSliderInput() {
    updateSliderLabels();
    whatIf = sliderValues();
    el.whatIfReset.disabled = false;
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(function () { load(selectedMinutes(), true); }, WHAT_IF_DEBOUNCE_MS);
  }

  function resetWhatIf() {
    clearTimeout(debounceTimer);
    whatIf = null;
    if (liveWeather) setSliders(liveWeather);
    el.whatIfReset.disabled = true;
    load(selectedMinutes(), true);
  }

  function initWhatIf() {
    updateSliderLabels();
    Array.prototype.forEach.call(el.sliders, function (input) {
      input.addEventListener("input", onSliderInput);
    });
    el.whatIfToggle.addEventListener("click", function () {
      var open = el.whatIf.hidden;
      setWhatIfOpen(open);
      if (open && narrow.matches && !el.panel.hidden) closePanel();
      if (open) el.sliders[0].focus();
    });
    el.whatIfClose.addEventListener("click", function () {
      setWhatIfOpen(false);
      el.whatIfToggle.focus();
    });
    el.whatIfReset.addEventListener("click", resetWhatIf);
  }

  /* ------------------------------------------------------------------ controls */

  function selectedMinutes() {
    return current ? el.horizon.value : null;
  }

  el.horizon.addEventListener("change", function () { load(el.horizon.value); });
  el.refresh.addEventListener("click", function () { load(selectedMinutes()); });
  Array.prototype.forEach.call(el.filterButtons, function (button) {
    button.addEventListener("click", function () { toggleFilter(button.getAttribute("data-filter")); });
  });
  el.panelClose.addEventListener("click", closePanel);
  document.addEventListener("keydown", function (event) {
    if (event.key !== "Escape") return;
    if (el.whatIf && !el.whatIf.hidden && el.whatIf.contains(document.activeElement)) {
      setWhatIfOpen(false);
      el.whatIfToggle.focus();
    } else if (!el.panel.hidden) closePanel();
  });
  map.on("click", function () { if (!el.panel.hidden) closePanel(); });

  if (el.whatIf) initWhatIf();

  // On a phone the legend starts collapsed so it does not cover the map.
  var legend = document.querySelector(".legend details");
  if (legend && narrow.matches) legend.open = false;

  // First load without minutes: the server applies its default horizon.
  load(null);
})();
