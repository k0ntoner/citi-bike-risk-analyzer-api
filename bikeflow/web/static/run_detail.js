/* Run details: draws the charts prepared by the server and loads the ANALYZE_RAW station table. */
(function () {
  "use strict";

  var F = window.BikeFlowFormat;
  var TOP_STATIONS = 20;

  /* ------------------------------------------------------------------ charts */

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function drawCharts() {
    var source = document.getElementById("chart-data");
    if (!source || typeof window.Chart === "undefined") return;
    var specs = JSON.parse(source.textContent || "{}");
    var palette = [cssVar("--chart-1"), cssVar("--chart-2")];
    var text = cssVar("--muted");
    var grid = cssVar("--chart-grid");

    Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    Chart.defaults.color = text;

    document.querySelectorAll("canvas[data-chart]").forEach(function (canvas) {
      var spec = specs[canvas.getAttribute("data-chart")];
      if (!spec) return;
      var line = spec.type === "line";
      var datasets = spec.datasets.map(function (d, i) {
        var colour = palette[i % palette.length];
        return {
          label: d.label,
          data: d.data,
          backgroundColor: line ? colour : colour + "cc",
          borderColor: colour,
          borderWidth: line ? 2 : 0,
          borderRadius: line ? 0 : 3,
          pointRadius: line ? 2 : 0,
          tension: 0.25,
          maxBarThickness: 36,
        };
      });
      var valueAxis = { beginAtZero: true, grid: { color: grid }, ticks: { precision: 2 },
        title: { display: !!spec.y_title, text: spec.y_title } };
      var categoryAxis = { grid: { display: false }, title: { display: !!spec.x_title, text: spec.x_title },
        ticks: { autoSkip: !spec.horizontal, maxRotation: 50 } };
      new Chart(canvas, {
        type: line ? "line" : "bar",
        data: { labels: spec.labels, datasets: datasets },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: false,
          indexAxis: spec.horizontal ? "y" : "x",
          interaction: { mode: "index", intersect: false },
          plugins: {
            legend: { display: datasets.length > 1, position: "bottom", labels: { boxWidth: 12 } },
            tooltip: {
              callbacks: {
                label: function (ctx) {
                  var v = spec.horizontal ? ctx.parsed.x : ctx.parsed.y;
                  var shown = Number.isInteger(v) ? F.number(v) : F.number(v, 3);
                  return (datasets.length > 1 ? ctx.dataset.label + ": " : "") + shown;
                },
              },
            },
          },
          scales: spec.horizontal ? { x: valueAxis, y: categoryAxis } : { x: categoryAxis, y: valueAxis },
        },
      });
    });
  }

  /* ------------------------------------------------------------------ station table */

  function stationTable(block) {
    var tbody = block.querySelector('[data-role="rows"]');
    var showAll = block.querySelector('[data-role="show-all"]');
    var count = block.querySelector('[data-role="station-count"]');
    var buttons = block.querySelectorAll("[data-sort]");
    var rows = [];
    var sortKey = "departures";
    var expanded = false;

    function render() {
      var sorted = rows.slice().sort(function (a, b) {
        return b[sortKey] - a[sortKey] || String(a.station_id).localeCompare(String(b.station_id));
      });
      var visible = expanded ? sorted : sorted.slice(0, TOP_STATIONS);
      tbody.innerHTML = visible.map(function (s, i) {
        var where = s.in_network
          ? '<span class="tag">Our network</span>'
          : '<span class="tag" title="A New York station that appears only because a trip crossed the river">New York</span>';
        return "<tr><td class=\"muted\">" + (i + 1) + "</td><td><b>" + F.escapeHtml(s.station_name || "—") +
          '</b> <span class="muted small">' + F.escapeHtml(s.station_id) + "</span></td><td>" + where +
          '</td><td class="num">' + F.number(s.departures) + '</td><td class="num">' + F.number(s.arrivals) + "</td></tr>";
      }).join("") || '<tr><td colspan="5" class="empty">No stations.</td></tr>';
      showAll.hidden = rows.length <= TOP_STATIONS;
      showAll.textContent = expanded ? "Show top " + TOP_STATIONS : "Show all " + F.number(rows.length);
      buttons.forEach(function (b) { b.setAttribute("aria-pressed", String(b.getAttribute("data-sort") === sortKey)); });
    }

    buttons.forEach(function (button) {
      button.addEventListener("click", function () {
        sortKey = button.getAttribute("data-sort");
        render();
      });
    });
    showAll.addEventListener("click", function () {
      expanded = !expanded;
      render();
    });

    fetch(block.getAttribute("data-url"), { headers: { Accept: "application/json" } })
      .then(function (response) {
        if (!response.ok) throw new Error("HTTP " + response.status);
        return response.json();
      })
      .then(function (data) {
        rows = data;
        var ours = data.filter(function (s) { return s.in_network; }).length;
        count.textContent = F.number(data.length) + " station ids · " + F.number(ours) + " in our network";
        render();
      })
      .catch(function (error) {
        tbody.innerHTML = '<tr><td colspan="5" class="empty">Could not load the station table (' +
          F.escapeHtml(error.message) + ").</td></tr>";
      });
  }

  drawCharts();
  var block = document.getElementById("stations");
  if (block) stationTable(block);
})();
