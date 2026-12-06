/* Formatting helpers shared by the page scripts: New York local time, numbers, HTML escaping. */
(function () {
  "use strict";

  var ZONE = "America/New_York";
  var timeFormat = new Intl.DateTimeFormat("en-US", {
    timeZone: ZONE, hour: "2-digit", minute: "2-digit", hour12: false, timeZoneName: "short",
  });
  var dateTimeFormat = new Intl.DateTimeFormat("en-CA", {
    timeZone: ZONE, year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", hour12: false, timeZoneName: "short",
  });
  var numberFormat = new Intl.NumberFormat("en-US");

  /** "14:05 EST" for an ISO timestamp (UTC). */
  function localTime(iso) {
    return iso ? timeFormat.format(new Date(iso)) : "—";
  }

  /** "2026-12-06 14:05 EST" for an ISO timestamp (UTC). */
  function localDateTime(iso) {
    if (!iso) return "—";
    var parts = {};
    dateTimeFormat.formatToParts(new Date(iso)).forEach(function (p) { parts[p.type] = p.value; });
    var hour = parts.hour === "24" ? "00" : parts.hour;
    return parts.year + "-" + parts.month + "-" + parts.day + " " + hour + ":" + parts.minute + " " + parts.timeZoneName;
  }

  /** Integer with thousands separators; decimals for fractional values. */
  function number(value, decimals) {
    if (value === null || value === undefined) return "—";
    if (decimals) {
      return value.toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
    }
    return numberFormat.format(Math.round(value));
  }

  /** 0.237 -> "24%". */
  function percent(value) {
    if (value === null || value === undefined) return "—";
    var p = value * 100;
    if (p > 0 && p < 1) return "<1%";
    if (p < 100 && p > 99) return ">99%";
    return Math.round(p) + "%";
  }

  /** Text safe to put into innerHTML. */
  function escapeHtml(text) {
    return String(text === null || text === undefined ? "" : text).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  window.BikeFlowFormat = {
    localTime: localTime,
    localDateTime: localDateTime,
    number: number,
    percent: percent,
    escapeHtml: escapeHtml,
  };
})();
