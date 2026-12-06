/* Run history: clickable rows and the "Start pipeline" button (POST /runs). */
(function () {
  "use strict";

  // A click anywhere on a row opens the run, like its #id link; Cmd/Ctrl-click
  // or the middle button opens it in a new tab. Links, buttons and text being
  // selected keep their own behaviour. Keyboard users use the #id link.
  function openRow(event) {
    var row = event.target.closest("tr.run-row");
    if (!row || event.target.closest("a, button, input, select, label")) return;
    if (event.type === "click" && String(window.getSelection())) return;
    if (event.type === "auxclick" && event.button !== 1) return;
    if (event.type === "auxclick" || event.metaKey || event.ctrlKey) {
      window.open(row.dataset.href, "_blank", "noopener");
    } else {
      window.location.href = row.dataset.href;
    }
  }
  document.addEventListener("click", openRow);
  document.addEventListener("auxclick", openRow);

  var button = document.getElementById("start-run");
  var message = document.getElementById("start-message");
  if (!button) return;

  function show(kind, html) {
    message.className = "alert " + kind;
    message.innerHTML = html;
    message.hidden = false;
  }

  /** Id of the active run from the 409 message ("... run 5 is still active ..."). */
  function activeRunId(detail) {
    var match = /run\D*(\d+)/i.exec(detail || "");
    return match ? match[1] : null;
  }

  button.addEventListener("click", function () {
    button.disabled = true;
    show("info", "Starting the pipeline…");
    fetch("/runs", { method: "POST", headers: { Accept: "application/json" } })
      .then(function (response) {
        return response.json().catch(function () { return {}; }).then(function (body) {
          return { status: response.status, body: body };
        });
      })
      .then(function (result) {
        if (result.status === 202 && result.body.id !== undefined) {
          window.location.href = "/ui/runs/" + encodeURIComponent(result.body.id);
          return;
        }
        if (result.status === 409) {
          var id = activeRunId(result.body.detail);
          show("error", "A run is already active." +
            (id ? ' <a href="/ui/runs/' + encodeURIComponent(id) + '">Open run #' + id + "</a>" : ""));
        } else {
          show("error", "Could not start the pipeline (HTTP " + result.status + ").");
        }
        button.disabled = false;
      })
      .catch(function (error) {
        show("error", "Could not start the pipeline: " + window.BikeFlowFormat.escapeHtml(String(error)));
        button.disabled = false;
      });
  });
})();
