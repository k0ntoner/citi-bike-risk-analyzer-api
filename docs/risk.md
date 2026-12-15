# Risk forecast

`GET /risk` predicts, for every Jersey City / Hoboken station, its state
`minutes` from now (default `PREDICTION_HORIZON_MINUTES` = 30, at most 180) and
the risk that it is empty or full then. [Risk service](../bikeflow/service/risk_service.py) · [GBFS source](../bikeflow/service/gbfs_source.py) · [TRAIN](train.md)

## Inputs

| Input | Source | Notes |
|---|---|---|
| Flow models | TRAIN of the latest run with status `COMPLETED` | Loaded once per run and kept in memory; reloaded when a newer run completes. No such run → 503. |
| Station state | GBFS `station_information` + `station_status` | Our stations by `short_name` prefix, see [data notes](data-notes.md#gbfs-live-feed-2026-12). Cached 60 s. |
| Weather | Open-Meteo forecast API | The same point (40.73, −74.04), variables, units and preparation as the archive weather of training. Cached 15 min. |
| Calendar | `add_calendar_features` | The same function PROCESS uses: New York local hour, weekday, month, weekend, US federal holiday incl. observed. |

A failure of GBFS or of the weather forecast → 502.

## Calculation

1. **Horizon split.** The models predict the expected number of departures and
   arrivals of a station in one hour. The horizon [now, now + minutes] is split
   over the UTC hours it overlaps; each hour contributes its rate (with that
   hour's calendar features and weather) times the overlapped fraction of the
   hour. At 14:40 with 30 minutes: 1/3 of hour 14 and 1/6 of hour 15. The sum
   gives λ_dep and λ_arr. One batch per model predicts all stations × hours.
2. **Expected bikes.** bikes + λ_arr − λ_dep, clipped to [0, bikes + docks].
3. **Probabilities.** Arrivals A ~ Poisson(λ_arr) and departures D ~ Poisson(λ_dep)
   are taken as independent, so A − D has the Skellam distribution:
   - P(empty) = P(A − D ≤ −bikes)
   - P(full) = P(A − D ≥ docks)

   When a rate is 0 the difference is a single (negated) Poisson count, or 0 when
   both are 0; these cases are computed exactly (scipy's Skellam returns nan).
4. **Level.** From max(P(empty), P(full)): `low` below 0.2, `medium` below 0.5,
   `high` otherwise; `risk_direction` says which probability is larger (empty on
   a tie). Thresholds: `MEDIUM_RISK_THRESHOLD`, `HIGH_RISK_THRESHOLD`.

Stations that are not installed, or not renting or not returning bikes, are
returned with `status: inactive` and no prediction. Stations not in the training
data are predicted through the model's unknown-station path and flagged
`known_to_model: false`.

The response also lists the weather of each hour of the horizon, with the
minutes of the horizon in that hour, for the weather widget. `RiskService.forecast`
takes the weather as data, so a what-if mode can pass weather of its own.

## What-if weather

Behind `BIKEFLOW_WHAT_IF_ENABLED` (default `true`, set `false` to hide it; `create_app(what_if_enabled=...)`).
`GET /risk?temperature_c=2&precipitation_mm=8&wind_speed_ms=10` replaces the
forecast weather with these **constant values for every hour of the horizon**;
the weather forecast is not called. The station state is still the live GBFS
state, and the calendar features are those of now. The response has
`what_if: true` and its `weather` lists the given values.

| Parameter | Range | Unit |
|---|---|---|
| `temperature_c` | −30 … 45 | °C at 2 m |
| `precipitation_mm` | 0 … 50 | mm per hour |
| `wind_speed_ms` | 0 … 40 | m/s at 10 m |

All three or none → otherwise 422; out of range → 422. While the mode is
disabled any of them → **403** `what-if mode is disabled` (the endpoint exists,
the server just does not allow this use of it, so not 404).

The map then shows a "What if…" panel in the weather widget (a bottom sheet on
phones) with sliders for a narrower, everyday range (−15…35 °C, 0…10 mm/h,
0…15 m/s), initialised from the live weather of the current hour. While what-if
is active a banner says "What-if weather — not the forecast" and the weather
widget marks the values as hypothetical. Values outside the training weather are
extrapolated by the trees as the nearest seen weather.

## Assumptions and limits

- **State at the end of the horizon**, not "at any moment during it": a station
  that empties and refills within the horizon is not counted as empty.
- **Independent Poisson flows.** Real trips come in groups (commuter waves,
  rain), so the spread is underestimated and the probabilities are somewhat
  overconfident.
- **No capacity bounds within the horizon**: the Skellam difference ignores that
  departures stop at 0 bikes and arrivals at 0 docks; only expected bikes is clipped.
- **No rebalancing**: bikes moved by Citi Bike staff are not modelled.
- **Classic and e-bikes are not separated**: `num_bikes_available` counts both.
- **One weather point** for all stations, from the forecast model, while training
  used the archive (reanalysis) of the same point.
- Most `high` risks come from stations that are already empty or full now: with
  low flows (night, winter) the state rarely changes within 30 minutes.
