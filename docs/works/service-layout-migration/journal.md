# Rocinante service layout — 2026-09-24

## Asked

Keep source under `~/Code` and active host deployment ownership under
`~/services/vproc`, preserving running processes, data, and schedules.

## Approach and decisions

- Back up private configuration and installed units under
  `~/.local/state/service-layout-migration/20260924/vproc`.
- Move canonical `.env` and installed units; retain original discovery paths
  through compatibility symlinks and source working directories.
- Retain live index/frame storage and indexed media paths; moving open LanceDB
  data would require a separate stopped-writer migration.
- Keep portable unit templates in source; host operations live in the service README.

## Validation

- Canonical symlinks, unchanged `.env` bytes, and mode `0600` verified.
- Both original service PIDs/start times and enabled/running states unchanged.
- Both read-only health endpoints returned HTTP 200 / `ok`; no inference/ingest.
- Relocated unit syntax passes `systemd-analyze --user verify`; Git whitespace
  checks pass. Only the user manager was reloaded; no service restart.

## Brain

Documented durable deployment/persistence boundaries in `docs/brain/architecture.md`.
