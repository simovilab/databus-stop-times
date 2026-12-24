# Project status

A snapshot of what works and what does not. Written 12 November 2026; branches checked
13 December 2026.

## In short

| Part | State |
|---|---|
| Record, check, build datasets, train, validate, registry | Built, tested, used on real MBTA and bUCR data |
| Studio (web and terminal) | All five planned phases done |
| Serving | **Parked** since 11 November. Prediction code is kept for training and validation; the publisher is frozen and the databus work (`feat/databus-sink`) paused |

**Branches.** Work happens on `develop`; `main` is untouched since the scaffold.
`feat/studio` is ahead of `develop` and holds Studio. Both matched their remote branches
when checked.

## Results

- **MBTA.** `xgb-live` on the full live frame: validation MAE 93.2 s. A route 222 model
  scored 73.8 s against 74.6 s for the global model on the same rows. `stoptimes-mbta` v1
  is published to SIMOVI's MLflow registry as `staging`.
- **bUCR.** The inferred-trips pipeline matches 97% of legs to the timetable.
  Cross-validated MAE is 52.1 s against 93.3 s for the timetable. The final model
  `xgb-live-bucr-final` is frozen locally and not yet published.

## Checked

By tests and by hand in a browser: registering data, building frames, diagnosis,
experiments and the training curve, the live-frame feature check, validation replays and
run pages, token mode, and the Docker image.

Last full test run: Studio 363 passed; train and core job events 336 passed, 15 skipped.
The web typecheck passes.

## Not verified

- Training through Studio on a real MBTA frame (only a synthetic one was driven).
- Typing a token on the sign-in screen.
- The Caddy and nginx setups, the backup command and token file ownership on Linux.
- Accessibility of pages that need data, and 200% zoom.
- The chart in four of the six colour palettes.
- The newer Studio web pages (agencies and static GTFS intake) and documentation pages, in
  a browser.

## Known problems

- **The validation API listens on every interface and its write routes need no sign-in.**
  This is the most serious open item.
- `random_state` in an experiment on a live frame likely collides with the seed.
- Promote, roll back and training from Studio refuse an MLflow registry, and promote and
  roll back have no audit log.
- Only XGBoost on a live frame reports a training curve.
- Studio must be served at the root of its address.
- Web app: datasets named `build` or `recorder` cannot be opened; build forms need a reload
  to show a new dataset; the **Run** button looks the same disabled; a feature group's
  count can include a missing feature; `/train/new` froze once and was not reproduced.
- The terminal diagnosis passes no schedule; recorder status shows no last flush.
- Building a live frame is slow, and `GET /api/runs/{id}/metrics` is not cached.
- `ruff` reports old errors in `packages/cli` and the diagnosis files.
- On MBTA route 1, 58% of trip IDs are missing from the schedule (one November schedule
  against July to November recordings).
- Two earlier result figures (31 s and 78.9 s) disagree and are not reconciled.
- The bUCR schedule's calendar ended on 27 November 2026.

## Next

1. Train on the real route 1 frame through Studio and confirm the result.
2. Test token sign-in by hand.
3. Decide when `feat/studio` merges into `develop`.
4. Close the validation API's open default.
5. View the new Studio pages in a browser.
6. Publish the bUCR model to MLflow.

Later ideas: a faster live frame build; curves, cross-validation and run comparison in
Studio; promotion on MLflow with an audit log; shadow comparison of a served model; the
bUCR ablation and MBTA no-trip-ID control; resuming serving; base-path support.
