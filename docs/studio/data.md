# Data

The Data area is where you register datasets, manage agency files, check data quality and
build the datasets that training uses. It lives under `/data` in the web app and has four
tabs: **Sources** (the dataset catalog), **Build**, **Agencies** and **Recorder**.

Every page here reads and writes the same things as the CLI, and long work runs as a
[job](jobs.md). Roles: a **viewer** can read everything on these pages; an **operator** can
also register, remove, build, edit agencies and run diagnoses. See [Access](access.md).

## The dataset catalog

The Sources tab lists every registered dataset with its kind (`observations`, `arrivals`,
`static` or `frame`), format, date range, row count and location. A dataset is a name in the
catalog that points at data on disk or in the object store. Replays and experiments refer to
data by that name.

Open a dataset to see its detail page:

- **Coverage.** Rows, first and last day, trips and routes seen, the share of usable
  timestamps and positions, and the number and width of gaps. A calendar or table view
  shows each day (days are UTC). For an observations dataset you can pick a static dataset
  to report how many trips match the schedule, and set the gap width in seconds (default
  300). Coverage is computed on demand and cached for five minutes per dataset and
  setting; the page says whether the figures are cached and how long they took.
- **Diagnosis.** See [Diagnosis](#diagnosis).

An operator can remove a dataset with the trash button. This removes the catalog entry
only. The server code never touches the data files.

CLI: `stoptimes data list`, `data inspect`, `data remove`.

!!! warning "Known limit"
    Datasets named `build` or `recorder` cannot be opened in the web app, because those
    names collide with the tab routes. Build forms may also need a page reload to list a
    dataset you registered a moment ago. Both are listed in [Status](../STATUS.md).

## Register a dataset

The **Register** button opens a form. An operator fills in a name, the agency (`source`),
and the kind. For `observations` you can also give the format, the feed
(`vehicle_position` or another observation kind), a column-mapping file for `avl_csv`, and an
optional start and end date for `archive_parquet`. The *overwrite* box replaces an existing
entry of the same name; without it, a taken name is refused.

For kinds `observations` and `arrivals` you give a **location**: a path on the server, an
`s3://` URI or a feed URL. The data is read from there and nothing is copied. The server
checks that a local path exists.

For kind `static` you choose one of three ways:

| Way | What happens |
|---|---|
| Server path | Same as above. The server only checks that the path exists. |
| Upload a zip | The browser sends the zip as the raw request body. The server stores it as `<uploads>/<name>.zip`, where `<uploads>` is `studio/uploads` under `STOPTIMES_HOME`. |
| From a URL | The server downloads the zip, stores it the same way, and registers it. The URL field has a Check button (see [Check a feed](#check-a-feed)). |

An upload or a download is checked before it is registered. The server reads only the
archive listing and extracts nothing. It refuses a file that is not a valid zip, has more
than 1000 members, declares more than 20 GiB uncompressed, or lacks a required GTFS table.
A failed check leaves nothing registered.

| Variable | Default | Limit |
|---|---|---|
| `STUDIO_MAX_UPLOAD_MB` | `200` | Largest zip accepted by upload. Larger bodies get HTTP 413. |
| `STUDIO_MAX_FETCH_MB` | `200` | Largest download the server makes from a URL. |

Downloads follow redirects (up to 5), time out after 10 s per read and 300 s in total, and
refuse URLs that contain credentials. In token mode the server also refuses addresses that
are not public (loopback, private, link-local) unless `STUDIO_ALLOW_PRIVATE_FETCH=1`; in
local mode private addresses are allowed.

CLI: `stoptimes data add`.

## Agencies

The Agencies tab lists the agency files: one `<name>.yaml` per agency that gives the time
zone and the URLs of the static GTFS and the GTFS-realtime feeds. Datasets, recorders and
replays refer to an agency by its name.

An operator can create, edit and delete agencies:

- **Where files go.** Files are written to the first entry of the sources search path:
  `STOPTIMES_SOURCES` if set, otherwise `./examples/agencies`. If that directory does not
  exist or is not writable, the page is read-only and says why.
- **Create and edit.** The form covers the name, time zone, holiday region, the three feed
  URLs, the two realtime formats (`auto`, `json` or `pb`), the poll interval, and the arrival
  radius, dwell and shape-threshold settings. The name is the file name and cannot change
  after creation. Writes are atomic, and creating a name that already exists is refused.
- **Strict validation.** The server accepts only the keys it knows and rejects any other
  with an `unknown key` error. Feed URLs must start with `http://` or `https://`, and the
  time zone must be an IANA name. Problems come back per field.
- **Keys the form does not show.** When you edit, the form starts from the whole file, so
  request `headers`, `auth` and `serving` pins survive a save unchanged. The server then
  rewrites the file as YAML, so comments and key order in a hand-written file are not
  kept, and empty values are dropped. A hand-written file that has extra keys is still
  rejected on save; remove those keys in the file first.
- **Viewers.** A viewer can read an agency, but the values under `headers` and `auth` come
  back as `***` and the form is not offered.
- **Delete.** The server refuses to delete an agency while any dataset uses it, and names
  up to ten of them.

### Check a feed

Next to each feed URL (and the zip URL in the register form) there is a **Check** button.
The server fetches the URL (operators only) and reports what it found; it stores nothing.

| Result | What it reports |
|---|---|
| GTFS-realtime (JSON or protobuf) | Counts of vehicle positions, trip updates and alerts, the header's age in seconds, and up to five sample route ids. |
| GTFS static zip | The tables found and any required tables missing. |
| Anything else | A plain statement that it is not recognised, with the HTTP status, content type and size. |

Messages name the host only, never the full URL, because a URL can carry a key.

## Diagnosis

On a dataset's page, an operator runs a diagnosis, which starts a `data.diagnose` job
(the same checks as `stoptimes diagnose`). For an observations dataset you can compare it
against a static dataset. The report is stored per dataset and shown on the page,
grouped by severity (`blocker`, `degraded`, `info`) with a verdict, a short explanation
and a recommendation for each finding. The page shows the latest stored report; running it
again replaces it. A diagnosis never fetches live feeds.

## Build

The Build tab has two forms. Each starts a [job](jobs.md) and writes its output under the
server's data folder as `<name>.parquet`, then registers it. Inputs are registered dataset
names, never paths. A taken name is refused unless you tick *overwrite*.

**Arrivals** (`data.arrivals`; CLI `stoptimes data arrivals`) derives the actual stop
arrivals from vehicle positions. You give the observations dataset, the static dataset, the
agency and the output name. The result is registered as kind `arrivals`.

**Training frame** (`data.frame`; CLI `stoptimes data frame`) builds the frame a model
trains on, registered as kind `frame`. It has two modes:

- *Plain.* You give an arrivals dataset, the number of stops ahead per row (1 to 100,
  default 5), and whether to keep rows with no matching arrival.
- *Live.* The serving features (19 of them) computed from vehicle positions plus one static
  feed, with the target taken from interpolated arrivals. You give **train days** as
  `START:END` (required) and optionally **validation days**, which must start after the
  training days end. Without validation days the frame is meant for a final fit on every
  day. You can cap the rows with *rows per day* (a random subsample, seeded by *seed*,
  default 42) and set the *arrival radius* in metres (default 30, as the validator counts an
  arrival; 0 takes the interpolated crossing only). Do not give an arrivals dataset in
  this mode, because arrivals come from the pings.

A live build writes a folder `<name>.parquet.assets/` next to the parquet, which training
reads. Keep the two together. Only one static feed is used. Pings of trips that are not in
that feed are skipped, and the job result reports how many under `skipped.unknown_trip_pings`.
Only pings that could belong to the requested days are counted: by `start_date`, or else by the
ping's local date (also the day before for pings earlier than 04:00).
A large share of skipped pings usually means the schedule does not cover the recording
period. Building a live frame is slow; see [Status](../STATUS.md).

## Recorder

The Recorder tab shows one card per recorder with its state and the age of its last poll.
It reads the status files that `stoptimes record` leaves in the status directory, and lists
every agency that has a file. If `STUDIO_SPOOL_DIR` is set, spool sizes also show. Studio
does not start or stop recorders; run `stoptimes record` as its own service. The cards
refresh every 15 seconds while the tab is open. If the `stoptimes.record` package is not
installed on the server, this tab fails with a 503.

The **Compact** form (operator only) starts a `record.compact` job (CLI
`stoptimes record compact`). Compaction moves recorded spool files into the object store as
daily archives. **A real run writes to the object store.** The form defaults to *Dry run*,
which lists what it would do and changes nothing; untick it and the button changes to
*Compact now*. Options are the feeds (`mbta_vp`, `bucr_navsat`; none means all), a since and
until date, the number of workers (1 to 64), the `mc` alias and the bucket. The S3 endpoint
and credentials are the server's own and cannot be set from the form. *Force* re-processes
leaves that are already compacted; routine runs do not need it.

## API routes

Roles are enforced for the whole API: in token mode every non-`GET` request needs an
operator token. `POST /api/sources/check` is a `POST`, so viewers cannot use it. See
[Access](access.md).

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/api/datasets` | viewer | List the catalog. |
| GET | `/api/datasets/{name}` | viewer | Detail and coverage. Query: `static`, `gap_threshold_s`. |
| GET | `/api/datasets/{name}/diagnosis` | viewer | The stored diagnosis, if any. |
| POST | `/api/datasets` | operator | Register by location. |
| PUT | `/api/datasets/{name}/file` | operator | Upload a static zip as the raw body. Query: `source`, `overwrite`. |
| POST | `/api/datasets/fetch` | operator | Download a static zip from a URL and register it. |
| DELETE | `/api/datasets/{name}` | operator | Remove the catalog entry only. |
| GET | `/api/data/options` | viewer | Choices for the forms (sources, datasets by kind, formats). |
| GET | `/api/recorders` | viewer | List recorders. |
| GET | `/api/recorders/{name}` | viewer | One recorder's status. |
| GET | `/api/sources` | viewer | List agencies (shared with the [validation API](validate.md)). |
| GET | `/api/sources/{name}` | viewer | One agency file; `headers` and `auth` hidden for viewers. |
| POST | `/api/sources` | operator | Create an agency file. |
| PUT | `/api/sources/{name}` | operator | Replace an agency file. |
| DELETE | `/api/sources/{name}` | operator | Delete an agency file. |
| POST | `/api/sources/check` | operator | Check a feed URL. |
| POST | `/api/jobs` | operator | Start `data.arrivals`, `data.frame`, `data.diagnose` or `record.compact`. |
