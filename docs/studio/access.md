# Access and settings

Studio is open on your own machine, or protected by tokens on a server.

## Two modes

| | Local mode (default) | Hosted mode |
|---|---|---|
| Turned on by | no tokens file | `STUDIO_TOKENS_FILE` |
| Sign-in | none; everyone is an operator | a token on every `/api` request |
| Can listen on | this machine only | any address |

## Tokens and roles

```bash
stoptimes studio token new --role operator --name alice
# <token> operator alice
```

Put one such line per person in the tokens file (`#` starts a comment) and `chmod 600` it.
Restart the API after editing it. A bad line stops start-up.

| Role | Can |
|---|---|
| `viewer` | Read everything (header and auth values are hidden) |
| `operator` | Also change things: register data, edit agencies and experiments, run jobs, promote models, start runs |

The rule is by request type: `GET` needs any token; everything else needs an operator. So a
viewer cannot use the feed **Check** button.

The web app asks for the token on a sign-in screen and forgets it when the tab closes. The
terminal UI reads `STUDIO_TOKEN`. API clients send `Authorization: Bearer <token>`. Tokens
never go in a URL.

Single sign-on, IP allow lists and rate limits belong in your reverse proxy.

## When the server downloads a URL

**Check** and **static GTFS from a URL** make the server fetch an address. Only `http` and
`https` are allowed, without credentials in the URL, with a time limit (300 s), a size
limit and at most 5 redirects. In hosted mode, private and local addresses are refused
unless `STUDIO_ALLOW_PRIVATE_FETCH=1`. Error messages show at most the host name.

## Environment variables

Restart the API after changing any of them.

| Variable | Default | Meaning |
|---|---|---|
| `STUDIO_HOST` | `127.0.0.1` | Listen address |
| `STUDIO_PORT` | `8020` | Port |
| `STUDIO_TOKENS_FILE` | unset | Tokens file; turns on hosted mode |
| `STUDIO_CORS_ORIGINS` | `http://localhost:3000` | Other web origins allowed to call the API |
| `STUDIO_MAX_HEAVY_JOBS` / `STUDIO_MAX_LIGHT_JOBS` | `1` / `2` | Jobs at once |
| `STUDIO_MAX_UPLOAD_MB` / `STUDIO_MAX_FETCH_MB` | `200` / `200` | Upload and download limits |
| `STUDIO_ALLOW_PRIVATE_FETCH` | unset | `1`: allow private addresses in hosted mode |
| `STUDIO_SPOOL_DIR` | unset | Recorder spool, to show its size |
| `STUDIO_WEB_DIR` | unset | Built web app to serve |
| `STUDIO_API_URL` / `STUDIO_TOKEN` | `http://localhost:8020` / unset | Used by the terminal UI |
| `STOPTIMES_HOME` | unset | Where Studio keeps its files (else `./artifacts`) |
| `STOPTIMES_REGISTRY` | see [Models](models.md#the-registry) | Model registry |
| `STOPTIMES_SOURCES` | `./examples/agencies` | Agency file directories; the first is written to |
| `STOPTIMES_TRACKING` | unset | MLflow server, used only when you ask |
| `NUXT_PUBLIC_API_BASE` | `http://localhost:8020` | Web app build setting; empty means same origin |
