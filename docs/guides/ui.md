# Page and HTTP API

`tysirai ui` opens a page in the browser with the catalogs, the boards with your local runs,
the runs of the run store, the datasets and their local copies, and the literature tables. The
page reads everything from the HTTP API of TysirAI (`tysirai api`), which serves the same
functions as the command line (TYSIR decision 62).

```bash
pip install "tysirai[api]"      # or tysirai[ui], which also has the FiftyOne explorer
tysirai ui                      # starts the API on port 8000 if it does not run, opens the page
tysirai ui --port 8010          # another port
```

## 1. What the page shows

1. **Catalog**: models, datasets, protocols and boards, found by words and kind; the record of a
   dataset or a protocol.
2. **Boards**: each board, its models, and the local runs of each model on the protocols of the
   board. The published boards, with ranks and intervals, are on the Hub.
3. **Runs**: the runs of the run store, and the metrics of one run per group of datasets.
4. **Datasets**: the datasets of the catalogs, their terms, and the splits found locally by
   `tysirai data scan`.
5. **Literature**: the results that papers report on a topic, filtered by dataset, metric,
   status or words ([literature tables](https://tysirai.com/literature/)).
6. **Jobs**: start an evaluation (a board links each model without a local run to it) or any
   other long command, follow its log, see its result, cancel it.

The page shows no dataset image. The samples of a run are shown by the
[prediction explorer](explorer.md) (`tysirai runs show RUN`).

## 2. The HTTP API

`tysirai api` serves the API alone, for scripts and other programs.

```bash
tysirai api --port 8000
curl -H "Authorization: Bearer $(cat ~/.tysirai/api-8000.token)" http://localhost:8000/api/runs
```

1. Every call needs the token of the server, except `GET /api/health`. The token is made at
   start and written to `<home>/api-PORT.token` (`TYSIRAI_HOME`, default `~/.tysirai`), one
   file per port; it is removed when the server stops. The token is checked before a request
   body is read, and a body is at most 10 MB; a body without `Content-Length` (chunked) is
   refused with 411. The page gets it from the link that `tysirai ui` opens.
2. The endpoints and their arguments are described by `/api/openapi.json` (OpenAPI), which
   needs the token like every endpoint. The server has no `/docs` page: it would load its
   scripts from a CDN on the page that holds the token.
3. A wrong request gives 400, an unknown run, board or item 404, and a failure 500; the
   answer has `error`, the message of the command line, and `problems`.
4. Paths in a request (`validate`, `describe`, `render`) are paths on the machine of the server.
5. The long commands (evaluate, benchmark-latency, export, train, run, doctor, the `models`
   commands, data scan, runs merge, catalog refresh, leaderboard build, report) are jobs:

   ```bash
   T=$(cat ~/.tysirai/api-8000.token)
   curl -X POST -H "Authorization: Bearer $T" -H "Content-Type: application/json" \
     -d '{"name": "tysirai/CRNN-STR@v1", "protocol": "str/benchmark@v1", "limit": 100}' \
     http://localhost:8000/api/jobs/evaluate        # gives the job, with its id
   curl -H "Authorization: Bearer $T" http://localhost:8000/api/jobs/ID   # state, log, result
   curl -X DELETE -H "Authorization: Bearer $T" http://localhost:8000/api/jobs/ID
   ```

   The body has the arguments of the command, by their names in the API reference. A job runs
   in its own process, one at a time (`tysirai api --max-jobs N` runs N at
   once), and its folder `<home>/jobs/ID/` keeps its state and its
   log, so a job outlives a restart of the API. A cancelled evaluation keeps its saved batches
   and resumes from them when it is started again.
6. A `run` with `"stream": true` is a stream session: it does not wait for the other jobs, and
   it takes the live commands of `tysirai run --stream` (`pause`, `resume`, `cancel`,
   `set NODE.ARG VALUE`, `swap KEY VALUE`, the commands of the packs) by
   `POST /api/jobs/ID/commands` with `{"line": "pause"}`; their answers come in its log. The
   page shows these controls on the page of the session.

## 3. Another machine

The server listens on 127.0.0.1. When the runs and the data are on a GPU server, run the page
there and open it through an SSH tunnel:

```bash
# on the server
tysirai ui --remote             # prints the tunnel and the link with the token
# on your machine
ssh -N -L 8000:localhost:8000 USER@HOST
```

`tysirai api --host 0.0.0.0` opens the API to other machines of the network, with a warning:
the API speaks plain HTTP, so the token can be read on the network: prefer the SSH tunnel.
