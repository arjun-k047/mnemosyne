# mnemosyne-pg

Postgres 17 with pgvector 0.8.7 and pg_textsearch (BM25), run under rootless podman.
It is separate from any other local Postgres: its own container name, port and volume.

| Setting | Value |
|---|---|
| Container | `mnemosyne-pg` |
| Host port | `127.0.0.1:5433` (loopback only) |
| Data | named volume `mnemosyne-pgdata` |
| Memory limit | `--memory 2g` |
| `shared_buffers` | `256MB` |
| `shared_preload_libraries` | `pg_textsearch` |

The base image and the pg_textsearch zip are pinned by digest in the `Containerfile`.
To change the pg_textsearch version, pass both build args:
`--build-arg PG_TEXTSEARCH_VERSION=... --build-arg PG_TEXTSEARCH_SHA256=...`.

## Build

```sh
podman build -t localhost/mnemosyne-pg:pg17 infra/postgres
```

## Run

The superuser password is kept in a podman secret so it is not visible in
`podman inspect`. The same password goes into `DATABASE_URL` in the untracked `.env`.

```sh
openssl rand -hex 24 | podman secret create mnemosyne-pg-password -
podman run -d --name mnemosyne-pg \
  -p 127.0.0.1:5433:5432 \
  --memory 2g \
  -v mnemosyne-pgdata:/var/lib/postgresql/data \
  --secret mnemosyne-pg-password \
  -e POSTGRES_PASSWORD_FILE=/run/secrets/mnemosyne-pg-password \
  localhost/mnemosyne-pg:pg17
```

`DATABASE_URL` is a libpq connection URI for user `postgres`, host `127.0.0.1`, port `5433`,
database `postgres`, with the password from the secret above.

## Start after reboot

The restart policy is `no` by design, so the container stays stopped after a
reboot until it is started by hand:

```sh
podman start mnemosyne-pg
```

## Stop

```sh
podman stop mnemosyne-pg
```

## Check

```sh
podman exec mnemosyne-pg psql -U postgres -c 'SHOW shared_preload_libraries;'
```
