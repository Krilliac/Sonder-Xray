# Sonder X-ray

Sonder X-ray is a native Windows x64 program (with a Linux build for CI) that
watches a running inference process from the outside and shows, page by page,
where each GGUF tensor lives right now: resident in RAM, on a large page,
locked, shared, or cold on disk. With `--hard-faults` it also charges every
page read from disk to the tensor and layer it belongs to. It needs no
instrumentation in the target: it reads the operating system's view of the
process.

It complements [Sonder Observatory](https://github.com/Krilliac/Sonder-Observatory),
which shows what Sonder Runtime and Sonder-Inference report about themselves.
X-ray reports what Windows and the hardware see, and serves it to Observatory
as one more live producer (role `system`).

## What it measures

| Signal | Source (Windows) | Needs admin |
|---|---|---|
| Model files the process maps | `VirtualQueryEx` + `GetMappedFileNameW` | no |
| Tensor map (name, layer, type, offset, size) | GGUF header of the mapped file | no |
| Per-page residency, large page, locked, shared, NUMA node | `QueryWorkingSetEx` | no |
| Page faults, working set, private bytes, pagefile | `GetProcessMemoryInfo` | no |
| GPU engine load per engine type, process VRAM and shared GPU memory | PDH `GPU Engine` and `GPU Process Memory` counters, DXGI adapter names | no |
| Hard page faults with the faulting address, charged to tensors | ETW kernel `MEMORY_HARD_FAULTS` (private system-logger session) | yes |

The process must be one the user can open with
`PROCESS_QUERY_INFORMATION | PROCESS_VM_READ` (your own processes; an
elevated target needs an elevated X-ray). X-ray never reads the weights in
the target's memory; it reads the GGUF header from disk.

A model loaded with `--no-mmap` (or `load_mode none`) has no file view, so
X-ray has nothing to map tensors onto; the console says so.

## Build

Windows (Visual Studio 2022 or newer, CMake 3.21+; the preset uses the newest one installed):

```powershell
cmake --preset msvc-release
cmake --build --preset msvc-release
ctest --preset msvc-release
# -> build\msvc\Release\sonder-xray.exe (static runtime, single file)
```

Linux:

```bash
cmake --preset linux-debug && cmake --build --preset linux-debug && ctest --preset linux-debug
```

CI builds the Windows executable on every push and uploads it as the
`sonder-xray-windows-x64` artifact.

## Use

```powershell
# Attach to sonder-infer.exe (default target), live view in the console,
# Observatory producer on http://127.0.0.1:11439
sonder-xray attach

# Attach through Sonder-Inference: finds the pid and links models to SI ids
sonder-xray attach --si http://127.0.0.1:11437
sonder-xray attach --si-ready-file C:\tmp\si.ready.json

# Any process that maps GGUF files (llama-server, ollama runners, ...)
sonder-xray attach --name llama-server
sonder-xray attach --pid 12345

# Hard faults per tensor (elevated shell)
sonder-xray attach --hard-faults

# One measurement as JSON, no server
sonder-xray attach --pid 12345 --once

# A model file's tensor map without any process
sonder-xray gguf D:\models\qwen2.5-coder-7b-q4_k_m.gguf
```

Options: `--interval MS` (default 1000), `--table-interval S` (default 60; how
often the per-tensor table is re-sent; a plain decimal number such as `60`,
`0.5` or `1e2`; 0 = no timed re-send, a value between 0 and 1 counts as 1; a
model's table is also re-sent once half of the main event ring, counting every
main-stream event, has been emitted since its last table began, with any `S`,
so a late subscriber's replay holds a complete table within the bound described
in [docs/EVENTS.md](docs/EVENTS.md); beyond that bound a table can be re-sent
every tick; with `0` on a quiet system a subscriber that joins with
`since=now` gets no table until main-stream traffic triggers that rule; there
is no `xray.tensors.changed` for that model in the tick that sends its table;
with `--hard-faults` the per-tensor fault totals ride in the table rows, and
`xray.faults.tensors` carries only the tensors whose totals rose),
`--listen HOST:PORT`, `--no-serve`,
`--token-file PATH` (required for a non-loopback `--listen`),
`--cors-origin ORIGIN` (repeatable; the Observatory dev, preview and Tauri
origins are allowed by default), `--si-token-file PATH`, `--duration S`,
`--quiet`, `--ascii`.

Every event about a mapping carries `mapping`, a number unique within one X-ray
run that identifies one view of one file (a re-map gets a new one;
`xray.model.unreadable` names no mapping and has none). Two models can share
a file name, so consumers key a model on the producer instance plus `mapping`.

With `--hard-faults`, faults are counted by the time they happened, from the
moment X-ray first sees a mapping. ETW delivers them up to about a second late;
a late fault still counts for its mapping while that mapping is at its address.
If the view went away in the meantime the fault is not counted: when another
view replaced it at the same address the fault is not charged to that view and
`xray.faults.sample` counts it in `dropped_before_seen`; when nothing is mapped
at the address any more it is ignored and not counted there.

The console view shows one shaded cell per layer (cold, under 25%, under
50%, under 90%, resident), the residency of each tensor group (attention,
FFN, norms, embeddings, output), large-page and locked bytes, GPU VRAM and
engine load, and hard faults when tracing is on.

## In Observatory

Add `http://127.0.0.1:11439` as a producer (base URL; discovery is at
`/.well-known/sonder-telemetry`). X-ray serves the Live producer protocol v1:
SSE and NDJSON streams, `Last-Event-ID` resume across its two sequence
streams (a malformed `Last-Event-ID` header or `last_event_id` query value is answered
with HTTP 400 `invalid_last_event_id`; a well-formed id from another instance replays
from the start of the retained window), keepalives, an exact-match CORS allowlist, loopback `Host`
header validation, optional bearer auth and
at most 8 subscribers. Events are listed in [docs/EVENTS.md](docs/EVENTS.md).

Run it next to Sonder-Inference on the same host: both use the host
monotonic clock, so Observatory merges their timelines.

Endpoints:

- `GET /.well-known/sonder-telemetry`: discovery
- `GET /v1/telemetry/sse`, `GET /v1/telemetry/ndjson`: event streams
- `GET /v1/xray/health`: target, linked models, tracing state
- `GET /v1/xray/models`: the full tensor map with current residency and fault counts per tensor

## Layout

| Path | What |
|---|---|
| `src/gguf.*` | GGUF v2/v3 header reader and tensor map (bounded, no weights read) |
| `src/probe.hpp`, `src/probe_win.cpp`, `src/probe_linux.cpp` | OS view of the target (Windows primary; Linux `/proc` pagemap for CI) |
| `src/faults_win.cpp` | ETW hard-fault tracer |
| `src/collector.*` | per-tick measurement, fault attribution, events |
| `src/telemetry.*`, `src/http_server.*` | envelopes, sequence streams, resume, HTTP producer |
| `src/si_link.*` | Sonder-Inference link (health `process.pid` and `models[].file`, or the ready file) |
| `src/console.*`, `src/main.cpp` | CLI and live console view |
| `tests/` | real-file mapping, collector logic, telemetry, real-socket HTTP tests |

## License

Apache-2.0, like the rest of the Sonder projects.
