# X-ray events (`sonder.xray.events/1`)

Every event uses the `sonder.observatory.event/1` envelope. `producer` is
`{name: "sonder-xray", role: "system", synthetic: false, instance_id: "xr-<12 hex>"}`
and `session_id` is `xrs-<same hex>`. Periodic `*.sample` events go to the
`samples` sequence stream (`producer.stream: "samples"`, ids `<instance>-s<n>`);
everything else is on the default stream.

When X-ray is linked to Sonder-Inference (`--si`), model events carry SI's
`model_instance_id` in the envelope and `si_model` in the attributes, so
Observatory can line them up with SI's own `model.load.*` and `kv.*` events.

Model files are reported by basename only (`model_file`); full paths stay on
the host.

## Models and mappings

A mapping is one view of one `.gguf` file at one address and file offset. Every
event about a mapping carries `model` (file stem), `model_file` (basename) and
`mapping`: an integer from 1, unique within one X-ray run (one producer
`instance_id`) and not reused in that run. X-ray assigns it when it first sees
the mapping. A re-map gets a new `mapping`: the same file mapped again after
`xray.model.unmapped`, and another file or another file offset at the same
address (reported as `xray.model.unmapped` of the old mapping, then
`xray.model.mapped` of the new one). `xray.model.unreadable` names no mapping and
carries no `mapping`.

Two mappings can share `model` and `model_file` (the same file at two offsets,
or two files with the same name in different folders), so a consumer keys a
model on the producer instance plus `mapping`, not on its name. The reset rules
below apply per key. A consumer that lists models by name can drop an unmapped
mapping from its list when a later `xray.model.mapped` with the same `model` and
`model_file` arrives.

## Default stream

| Event | When | Attributes |
|---|---|---|
| `xray.attached` | X-ray opened the target; repeated (see "Repeated state events") | `pid`, `process_name`, `platform` (`windows` / `linux`), `page_size`, `large_page_minimum` |
| `xray.fault_tracing` | hard-fault tracing was requested; repeated (see "Repeated state events"). X-ray sets the tracer before its first tick and never attaches one later. If the tracer stops during the run (its ETW session was stopped from outside, or its event consumer failed), X-ray sends `xray.fault_tracing` again at once with `unavailable: <reason>`, and tracing stays off for the rest of the run (see "When tracing stops mid-run"): so within one mapping, tables built before the stop can carry fault totals and tables built after it carry none | `pid`, `hard_fault_tracing` (`on`, or `unavailable: <reason>`) |
| `xray.model.mapped` | a `.gguf` file view appeared and its header parsed | `model` (file stem), `model_file`, `mapping`, `pid`, `file_bytes`, `view_bytes`, `view_offset`, `architecture`, `gguf_name`, `gguf_version`, `tensor_count`, `layer_count`, `data_offset`, `page_size`, optional `si_model`, `si_instance_id` |
| `xray.model.linked` | a mapped model was matched to a Sonder-Inference model later | same as `xray.model.mapped` (same `mapping`) |
| `xray.model.unmapped` | the view went away (model unloaded or evicted), or a different file (or the same file at another file offset) now occupies its address: that is reported as `xray.model.unmapped` for the old view, then `xray.model.mapped` (with a new `mapping`) for the new one | same as `xray.model.mapped` (the old `mapping`) |
| `xray.model.unreadable` | a `.gguf` view whose header did not parse (reported once per path). A tensor name longer than 256 bytes (the GGUF spec says 64) also makes the model unreadable | `model_file`, `reason` (no `mapping`) |
| `xray.model.tensors` | the tensor table of one mapping with each tensor's current residency (a keyframe), in chunks of at most 24 tensors in file order. Sent after the mapping's first successful measurement; again every `--table-interval` seconds (default 60; 0 = no timed re-send; when the interval is greater than 0, a clock reading earlier than the one at the last send counts as the interval having elapsed); and again whenever half of the main ring (4096 of its 8192 events) has gone by since the mapping's last keyframe began, counting every main-stream event. See "Ring bound" for when a ring replay holds a complete table. A model with no tensors sends none. A keyframe resets the change baseline: for that mapping there is no `xray.tensors.changed` in the tick that sends it, because the table carries the values (so a consumer that only follows `xray.tensors.changed`, as a 0.1.0 consumer does, will not see transitions that happen in a keyframe tick: they are in the table). In one tick, per mapping, the order is: `xray.faults.tensors`, then the table if one is due, then `xray.tensors.changed` (only when no table was sent) | `model`, `model_file`, `mapping`, `table_seq` (1 for the first send of a mapping, +1 per re-send; a new mapping starts again at 1), `part` (0-based), `parts`, `tensor_count`, `architecture`, `layer_count`, `file_bytes`, `si_model` (only when the model is linked to a Sonder-Inference model; the envelope then carries its `model_instance_id`), `tensors[]` of `{tensor, layer, group, type, bytes, resident_ratio}` plus, only while hard-fault tracing is on, `hard_faults_total` and `hard_fault_bytes_total` (the tensor's cumulative totals for this mapping when the table was built; 0 means traced and none; absent means tracing is off when the table was built, so the totals are unknown, even when an earlier table of the same mapping carried them; see "When tracing stops mid-run"). Every part repeats `model`, `model_file`, `mapping`, `tensor_count`, `architecture`, `layer_count`, `file_bytes` and (when linked) `si_model`, so that a subscriber whose replay no longer holds `xray.model.mapped` still has them. The view facts (`view_bytes`, `view_offset`, `gguf_name`, `gguf_version`, `data_offset`, `page_size`, `pid`, `si_instance_id`) are only in `xray.model.mapped` (and in `xray.model.linked` / `xray.model.unmapped`, which carry the same attributes). `layer` is -1 for tensors not named `blk.N.*`; `group` is `attn`, `ffn`, `norm`, `embd`, `output`, `ssm` or `other`; `resident_ratio` is 0 for a tensor with no measured pages, a zero-byte tensor or one outside the mapped view, which cannot be told apart from "not resident" |
| `xray.tensors.changed` | tensors whose residency moved by 5 points or more since their last report (or since the last keyframe, whichever is later: `from` is the value the consumer last received). At most 32 changes per event and at most 16 events per mapping per tick (512 tensors); the rest follow next tick. Entries are in scan order, not file order: the scan resumes after the last tensor reported and wraps, so tensors late in the file are not starved. A tensor's baseline is not reported on its first measurement; the table above carries the starting residency. Nothing is sent for a mapping in a tick that sends its keyframe, and nothing before its first successful measurement | `model`, `model_file`, `mapping`, `changes[]` of `{tensor, from, to}` (ratios 0..1) |
| `xray.faults.tensors` | only with `--hard-faults`, on this (default) stream. Change-only: an entry only for a tensor whose cumulative total rose since that tensor's last report, so `hard_faults` is at least 1; an entry is not re-sent once reported (later entries carry larger totals). At most 32 tensors per event and at most 16 events per mapping per tick (512 tensors); the rest follow next tick, the scan resuming after the last tensor reported. Sent in keyframe ticks too, before that tick's table parts. Totals are per mapping: a new `mapping` starts at 0, and within one mapping they do not go down. See "Which faults are counted". A consumer takes a tensor's totals from the newest complete table's rows and then the larger of that and any later entry | `model`, `model_file`, `mapping`, `tensors[]` of `{tensor, hard_faults, hard_faults_total, hard_fault_bytes_total}` (`hard_faults`: faults on that tensor since its previous report) |
| `xray.process.exited` | the target exited | `pid` |

## Samples stream (one per tick, default 1 s)

| Event | Attributes |
|---|---|
| `xray.residency.sample` | `model`, `model_file`, `mapping`, `total_bytes`, `resident_bytes`, `resident_ratio`, `large_page_bytes`, `locked_bytes`, `shared_bytes`, `numa[]` of `{node, bytes}` (resident bytes per NUMA node), `groups` (`{attn, ffn, norm, embd, output, ssm, other}` → resident ratio), `layer_count`, `layer_bucket`, `layers[]` (resident ratio per layer; when a model has more than 128 layers, each entry covers `layer_bucket` consecutive layers) |
| `xray.faults.sample` | only with `--hard-faults`: `model`, `model_file`, `mapping`, `hard_faults` and `hard_fault_bytes` (charged in this tick), `hard_faults_total`, `hard_fault_bytes_total`, `layer_bucket`, `layers_total[]` (cumulative faults per layer slot), `groups_total` (cumulative faults per group), `tracer_dropped` (faults the tracer could not queue, whole run), `dropped_before_seen` (faults inside a mapping X-ray knew of but stamped before X-ray first saw that mapping, so not charged; whole run, all mappings) |
| `xray.process.sample` | `pid`, `page_faults` (this tick, soft + hard), `page_faults_total`, `working_set_bytes`, `peak_working_set_bytes`, `private_bytes`, `pagefile_bytes` |
| `xray.gpu.sample` | Windows only: `pid`, `adapters[]` of `{luid, name, dedicated_total_bytes, process_dedicated_bytes, process_shared_bytes}`, `engines[]` of `{luid, engine, utilization}` (percent, summed over the process's engines of that type) |

## Which faults are counted

Each hard fault carries the time it happened (on Windows, the ETW event's
QueryPerformanceCounter timestamp). X-ray charges a fault by its address to the
mapping X-ray holds at that address, and only if the fault happened at or after
the moment X-ray first saw that mapping (the tick that first read a view list
containing it; for a mapping seen before the tracer was attached, the attach).
So:

- Faults from before X-ray first saw a mapping are not counted, including those
  of a view that was mapped before X-ray looked.
- Delivery can lag the fault by about a second (the Windows ETW session flushes
  its buffers about once a second), so a fault may arrive one tick late. A late
  fault is still charged to its mapping while that mapping is the one at its
  address. A late fault of a view that has gone away is dropped: it is not
  charged to a view that replaced it at the same address (that view was first
  seen after the fault), and an address no mapping covers is ignored.
  `dropped_before_seen` counts the faults dropped by the time rule.
- Faults delivered in time to a view that goes away in the same tick are charged
  to it and then go away with it: an unmapped mapping sends no further fault
  events. This includes faults that happen on a new view at the same address
  after the swap but before X-ray's next tick reads the views (their time is
  after the old mapping was seen), so the new mapping does not get them either.
- On Windows a fault's time is the ETW event's timestamp, not the `InitialTime` in
  its payload. If the event is logged when the disk read completes, a fault that
  began before X-ray first saw a view and completed after is counted for it.
- A view that is unmapped and mapped again at the same address, file and offset
  between two ticks is not seen as a re-map: it keeps its `mapping`, its totals
  and its first-seen time.

## When tracing stops mid-run

The tracer can stop while X-ray keeps running: on Windows, when its ETW session
is stopped from outside (another tool, or `logman stop`) or its event consumer
fails. X-ray notices it at the start of a tick and then, for the rest of the run:

- sends `xray.fault_tracing` with `hard_fault_tracing` `unavailable: <reason>`
  in that tick (and repeats that value, see "Repeated state events");
- sends no more `xray.faults.sample` or `xray.faults.tensors`. Faults delivered
  in that last tick are not reported;
- builds every later `xray.model.tensors` row without `hard_faults_total` and
  `hard_fault_bytes_total`.

So one mapping can have tables with totals (built while tracing was on) and,
after the stop, tables without them. In a table built after the stop, absent
means unknown, not 0 and not "unchanged": the totals the earlier tables carried
were true when those tables were built and nothing counts faults any more. A
consumer that follows "Rebuilding per-tensor state" gets this for free: once a
table without totals is the newest complete table, the mapping's fault totals
are unknown. Until that table arrives (up to `--table-interval` seconds, or
half a ring), the base table still shows the totals from before the stop, while
`xray.fault_tracing` already says `unavailable`; a consumer that must not show
such stale totals drops them when it receives `unavailable`.

## Ring bound

The ring rule is checked once per tick per mapping. A ring replay holds a
complete table of a mapping, its old table still retained when its new one
completes, while E + P <= 4097 (half the ring plus one), where P is that
mapping's own part count and E is every main-stream event emitted between two
of its checks: one tick's worth of main-stream events of any kind (other
mappings' table parts, `xray.tensors.changed` and `xray.faults.tensors` of
every mapping, `xray.model.mapped`, `linked`, `unmapped` and `unreadable`, and
the repeated state events). For a figure: per mapping a tick has at most 16
change events, 16 fault events and its `unmapped`, `mapped` and `linked`
(35), plus 2 repeated state events per tick. With T the table parts of all
mappings together, n the mappings, g the mappings that go away in the tick and
U the unreadable files first seen in it, the bound holds while
T + 35 n + g + U + 2 <= 4097: for one model and a tick with no unmapped views
and no unreadable files, up to 4,060 parts (97,440 tensors); for 4 models under
the same conditions, 3,955 parts in total.

Beyond the bound the rule is due at every check, so a mapping's table can be
re-sent every tick: traffic grows, and a replay may hold only an incomplete
table, so per-tensor values are unknown until a complete table is in the
replay; the values a consumer does rebuild are not wrong. A subscriber that
does not replay the ring has no complete table until the next keyframe. With
`--table-interval 0` on a quiet system (no main-stream traffic), the ring rule
does not fire, so a subscriber that joins with `since=now`, or that resets on a
gap, receives no table until main-stream traffic triggers the ring rule.

## Repeated state events

`xray.attached` and `xray.fault_tracing` carry process state that is sent
nowhere else, so they are repeated with the same attributes whenever half of
the main ring has gone by since they were last sent (at the start of a tick,
before any model's events). A consumer must treat a repeat as a statement of
the current state, not as a new attach. `xray.model.mapped` is not repeated
(consumers reset a mapping on it); the model facts a late subscriber needs ride
in every `xray.model.tensors` part instead (see that row for which fields).

## Rebuilding per-tensor state

Per-tensor values depend only on the default (main) stream; the samples stream
is not needed and cross-stream order does not matter. For each key (producer
instance plus `mapping`):

- Reset the mapping's per-tensor state on its `xray.model.mapped`, on its
  `xray.model.unmapped`, and on a gap in the main-stream sequence.
- A table is complete when every part of one `table_seq` of the mapping is
  present and the rows add up to `tensor_count`. The newest complete table is
  the base; changes and fault entries before it are dropped.
- Residency: the row's `resident_ratio`, then the `to` of each later
  `xray.tensors.changed` entry.
- Fault totals: the row's `hard_faults_total` / `hard_fault_bytes_total`
  (unknown when absent), then the larger of that and each later
  `xray.faults.tensors` entry.
- With no complete table, the mapping's per-tensor values are unknown.

## Meaning and limits

- "Resident" is the target's working set (Windows) or a present page-table
  entry (Linux). A page of the file can be in the OS standby cache without
  being in the working set; touching it is then a soft fault, not a disk read.
  Hard faults (ETW) are the disk reads.
- Weights offloaded to the GPU are copied out of the mapping at load time; the
  host pages of those tensors usually go cold afterwards. Cold GPU-layer
  tensors are therefore expected, and `xray.gpu.sample` shows the VRAM side.
- Residency is measured per page. A page shared by the end of one tensor and
  the start of the next counts for both.
- Tensor sizes come from the ggml type table; for a type X-ray does not know,
  the size is the distance to the next tensor (or to the end of the file).
