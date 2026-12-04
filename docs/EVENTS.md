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

## Default stream

| Event | When | Attributes |
|---|---|---|
| `xray.attached` | X-ray opened the target; repeated (see "Repeated state events") | `pid`, `process_name`, `platform` (`windows` / `linux`), `page_size`, `large_page_minimum` |
| `xray.fault_tracing` | hard-fault tracing was requested; repeated (see "Repeated state events"). The tracer is set before the first tick and never attached or removed mid-run, so within a mapping the table rows either always carry fault totals or never do | `pid`, `hard_fault_tracing` (`on`, or `unavailable: <reason>`) |
| `xray.model.mapped` | a `.gguf` file view appeared and its header parsed | `model` (file stem), `model_file`, `pid`, `file_bytes`, `view_bytes`, `view_offset`, `architecture`, `gguf_name`, `gguf_version`, `tensor_count`, `layer_count`, `data_offset`, `page_size`, optional `si_model`, `si_instance_id` |
| `xray.model.linked` | a mapped model was matched to a Sonder-Inference model later | same as `xray.model.mapped` |
| `xray.model.unmapped` | the view went away (model unloaded or evicted), or a different file (or the same file at another file offset) now occupies its address: that is reported as `xray.model.unmapped` for the old view, then `xray.model.mapped` for the new one | same as `xray.model.mapped` |
| `xray.model.unreadable` | a `.gguf` view whose header did not parse (reported once per path). A tensor name longer than 256 bytes (the GGUF spec says 64) also makes the model unreadable | `model_file`, `reason` |
| `xray.model.tensors` | the tensor table with each tensor's current residency (a keyframe), in chunks of at most 24 tensors in file order. Sent after the model's first successful measurement; again every `--table-interval` seconds (default 60; 0 = no timed re-send; when the interval is greater than 0, a clock reading earlier than the one at the last send counts as the interval having elapsed); for every new mapping; and again whenever half of the main ring (4096 of its 8192 events) has gone by since the model's last keyframe began, counting every main-stream event. A ring replay therefore holds a complete table of a model as long as the main-stream events of any one tick (every model's table parts, fault and change events, and mapping events) plus that model's own table parts stay within half the ring. Beyond that, or for a subscriber that does not replay the ring, there may be no complete table until the next keyframe, and per-tensor values are unknown until then. For a figure: the rule is checked once per tick per model, so a model's old table is still retained when its new one completes if E + P <= 4097 (half the ring plus one), where P is the model's own part count and E is every main event between two of its checks. E is at most the table parts of all other models + 35 per mapped model (16 change events, 16 fault events, and `unmapped`, `mapped`, `linked`) + 2 (the repeated state events). With T the table parts of all models together and n models, the bound holds while T + 35 n + 2 <= 4097: for one model, up to 4,060 parts (97,440 tensors); for 4 models, 3,955 parts in total. A model with no tensors sends none. A keyframe resets the change baseline: for that model there is no `xray.tensors.changed` in the tick that sends it, because the table carries the values (so a consumer that only follows `xray.tensors.changed`, as a 0.1.0 consumer does, will not see transitions that happen in a keyframe tick: they are in the table). In one tick, per model, the order is: `xray.faults.tensors`, then the table if one is due, then `xray.tensors.changed` (only when no table was sent) | `model`, `model_file`, `table_seq` (1 for the first send of a mapping, +1 per re-send; restarts at 1 for a new mapping), `part` (0-based), `parts`, `tensor_count`, `architecture`, `layer_count`, `file_bytes`, `si_model` (only when the model is linked to a Sonder-Inference model; the envelope then carries its `model_instance_id`), `tensors[]` of `{tensor, layer, group, type, bytes, resident_ratio}` plus, only while hard-fault tracing is on, `hard_faults_total` and `hard_fault_bytes_total` (the tensor's cumulative totals for this mapping when the table was built; 0 means traced and none; absent means tracing is off, so the totals are unknown). The model facts are repeated in every part so that a subscriber whose replay no longer holds `xray.model.mapped` still has them. `layer` is -1 for tensors not named `blk.N.*`; `group` is `attn`, `ffn`, `norm`, `embd`, `output`, `ssm` or `other`; `resident_ratio` is 0 for a tensor with no measured pages, a zero-byte tensor or one outside the mapped view, which cannot be told apart from "not resident" |
| `xray.tensors.changed` | tensors whose residency moved by 5 points or more since their last report (or since the last keyframe, whichever is later: `from` is the value the consumer last received). At most 32 changes per event and at most 16 events per model per tick (512 tensors); the rest follow next tick. Entries are in scan order, not file order: the scan resumes after the last tensor reported and wraps, so tensors late in the file are not starved. A tensor's baseline is not reported on its first measurement; the table above carries the starting residency. Nothing is sent for a model in a tick that sends its keyframe, and nothing before the model's first successful measurement | `model`, `model_file`, `changes[]` of `{tensor, from, to}` (ratios 0..1) |
| `xray.faults.tensors` | only with `--hard-faults`, on this (default) stream. Change-only: an entry only for a tensor whose cumulative total rose since that tensor's last report, so `hard_faults` is at least 1; nothing is ever re-sent. At most 32 tensors per event and at most 16 events per model per tick (512 tensors); the rest follow next tick, the scan resuming after the last tensor reported. Sent in keyframe ticks too, before that tick's table parts. Totals are per mapping: they restart at 0 when a model is mapped again, and never go down within one. Faults are counted from the first tick after a model is seen: hard faults are collected over the interval between two ticks and charged to the models that were mapped during it, so a model's faults from before its first tick (including a view that replaced another at the same address) are not counted, and faults on a view that went away stay with the old mapping. A consumer takes a tensor's totals from the newest complete table's rows and then the larger of that and any later entry | `model`, `model_file`, `tensors[]` of `{tensor, hard_faults, hard_faults_total, hard_fault_bytes_total}` (`hard_faults`: faults on that tensor since its previous report) |
| `xray.process.exited` | the target exited | `pid` |

## Samples stream (one per tick, default 1 s)

| Event | Attributes |
|---|---|
| `xray.residency.sample` | `model`, `model_file`, `total_bytes`, `resident_bytes`, `resident_ratio`, `large_page_bytes`, `locked_bytes`, `shared_bytes`, `numa[]` of `{node, bytes}` (resident bytes per NUMA node), `groups` (`{attn, ffn, norm, embd, output, ssm, other}` → resident ratio), `layer_count`, `layer_bucket`, `layers[]` (resident ratio per layer; when a model has more than 128 layers, each entry covers `layer_bucket` consecutive layers) |
| `xray.faults.sample` | only with `--hard-faults`: `model`, `model_file`, `hard_faults` and `hard_fault_bytes` (this tick), `hard_faults_total`, `hard_fault_bytes_total`, `layer_bucket`, `layers_total[]` (cumulative faults per layer slot), `groups_total` (cumulative faults per group), `tracer_dropped` |
| `xray.process.sample` | `pid`, `page_faults` (this tick, soft + hard), `page_faults_total`, `working_set_bytes`, `peak_working_set_bytes`, `private_bytes`, `pagefile_bytes` |
| `xray.gpu.sample` | Windows only: `pid`, `adapters[]` of `{luid, name, dedicated_total_bytes, process_dedicated_bytes, process_shared_bytes}`, `engines[]` of `{luid, engine, utilization}` (percent, summed over the process's engines of that type) |

## Repeated state events

`xray.attached` and `xray.fault_tracing` carry process state that is sent
nowhere else, so they are repeated with the same attributes whenever half of
the main ring has gone by since they were last sent (at the start of a tick,
before any model's events). A consumer must treat a repeat as a statement of
the current state, not as a new attach. `xray.model.mapped` is not repeated
(consumers reset a model on it); the model facts a late subscriber needs ride
in every `xray.model.tensors` part instead.

## Rebuilding per-tensor state

Per-tensor values depend only on the default (main) stream; the samples stream
is not needed and cross-stream order does not matter. For each model:

- Reset the model's per-tensor state on `xray.model.mapped`, on
  `xray.model.unmapped`, and on a gap in the main-stream sequence.
- A table is complete when every part of one `table_seq` is present and the
  rows add up to `tensor_count`. The newest complete table is the base;
  changes and fault entries before it are dropped.
- Residency: the row's `resident_ratio`, then the `to` of each later
  `xray.tensors.changed` entry.
- Fault totals: the row's `hard_faults_total` / `hard_fault_bytes_total`
  (unknown when absent), then the larger of that and each later
  `xray.faults.tensors` entry.
- With no complete table, the model's per-tensor values are unknown.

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
