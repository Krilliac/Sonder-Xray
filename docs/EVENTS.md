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
| `xray.attached` | X-ray opened the target | `pid`, `process_name`, `platform` (`windows` / `linux`), `page_size`, `large_page_minimum` |
| `xray.fault_tracing` | hard-fault tracing was requested | `pid`, `hard_fault_tracing` (`on`, or `unavailable: <reason>`) |
| `xray.model.mapped` | a `.gguf` file view appeared and its header parsed | `model` (file stem), `model_file`, `pid`, `file_bytes`, `view_bytes`, `view_offset`, `architecture`, `gguf_name`, `gguf_version`, `tensor_count`, `layer_count`, `data_offset`, `page_size`, optional `si_model`, `si_instance_id` |
| `xray.model.linked` | a mapped model was matched to a Sonder-Inference model later | same as `xray.model.mapped` |
| `xray.model.unmapped` | the view went away (model unloaded or evicted) | same as `xray.model.mapped` |
| `xray.model.unreadable` | a `.gguf` view whose header did not parse (reported once per path) | `model_file`, `reason` |
| `xray.model.tensors` | the tensor table with each tensor's current residency (a keyframe), in chunks of at most 32 tensors in file order. Sent after the model's first measurement, again every `--table-interval` seconds (default 60; 0 = once per mapping), and again when the model is unmapped and mapped again | `model`, `model_file`, `table_seq` (1 for the first send of a mapping, +1 per re-send; restarts at 1 for a new mapping), `part` (0-based), `parts`, `tensor_count`, `tensors[]` of `{tensor, layer, group, type, bytes, resident_ratio}` (`layer` is -1 for tensors not named `blk.N.*`; `group` is `attn`, `ffn`, `norm`, `embd`, `output`, `ssm` or `other`) |
| `xray.tensors.changed` | tensors whose residency moved by 5 points or more since their last report. At most 32 changes per event and at most 16 events per model per tick (512 tensors); the rest follow next tick, and the scan resumes after the last tensor reported, so tensors late in the file are not starved. A tensor's baseline is not reported on its first measurement; the table above carries the starting residency | `model`, `model_file`, `changes[]` of `{tensor, from, to}` (ratios 0..1) |
| `xray.process.exited` | the target exited | `pid` |

## Samples stream (one per tick, default 1 s)

| Event | Attributes |
|---|---|
| `xray.residency.sample` | `model`, `model_file`, `total_bytes`, `resident_bytes`, `resident_ratio`, `large_page_bytes`, `locked_bytes`, `shared_bytes`, `numa[]` of `{node, bytes}` (resident bytes per NUMA node), `groups` (`{attn, ffn, norm, embd, output, ssm, other}` → resident ratio), `layer_count`, `layer_bucket`, `layers[]` (resident ratio per layer; when a model has more than 128 layers, each entry covers `layer_bucket` consecutive layers) |
| `xray.faults.sample` | only with `--hard-faults`: `model`, `model_file`, `hard_faults` and `hard_fault_bytes` (this tick), `hard_faults_total`, `hard_fault_bytes_total`, `layer_bucket`, `layers_total[]` (cumulative faults per layer slot), `groups_total` (cumulative faults per group), `tracer_dropped` |
| `xray.faults.tensors` | only with `--hard-faults`: `model`, `model_file`, `tensors[]` of `{tensor, hard_faults_total, hard_fault_bytes_total}` for tensors whose cumulative total changed since that tensor's last report. Totals are cumulative and never go down, so a missed event loses nothing. At most 32 tensors per event and one event per model per tick; the rest follow next tick, resuming after the last tensor reported |
| `xray.process.sample` | `pid`, `page_faults` (this tick, soft + hard), `page_faults_total`, `working_set_bytes`, `peak_working_set_bytes`, `private_bytes`, `pagefile_bytes` |
| `xray.gpu.sample` | Windows only: `pid`, `adapters[]` of `{luid, name, dedicated_total_bytes, process_dedicated_bytes, process_shared_bytes}`, `engines[]` of `{luid, engine, utilization}` (percent, summed over the process's engines of that type) |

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
