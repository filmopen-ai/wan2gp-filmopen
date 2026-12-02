# FilmOpen helper 1.1.1

MIT helper for Wan2GP 20.30 (`4f8d5edd93`), installed as `plugins/wan2gp-filmopen`.
No requirements, key, MCP server or configuration changes. Enable it in Wan2GP's
Plugins tab and restart. FilmOpen's Set up action uses Wan2GP's own installer.

Six named Gradio events take one JSON string and return one JSON string:
`filmopen_info`, `filmopen_models`, `filmopen_download`, `filmopen_generate`,
`filmopen_job`, `filmopen_cancel`. Models/download take `{tier, models}` where
models name `modelType`, `transformerQuantization`, `textEncoderQuantization`.
The models are `z_image`, `ti2v_2_2`,
`ltx2_25_22B_distilled`, `longcat_avatar_v1_6`, `i2v_2_2`,
`minimax_h3_fl2va_pruned`, `minimax_h3_fl2va_pruned_pi_dwd_2step` and
`minimax_h3_fl2va_pruned_pi_dwd_4step`, each in int8 or bf16; LTX-2.5 needs
WanGP v12.50 or later. The helper selects a model's files as WanGP's loader
does before a render: the definition resolved for the request's quantizations
(WanGP's default configuration, since a FilmOpen render chooses none), then the
primary, the second model (`URLs2`, Wan 2.2's low-noise half), each module and the encoder, and the
preload and VAE files, the LoRAs at their LoRA folder and the handler's own
files. Models lists exactly those; Download files asks WanGP for the same ones,
never another quantization's. `filmopen_info` says so with
`inventory: "resolved"`. The helper holds no stack catalogue.
Version 1.1.0 keeps no list of model types: Models and Download files take any
type WanGP defines, in the quantizations WanGP's own Configuration offers, and
refuse another with `Unknown model type <type>` or `Unknown transformer (text
encoder) quantization <value>`, logged as `models.refused` with WanGP's values.
FilmOpen recognizes an older helper (1.0.1, with its list) by its version and
updates it through Set up.
Version 1.1.1 fits the first `image_refs` picture to the requested resolution only
where `video_prompt_type` holds `K` (the first picture sets WanGP's canvas: an
anchored avatar, an edit of that picture). In references mode (`I` alone) WanGP
boxes each picture in its own shape, so the pictures go as given; either decision
is logged as `reference.fitted` with `fitted` or `kept`, the letters and the reason.
FilmOpen asks a 1.1.0 helper to update through Set up.
Download files takes, beside the models, an optional `cache` folder and the
`pins` of the files (`{category, filename, bytes, sha256}`): a missing file the
cache holds at `<cache>/<category>/<filename>` (its path from WanGP's folder,
`ckpts/Qwen3/tokenizer.json`) is copied in rather than downloaded — a pinned one
only with its pinned bytes and SHA-256 — and a file WanGP downloads is copied into
the cache, a pinned one only where it matches its pin (`cache.hit`, `.miss`,
`.refused`, `.kept`, `.notKept`, and each hash's and copy's `cache.hash.*` and
`cache.copy.*` start, completion or failure, with paths, bytes, SHA-256, times and
reasons). The inventory names each file's `target`, where it is or where WanGP puts
it. A definition with a `source` has its own transformer skipped by WanGP's download;
where its URLs name another definition, the helper fetches the file under that one
(`download.source`).
Generate takes `{clientId, settings}`; overrides in settings are Wan2GP text.
Jobs are in memory: after restart their ids are unknown. Cancel requests; poll
job to learn the actual end. Only one download worker runs at a time.
Generate answers `{busy: "text", message}` while a completion runs: one GPU job
at a time, text or render (`admission: "one-gpu-job"` in `filmopen_info`).

Requests, answers, file decisions, progress and errors print to Wan2GP's console:
`models.resolved` once per model (the quantizations and the keys the resolver
changed), `models.file` per file (its property, source, path, size and
decision), `download.selection` and `download.call` (file type, sub-model) before
each WanGP download, and `helper.global.missing` for a WanGP global the
helper asked for and was not given.
Do not put credentials in these requests. Offline tests use stubbed Wan2GP APIs.

**Version.** `GET /filmopen/version` answers `{"filmopen_wan2gp": "<version>"}`
and logs `version.request` and `version.answer` (status, answer, elapsed
milliseconds). It reads nothing else, so a rented server's start can probe it;
it proves the web app is mounted, not that the FilmOpen tab's Gradio events
(`filmopen_info`, `filmopen_generate`) registered.

**Text endpoint.** The helper also serves `POST /filmopen/v1/chat/completions`
on WanGP's own server, through WanGP's plug-in web-app API (no WanGP file is
changed): `{model, messages, max_tokens, tools?, tool_choice?}` in, the local
engine the request names answering `{text, tool_calls,
usage: {inputTokens, outputTokens}, finish}`. Tools go through Qwen's own chat
template; a reply whose call does not parse is returned as words. WanGP's engine, the values to put back and the switch are read and decided
under WanGP's config lock. A reply stopped at its maximum is refused `cutOff`
before any tool call is decoded where tools were offered, where it holds tool
markup or where no words came. Where WanGP is set to another local LLM (its `enhancer_enabled`),
the helper sets it to the one asked for, with the quantization WanGP's
Configuration would give it, only while WanGP's loader loads it and under
WanGP's own config lock (a save WanGP makes meanwhile waits and writes WanGP's
own values), puts WanGP's own back before answering, and asks WanGP to load its
own again at its next use. Refusals are
`409 busy` (the helper's render submitted and not done, WanGP rendering or its
queue holding a task, or another answer runs; `gpu.busy` logs the holder and its
start), `409 unknown-engine`, `422
cutOff` and `500 failed` (an engine that cannot load is named), each
`{error, message}`. The
console logs the request, the messages as rewritten, the tools, the raw engine
output, every decision, the load time and a failure's stage and trace, and
`complete.measure {model, inputTokens, maxTokens, peakVram, peakReserved, ram,
ramUsed, ms, outcome}` once an admitted call ends (the peak counted from its
admission). A render started from WanGP's own window during an answer is
outside the helper.

`filmopen_info` also reports `gpus` (every GPU's name, VRAM and free VRAM),
`torch`, `cuda`, `ramBytes` and `llm` (`engine`, `entry`, `quantization`, `loaded`).
