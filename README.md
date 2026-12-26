# FilmOpen helper 1.1.2

The MIT helper that lets FilmOpen use your own WanGP (Wan2GP): renders go through
WanGP's own queue, model downloads through its downloader, and text through its local
LLM. It is a WanGP plug-in in the folder `plugins/wan2gp-filmopen`. It needs no extra
Python packages, key, MCP server or configuration by hand.

**What it was checked on.** Earlier versions of the helper were seen running on WanGP
20.30 (`4f8d5edd93`). The wait for a job and the Stop of 1.1.2 were written against
the source of WanGP 22.02 (`57dacc4290`) and tested with stand-ins for WanGP; they
have not yet been seen running on either.

**Install.** FilmOpen needs WanGP 20.30 or later. In FilmOpen, press *Set up WanGP for
FilmOpen* on the WanGP card: it asks WanGP's own installer. Or, in WanGP's plug-in
manager (*Apps & PlugIn Manager* in 22.02), give
`https://github.com/filmopen-ai/wan2gp-filmopen` under *Install from URL* and see that
the helper is enabled. Then restart WanGP.

**Update.** Where *Check* on the WanGP card says that the helper is older than FilmOpen
needs, press *Set up WanGP for FilmOpen*: it asks WanGP to update the helper. Where
FilmOpen already accepts the installed version, *Set up* changes nothing: for a newer
release, press *Update* beside the helper in WanGP's plug-in manager. Either way WanGP
pulls this repository with Git, so a folder copied by hand is not updated. Then restart
WanGP by hand: until then the old helper goes on running. FilmOpen restarts nothing.
*Check* on the WanGP card then says if the helper is still older than FilmOpen needs;
WanGP's FilmOpen tab shows its version.

Six named Gradio events take one JSON string and return one JSON string:
`filmopen_info`, `filmopen_models`, `filmopen_download`, `filmopen_generate`,
`filmopen_job`, `filmopen_cancel`. `filmopen_models` and `filmopen_download` take
`{models}`, where each model names `modelType`, `transformerQuantization` and
`textEncoderQuantization`. The helper keeps no list of model types: it takes any type
WanGP defines, in the quantizations WanGP's own Configuration offers, and refuses
another with `Unknown model type <type>`, `Unknown transformer quantization <value>`
or `Unknown text encoder quantization <value>`, logged as `models.refused` with
WanGP's values. Examples of model types are `z_image`, `ti2v_2_2`, `i2v_2_2`,
`ltx2_25_22B_distilled`, `longcat_avatar_v1_6` and `minimax_h3_fl2va_pruned`;
of quantizations, `int8` and `bf16`.

The helper selects a model's files as WanGP's loader does before a render: the
definition resolved for the request's quantizations (WanGP's default configuration,
since a FilmOpen render chooses none), then the primary, the second model (`URLs2`,
such as Wan 2.2's low-noise half), each module and the encoder, and the preload and
VAE files, the LoRAs at their LoRA folder and the handler's own files.
`filmopen_models` lists exactly those; `filmopen_download` asks WanGP for the same
ones, never another quantization's. `filmopen_info` says so with
`inventory: "resolved"`. In FilmOpen, ticking a model under
*Models on this WanGP* downloads it through `filmopen_download`; there is no separate
download button.

`filmopen_download` takes, beside the models, an optional `cache` folder and the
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

`filmopen_generate` takes `{clientId, settings}` and hands WanGP the settings, which are
WanGP's own, with `clientId` as their `client_id`. Give **each job** a `clientId` of its
own, not empty and without spaces around it, such as a new UUID: with an id used twice,
the helper loses sight of the earlier job, and a Stop can reach the wrong one. The
answer is `{job}`, with that id, and `reference` (what was done with the first picture)
where `image_refs` and a `resolution` were given; pass the id as `{job: id}` to
`filmopen_job` and `filmopen_cancel`. The first `image_refs` picture is fitted to the
requested resolution (turned upright, centre-cropped and resized) only where
`video_prompt_type` holds `K`: there the first picture sets WanGP's canvas, as for an
anchored avatar or an edit of that picture. In references mode (`I` alone) WanGP boxes
each picture in its own shape, so the pictures go as given. Either decision is logged as
`reference.fitted` with `fitted` or `kept`, the letters and the reason. The event
answers `{busy: "text", message}` instead while a completion runs: one GPU job at a
time, text or render (`admission: "one-gpu-job"` in `filmopen_info`).

Jobs are in memory: after a restart their ids are unknown. `filmopen_cancel` asks for
a stop; look at the job to learn its actual end. Only one download worker runs at a time.
Cancel stops the job asked and no other: the helper finds it in WanGP's queue by
its `client_id` and cancels it by its queue id, which WanGP looks up again under
its own lock: a waiting job is removed, a running one is signalled. A job WanGP is still
loading (opening its pictures, checking its settings) is not in that queue yet: the
Stop is remembered, the answer is `requested` with a `message`, and the job is
stopped when WanGP has loaded it, once, at its first status. The job's end clears a
remembered Stop; a failure to carry it out prints `stop.fail` and leaves the job
running. A job that has left the queue is not stopped, and the answer is still
`requested`. A job that has ended answers `finished`, and an id the helper does not know
`unknown`. Otherwise the `job.cancel` line names the outcome: `cancelled`, `cancelling`,
`missing`, `gone` or `remembered`; for a model download, stopped by its own flag, `requested`.

Requests, answers, file decisions, progress and errors print to WanGP's console, whole,
except the steps of a wait and of a stop (below): `models.resolved` for each model asked
for (the quantizations and the keys the resolver changed), `models.file` per file (its
property, source, path, size and decision), `download.selection` before a model's
downloads, `download.call` (file type, sub-model) before each entry of that selection,
`download.source` for a further fetch under the definition a sourced one names, or why
there is none, and `helper.global.missing` for a WanGP global the helper asked for and
was not given. Do not put credentials in these requests.

**Version.** `GET /filmopen/version` answers `{"filmopen_wan2gp": "<version>"}`
and logs `version.request` and `version.answer` (status, answer, elapsed
milliseconds). It reads nothing else, so a rented server's start can probe it;
it proves the web app is mounted, not that the FilmOpen tab's Gradio events
(`filmopen_info`, `filmopen_generate`) registered.

**Waiting for a job.** `GET /filmopen/job/{id}/wait?seen=<revision>` answers
`filmopen_job`'s object and one field more, `revision`: a whole number that grows
when the job's published status or progress changes, and at its end. While `seen`
is the present revision of a render, the request is held, with no worker thread,
until the next change. It is answered at once where `seen` is missing or is
another revision, where the job has ended, and where it is unknown or is a model
download (`revision` is null for both). The end is what WanGP hands to `on_complete`, a moment
before it marks the job done. The place in the queue and a download's bytes are as
they were at the answer: a change of theirs wakes nobody. A request whose client
has gone leaves at the job's next change. Nothing limits how long a wait is held.
An unexpected failure answers `500 {error, message}` and prints `wait.fail`. A
helper without this route answers 404. It has the same six events, but its Stop can
end another job: update it.

The steps of a wait and of a stop go to Python's logger `filmopen` at DEBUG, and
are not built where that level is off: `wait.start`, `job.revision`, `wait.woken`,
`wait.left`, `wait.end` (the answer, why, and the time) and `stop.end` (the queue,
the id used, WanGP's answer and the outcome; `deferred` where a remembered Stop is
carried out). A failure prints as every other line
does (`wait.fail`, `stop.fail`), with its stage and trace.

**Text endpoint.** The helper also serves `POST /filmopen/v1/chat/completions` on
WanGP's own server, through WanGP's plug-in web-app API (no WanGP file is changed):
`{model, messages, max_tokens, tools?}` in, and `{text, tool_calls, usage:
{inputTokens, outputTokens}, finish}` out. A `tool_choice` and a message's pictures
are not read. `model` is the id of one of WanGP's local engines; FilmOpen asks for
`qwen38_27b` or `qwen38_9b`. Tools go through Qwen's own chat template; a reply whose
call does not parse is returned as words. A reply stopped at its maximum is refused
`cutOff` before any tool call is decoded where tools were offered, where it holds tool
markup or where no words came.

Where WanGP is set to another local LLM (its `enhancer_enabled`), the helper sets it to
the one asked for, only while WanGP's loader loads it, and puts WanGP's own back before
answering; WanGP loads its own again at its next use. The two engines above get the
quantization WanGP's Configuration would give them, any other keeps the current one.
WanGP's engine, the values to put back and the switch are read and decided under WanGP's
own config lock: a save WanGP makes meanwhile waits and writes WanGP's own values.

Refusals are `409 busy` (the helper's render submitted and not done, WanGP rendering or
its queue holding a task, or another answer runs; `gpu.busy` logs the holder and, for
the helper's own jobs, its start), `409 unknown-engine`, `422 cutOff` and `500 failed`
(an engine that cannot load is named), each `{error, message}`. The console logs the
request, the messages as rewritten, the tools, the raw engine output, every decision,
the load time and a failure's stage and trace, and `complete.measure {model,
inputTokens, maxTokens, peakVram, peakReserved, ram, ramUsed, ms, outcome}` once an
admitted call ends (the peak counted from its admission). A render started from WanGP's
own window during an answer is outside the helper.

`filmopen_info` also reports `gpus` (every GPU's name, VRAM and free VRAM),
`torch`, `cuda`, `ramBytes` and `llm` (`engine`, `entry`, `quantization`, `loaded`).
