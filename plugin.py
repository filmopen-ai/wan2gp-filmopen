"""FilmOpen's six plain Gradio events and its text endpoint; WanGP owns the queue, the downloads and the LLM."""
import asyncio
from functools import partial
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import traceback
import uuid
import gradio as gr
from shared.utils.plugins import WAN2GPPlugin
from shared.utils import files_locator as fl
from shared.utils.download import _download_relpath
from shared.utils.download_progress import download_operation, DownloadCancelled

#: The helper version. The helper admits any model type WanGP defines and keeps no list of its own.
VERSION = '1.1.2'
#: The WanGP globals the helper requests; WanGP hands them over after `setup_ui`, and `create_ui` logs any it did not.
GLOBALS = ('WanGP_version', 'server_config', 'get_model_filename', 'get_model_def', 'get_base_model_type', 'get_model_recursive_prop',
           'model_types_handlers', 'transformer_dtype_policy', 'download_models', 'get_lora_dir', 'get_lora_local_path',
           'ensure_prompt_enhancer_loaded', 'is_generation_in_progress', 'reset_prompt_enhancer',
           'transformer_quantization_choices', 'text_encoder_quantization_choices')
# The FilmOpen catalogue entry of each WanGP engine the text endpoint serves (its access row's model_id).
ENTRIES = {'qwen38_27b': 'llm-qwen38-vl-27b', 'qwen38_9b': 'llm-qwen38-vl-9b'}


def log(event, **values):
    print('[filmopen] ' + event + ' ' + json.dumps(values, default=str), flush=True)


def trace(event, values):
    """A step on the logger `filmopen` at DEBUG; `values` is a function, called only where that level is on."""
    logger = logging.getLogger('filmopen')
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug('%s %s', event, json.dumps(values(), default=str))


def _since(started):
    """A `time.monotonic()` start as the local wall-clock time, for the log."""
    return time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(time.time() - (time.monotonic() - started)))


class FilmOpenPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        self.name = 'FilmOpen'
        self.description = 'FilmOpen\'s helper: renders go through WanGP\'s own queue, model downloads through its downloader and text through its local LLM.'

    def setup_ui(self):
        for name in GLOBALS:
            self.request_global(name)
        self.request_component('state')
        self.add_tab(tab_id='filmopen', label='FilmOpen', component_constructor=self.create_ui)
        # WanGP's server serves it at /filmopen: a POST with `model` and `max_tokens` at the top, as FilmOpen's policy binds them.
        self.register_web_app('/filmopen', self._web_app)
        self._jobs, self._session, self._download = {}, None, None
        # One GPU job at a time: `_lock` decides both admissions, `_llm` is held for a completion's whole run,
        # `_text` is its start while it is held — a value for the log.
        self._lock, self._llm, self._text = threading.Lock(), threading.Lock(), None
        log('setup.done', helper=VERSION)

    def _info(self, payload):
        import psutil
        import torch
        gpus = []
        for i in range(torch.cuda.device_count() if torch.cuda.is_available() else 0):
            props, (free, _) = torch.cuda.get_device_properties(i), torch.cuda.mem_get_info(i)
            gpus.append(dict(name=props.name, vramBytes=props.total_memory, freeBytes=free))
        cfg = self.server_config
        engine = self._engine()
        # wgp.py runs as __main__ and holds the loaded LLM in this global; a plug-in's copy of it is taken before it loads.
        loaded = getattr(sys.modules.get('__main__'), 'prompt_enhancer_llm_model', None) is not None
        # `admission`: one GPU job at a time; FilmOpen reads a helper without it as older, so it is updated.
        # `inventory`: the files are WanGP's resolved selection, for FilmOpen's own check.
        return dict(helper=VERSION, admission='one-gpu-job', inventory='resolved', wangp=self.WanGP_version, gpu=gpus[0]['name'] if gpus else None,
                    vramBytes=gpus[0]['vramBytes'] if gpus else None, gpus=gpus, torch=torch.__version__,
                    cuda=torch.version.cuda, ramBytes=psutil.virtual_memory().total, profile=cfg.get('profile'),
                    quantizations=dict(transformer=cfg.get('transformer_quantization'), textEncoder=cfg.get('text_encoder_quantization')),
                    deepy=cfg.get('deepy_enabled'), llm=dict(engine=engine, entry=ENTRIES.get(engine),
                                                             quantization=cfg.get('prompt_enhancer_quantization'), loaded=loaded))

    @staticmethod
    def _quantization(engine, current):
        """The quantization WanGP's Configuration gives the two catalogue engines it switches to: for the 27B its recommendation
        for this GPU (`prompt_enhancer_quantization_ui_state`), for the 9B the current one where it takes it, else `gguf`; any
        other engine keeps the current value, and a load that fails on it is refused naming the engine."""
        if engine == 'qwen38_27b':
            from shared.deepy.onboarding import qwen38_recommended_quantization
            return qwen38_recommended_quantization() or 'gguf'
        if engine == 'qwen38_9b':
            return current if current in ('gguf', 'gguf_q8') else 'gguf'
        return current

    def _engine(self):
        """The local LLM WanGP's loader runs: `enhancer_enabled`, the local engine's id, whatever Deepy's own choice is."""
        from shared.remote_llm.config import ENHANCER_ID_TO_LOCAL_ENGINE
        return ENHANCER_ID_TO_LOCAL_ENGINE.get(self.server_config.get('enhancer_enabled'))

    def _admit(self, model):
        """A model type WanGP defines, in quantizations WanGP's own Configuration offers (its `*_quantization_choices`); its
        definition, else a ValueError naming what is unknown, logged with the request and WanGP's values."""
        kind, tq, eq = model['modelType'], model['transformerQuantization'], model['textEncoderQuantization']
        definition = self.get_model_def(kind)
        allowed = dict(transformer=[v for _, v in self.transformer_quantization_choices], textEncoder=[v for _, v in self.text_encoder_quantization_choices])
        refusal = (f'Unknown model type {kind}', 'WanGP has no definition of this model type', None) if definition is None else \
            (f'Unknown transformer quantization {tq}', "not among WanGP's transformer quantizations", allowed['transformer']) if tq not in allowed['transformer'] else \
            (f'Unknown text encoder quantization {eq}', "not among WanGP's text encoder quantizations", allowed['textEncoder']) if eq not in allowed['textEncoder'] else None
        if refusal:
            log('models.refused', modelType=kind, transformerQuantization=tq, textEncoderQuantization=eq, error=refusal[0], reason=refusal[1], allowed=refusal[2])
            raise ValueError(refusal[0])
        return definition

    def _selection(self, model):
        """WanGP's own file selection for one model, made as its loader makes it before a render (`wgp.py:4567-4627` at
        4f8d5edd93): the definition resolved for the request's quantizations, then the primary, the secondary (`URLs2`), each
        module (file type 1) and the encoder, each with the `download_models` arguments WanGP gives it. The LoRAs, preload, VAE
        and handler files are WanGP's own walk over the resolved definition (`download_models`, :4116-4156); the inventory
        follows that walk and the download leaves it to WanGP. No configuration a person chose in WanGP is applied: a render
        FilmOpen starts names none, so the default is resolved. A module given as a dict of `URLs`/`URLs2`
        (:4597-4605) and a `module_source` (:4097) are left out: none of the types FilmOpen's stacks name has one; a definition's
        `source` is the download's (`_download_models`)."""
        definition = self._admit(model)
        kind, tq, eq = model['modelType'], model['transformerQuantization'], model['textEncoderQuantization']
        resolver = getattr(self.model_types_handlers[self.get_base_model_type(kind)], 'resolve_runtime_model_def', None)
        # The resolver's input as wgp.py:4569-4571 builds it.
        resolved = definition if resolver is None else resolver(definition, dict(
            self.server_config, transformer_quantization=tq, text_encoder_quantization=eq,
            mixed_precision=self.server_config.get('mixed_precision', '0'), vae_precision='16'))
        changed = {k: resolved.get(k) for k in sorted(set(definition) | set(resolved)) if definition.get(k) != resolved.get(k)}
        log('models.resolved', modelType=kind, transformerQuantization=tq, textEncoderQuantization=eq, resolver=resolver is not None,
            changed=changed, reason='the handler resolves the definition for these quantizations' if resolver else 'the handler has no resolver')
        name = lambda quantization=tq, **kw: self.get_model_filename(kind, quantization=quantization, dtype_policy=self.transformer_dtype_policy, **kw)
        calls = [('URLs', name(model_def=resolved), 0, 1, None)]
        if 'URLs2' in resolved:
            calls.append(('URLs2', name(submodel_no=2, model_def=resolved), 0, 2, None))
        for module in self.get_model_recursive_prop(kind, 'modules', return_list=True, model_def=resolved):
            # A module id names its own definition's one list of files (wgp.py:4579); a list is chosen by quantization.
            if isinstance(module, str):
                module = self.get_model_recursive_prop(module, 'modules', sub_prop_name='_list', return_list=True)
            calls.append(('modules', name(module_type=module), 1, 0, None))
        urls = self.get_model_recursive_prop(kind, 'text_encoder_URLs', return_list=True, model_def=resolved)
        calls.append(('text_encoder_URLs', name(eq, URLs=urls), 2, -1, resolved.get('text_encoder_folder')))
        # WanGP skips an empty name (wgp.py:4624).
        return kind, resolved, [call for call in calls if call[1]]

    def _inventory(self, model, selection):
        """What WanGP would find on disk for one model: its selection (`_selection`), then the walk `download_models` makes over
        the resolved definition — preload and VAE files looked up with the LoRA folder, LoRAs at their LoRA path, the handler's
        files (`wgp.py:4116-4156`)."""
        kind, resolved, calls = selection
        files = []
        # `target`: where the file is, else where WanGP puts it (files_locator.get_download_location), for the model cache.
        def add(prop, source, path, local, target=None):
            item = dict(path=local or path, bytes=os.path.getsize(local) if local else None, target=local or target or fl.get_download_location(path))
            files.append(item)
            log('models.file', modelType=kind, transformerQuantization=model['transformerQuantization'],
                textEncoderQuantization=model['textEncoderQuantization'], property=prop, source=source, **item,
                decision='present' if local else 'missing', reason='present on disk; content not checked' if local else 'not found where WanGP looks')
        for prop, url, _, _, folder in calls:
            # Where WanGP's download puts it: the URL's own `|folder` form read by WanGP, under the call's folder.
            add(prop, url, os.path.join(folder or '', os.path.basename(url)), fl.get_local_model_filename(url, extra_paths=folder),
                fl.get_download_location(url, force_path=folder))
        lora_dir = self.get_lora_dir(kind)
        for prop in ('preload_URLs', 'VAE_URLs'):
            urls = self.get_model_recursive_prop(kind, prop, return_list=True, model_def=resolved) if prop == 'preload_URLs' else resolved.get(prop, [])
            for url in ([urls] if isinstance(urls, str) else urls or []):
                add(prop, url, os.path.basename(url), fl.get_local_model_filename(url, lora_dir=lora_dir), fl.get_download_location(url, lora_dir=lora_dir))
        for url in self.get_model_recursive_prop(kind, 'loras', return_list=True, model_def=resolved):
            path = self.get_lora_local_path(lora_dir, url)
            add('loras', url, path, path if os.path.isfile(path) else None, path)
        handler = self.model_types_handlers[self.get_base_model_type(kind)]
        definitions = handler.query_model_files(lambda name: [os.path.basename(name)] if name else [], self.get_base_model_type(kind), resolved)
        for entry in definitions if isinstance(definitions, list) else [definitions]:
            targets = entry.get('targetFolderList') or [None] * len(entry['sourceFolderList'])
            for source, names, target in zip(entry['sourceFolderList'], entry['fileList'], targets):
                for name in names:
                    path = _download_relpath(source, name, target)
                    add('query_model_files', entry.get('repoId'), path, fl.locate_file(path, error_if_none=False))
        present = sum(f['bytes'] is not None for f in files)
        return dict(modelType=kind, status='present' if present == len(files) else 'partial' if present else 'missing', files=files)

    def _models(self, payload):
        return {'models': [self._inventory(m, self._selection(m)) for m in self._payload_models(payload)]}

    def _payload_models(self, payload):
        """Accepts one or more entries, each a model type WanGP defines in its own quantizations (`_admit`)."""
        models = payload['models']
        if not isinstance(models, list) or not models:
            raise ValueError('Supply one or more models')
        for model in models:
            self._admit(model)
        return models

    @staticmethod
    def _key(target):
        """A file's pin key (`category/filename`): its path from WanGP's folder, where WanGP runs."""
        return os.path.relpath(os.path.abspath(target)).replace(os.sep, '/')

    @staticmethod
    def _sha256(path, **about):
        """A file's SHA-256, its start, completion or failure logged with its size and time; a failure is raised as it came."""
        started, digest, size = time.monotonic(), hashlib.sha256(), None
        try:
            size = os.path.getsize(path)
            log('cache.hash.start', **about, source=path, bytes=size)
            with open(path, 'rb') as f:
                for block in iter(lambda: f.read(1 << 24), b''):
                    digest.update(block)
        except Exception as error:
            log('cache.hash.failed', **about, source=path, bytes=size, error=f'{type(error).__name__}: {error}', ms=int((time.monotonic() - started) * 1000))
            raise
        ms, pin = int((time.monotonic() - started) * 1000), about.get('pin')
        decision = 'no pin: kept as it is' if pin is None else 'matches the pin' if (size, digest.hexdigest()) == (pin['bytes'], pin['sha256']) else 'differs from the pin'
        log('cache.hash.done', **about, source=path, bytes=size, sha256=digest.hexdigest(), decision=decision, ms=ms)
        return digest.hexdigest(), ms

    @staticmethod
    def _copy(source, target, **about):
        """Copies a file under a temporary name, then renames it, so a copy that fails leaves no file WanGP takes as present; its
        start, completion or failure logged with the source, destination, size and time. The milliseconds it took."""
        started, part, size = time.monotonic(), target + '.filmopen-part', None
        try:
            size = os.path.getsize(source)
            log('cache.copy.start', **about, source=source, destination=target, bytes=size)
            os.makedirs(os.path.dirname(target) or '.', exist_ok=True)
            shutil.copyfile(source, part)
            os.replace(part, target)
        except Exception as error:
            log('cache.copy.failed', **about, source=source, destination=target, bytes=size, error=f'{type(error).__name__}: {error}',
                ms=int((time.monotonic() - started) * 1000), reason='the download job fails with this error; nothing is retried')
            raise
        ms = int((time.monotonic() - started) * 1000)
        log('cache.copy.done', **about, source=source, destination=target, bytes=size, ms=ms)
        return ms

    def _from_cache(self, job, cache, pins, kind, files):
        """The model cache's half before WanGP downloads: each missing file the cache holds
        is copied where WanGP looks for it — where the option pins it, only with the pinned bytes and SHA-256; a pinned file
        whose size or hash differs is left for WanGP's download. The keys copied in."""
        copied = set()
        for f in files:
            if f['bytes'] is not None:
                continue
            key = self._key(f['target'])
            pin, held = pins.get(key), os.path.join(cache, *key.split('/'))
            base = dict(job=job, modelType=kind, file=key, cache=held, target=f['target'], pin=pin)
            if not os.path.isfile(held):
                log('cache.miss', **base, reason='not in the cache: WanGP downloads it')
                continue
            size = os.path.getsize(held)
            if pin is not None and size != pin['bytes']:
                log('cache.refused', **base, bytes=size, reason='its size differs from the pin: not used; WanGP downloads it and the download replaces it')
                continue
            digest, hash_ms = self._sha256(held, job=job, modelType=kind, file=key, pin=pin)
            if pin is not None and digest != pin['sha256']:
                log('cache.refused', **base, bytes=size, sha256=digest, hashMs=hash_ms,
                    reason='its SHA-256 differs from the pin: not used; WanGP downloads it and the download replaces it')
                continue
            copy_ms = self._copy(held, f['target'], job=job, modelType=kind, file=key)
            copied.add(key)
            log('cache.hit', **base, bytes=size, sha256=digest, hashMs=hash_ms, copyMs=copy_ms,
                reason="no pin: copied into WanGP's folder as it is" if pin is None else "its size and SHA-256 match the pin: copied into WanGP's folder")
        return copied

    def _to_cache(self, job, cache, pins, kind, before, after, copied):
        """The model cache's half after WanGP downloads: each file WanGP downloaded is copied into the cache, replacing what was
        there — where the option pins it, only when it matches; one that differs is not kept, and WanGP keeps its own file."""
        for was, now in zip(before, after):
            key = self._key(was['target'])
            if was['bytes'] is not None or now['bytes'] is None or key in copied:
                continue
            pin, held = pins.get(key), os.path.join(cache, *key.split('/'))
            digest, hash_ms = self._sha256(now['path'], job=job, modelType=kind, file=key, pin=pin)
            base = dict(job=job, modelType=kind, file=key, cache=held, source=now['path'], pin=pin, bytes=now['bytes'], sha256=digest, hashMs=hash_ms)
            if pin is not None and (now['bytes'] != pin['bytes'] or digest != pin['sha256']):
                log('cache.notKept', **base, reason=('its size' if now['bytes'] != pin['bytes'] else 'its SHA-256') +
                    ' differs from the pin: not kept in the cache; WanGP keeps the file it downloaded')
                continue
            replaced = os.path.isfile(held)
            copy_ms = self._copy(now['path'], held, job=job, modelType=kind, file=key)
            log('cache.kept', **base, copyMs=copy_ms, replaced=replaced,
                reason=('no pin: copied into the cache as it is' if pin is None else 'downloaded and matching its pin: copied into the cache')
                + (', replacing the file there' if replaced else ''))

    def _download_models(self, payload):
        models = self._payload_models(payload)
        # The model cache: a folder, and the pins of the options asked for.
        cache, pin_rows = payload.get('cache'), payload.get('pins', [])
        if cache is not None and not (isinstance(cache, str) and cache) or not isinstance(pin_rows, list) or not all(
                isinstance(r, dict) and isinstance(r.get('category'), str) and isinstance(r.get('filename'), str)
                and isinstance(r.get('bytes'), int) and isinstance(r.get('sha256'), str) for r in pin_rows):
            log('download.refused', cache=cache, pins=pin_rows, reason='the cache is not a folder, or a pin is not {category, filename, bytes, sha256}')
            raise ValueError('Supply the cache as a folder and the pins as {category, filename, bytes, sha256}')
        pins = {r['category'] + '/' + r['filename']: r for r in pin_rows}
        with self._lock:
            if self._download and self._jobs[self._download]['state'] in ('queued', 'running'):
                log('download.busy', job=self._download, reason='one download worker at a time')
                return {'busy': self._download}
            job_id = str(uuid.uuid4())
            entry = dict(kind='download', state='queued', gen={}, progress={}, files=[], error=None, started=time.monotonic())
            self._jobs[job_id], self._download = entry, job_id
            def progress(value):
                entry['progress']['download'] = value
                log('download.progress', job=job_id, progress=value, elapsedMs=int((time.monotonic() - entry['started']) * 1000))
            entry['gen']['download_progress_callback'] = progress
            def work():
                entry['state'] = 'running'
                log('download.running', job=job_id, models=models, cache=cache, pins=pin_rows,
                    reason='a cached file is used as it is, a pinned one only where it matches its pin' if cache else 'no model cache: WanGP downloads every missing file')
                try:
                    with download_operation(entry['gen']):
                        for model in models:
                            selection = self._selection(model)
                            inventory = self._inventory(model, selection)
                            if inventory['status'] == 'present':
                                log('download.skip', job=job_id, inventory=inventory, reason='all files present')
                                continue
                            kind, resolved, calls = selection
                            copied = self._from_cache(job_id, cache, pins, kind, inventory['files']) if cache else set()
                            if copied and self._inventory(model, selection)['status'] == 'present':
                                log('download.skip', job=job_id, modelType=kind, copied=sorted(copied), reason='all files present after the cache')
                                continue
                            log('download.selection', job=job_id, model=model, reason=inventory['status'],
                                calls=[dict(property=c[0], source=c[1], fileType=c[2], submodel=c[3], folder=c[4]) for c in calls])
                            # The primary's call (file type 0) also walks the LoRAs, preload, VAE and handler files of the
                            # resolved definition, as a render's load does.
                            for prop, url, file_type, submodel, folder in calls:
                                log('download.call', job=job_id, modelType=kind, property=prop, source=url, fileType=file_type, submodel=submodel,
                                    folder=folder, elapsedMs=int((time.monotonic() - entry['started']) * 1000))
                                self.download_models(url, kind, file_type, submodel, force_path=folder, model_def=resolved, gen=entry['gen'])
                                # WanGP's download skips a sourced definition's own transformer (wgp.py:4096-4100); where its URLs
                                # name another definition, that file is fetched under it (Ovi 1.1 FastWan's are Ovi 1.1's).
                                named = (self.get_model_def(kind) or {}).get('URLs' if submodel <= 1 else 'URLs2')
                                sourced = file_type == 0 and ('source' if submodel <= 1 else 'source2') in resolved
                                if sourced and not isinstance(named, str):
                                    log('download.source', job=job_id, modelType=kind, source=url, submodel=submodel, **{'from': None},
                                        reason="the definition names a source and its own files, which WanGP's download skips; nothing else names them")
                                if sourced and isinstance(named, str):
                                    log('download.source', job=job_id, modelType=kind, source=url, submodel=submodel, **{'from': named},
                                        reason="the definition names a source, so WanGP's download skips this file; it is fetched under the definition its URLs name")
                                    self.download_models(url, named, file_type, submodel, force_path=folder, model_def=self.get_model_def(named), gen=entry['gen'])
                            if cache:
                                self._to_cache(job_id, cache, pins, kind, inventory['files'], self._inventory(model, selection)['files'], copied)
                    entry['state'] = 'done'
                except DownloadCancelled as error:
                    entry.update(state='cancelled', error=str(error))
                except Exception as error:
                    entry.update(state='failed', error=f'{type(error).__name__}: {error}')
                    log('download.fail', job=job_id, error=repr(error), trace=traceback.format_exc())
                log('download.end', job=job_id, state=entry['state'], error=entry['error'], elapsedMs=int((time.monotonic() - entry['started']) * 1000))
            entry['thread'] = threading.Thread(target=work, name='FilmOpen download', daemon=True)
            entry['thread'].start()
        return {'download': job_id}

    @staticmethod
    def _fit_reference(settings, job):
        """An anchor reference (`image_refs`) made the requested shape before the job: WanGP sizes a KI canvas from the picture,
        so it is turned upright by its EXIF orientation (as WanGP turns a reference), centre-cropped to the requested aspect and
        resized to the requested resolution. Only where `video_prompt_type` holds `K`: in references mode WanGP boxes
        each picture in its own shape, so those pictures are sent as given."""
        refs, resolution, letters = settings.get('image_refs'), settings.get('resolution'), settings.get('video_prompt_type') or ''
        if not isinstance(refs, list) or not refs or not isinstance(resolution, str):
            return settings, None
        if 'K' not in letters:
            kept = dict(job=job, decision='kept', videoPromptType=letters, references=refs, requested=resolution,
                        reason="no 'K' in video_prompt_type: WanGP boxes each reference in its own shape, so the pictures go as given")
            log('reference.fitted', **kept)
            return settings, kept
        from PIL import Image, ImageOps
        width, height = (int(n) for n in resolution.split('x'))
        source = refs[0]
        with Image.open(source) as raw:
            stored = raw.size
            picture = ImageOps.exif_transpose(raw)
            w, h = picture.size
            if (w, h) == (width, height) and stored == (w, h):
                fitted = dict(job=job, decision='fitted', videoPromptType=letters, input=dict(path=source, width=w, height=h, stored=list(stored)), crop=None, output=dict(path=source, width=w, height=h),
                              requested=resolution, reason='already the requested size, upright')
                log('reference.fitted', **fitted)
                return settings, fitted
            if w * height > h * width:
                cw = round(h * width / height); box = ((w - cw) // 2, 0, (w - cw) // 2 + cw, h)
            else:
                ch = round(w * height / width); box = (0, (h - ch) // 2, w, (h - ch) // 2 + ch)
            out = source + '.filmopen-' + resolution + '.png'
            picture.convert('RGB').crop(box).resize((width, height), Image.LANCZOS).save(out)
        fitted = dict(job=job, decision='fitted', videoPromptType=letters, input=dict(path=source, width=w, height=h, stored=list(stored)), crop=list(box), output=dict(path=out, width=width, height=height),
                      requested=resolution, reason='turned upright by its orientation, centre-cropped to the requested aspect and resized: WanGP sizes the canvas from the anchor picture')
        log('reference.fitted', **fitted)
        return dict(settings, image_refs=[out] + refs[1:]), fitted

    @staticmethod
    def _measure_file(path):
        """What a saved file holds — frames, fps, seconds — read by WanGP's own reader; a failure is said, never guessed."""
        try:
            from shared.utils.utils import get_video_info
            fps, width, height, frames = get_video_info(path)
            measured = dict(path=path, frames=frames, fps=fps, seconds=frames / fps if fps else None, width=width, height=height)
        except Exception as error:
            measured = dict(path=path, frames=None, fps=None, seconds=None, error=f'{type(error).__name__}: {error}')
        log('job.measured', **measured)
        return measured

    def _generate(self, payload):
        client_id = str(payload['clientId'])
        settings = dict(payload['settings'], client_id=client_id)
        # `lock` holds the revision, what it describes (the progress, the result) and the waiting requests together,
        # and `queued` (WanGP has loaded the job into its queue) with `stop` (a Stop that came before that).
        entry = dict(kind='generate', progress={}, started=time.monotonic(), lock=threading.Lock(), measuring=threading.Lock(), revision=0, result=None, waiters=set(), queued=False, stop=False)
        publish = lambda reason, result=None, **progress: self._publish(client_id, entry, reason, result, progress)
        queued = lambda: self._queued(client_id, entry)
        class Callbacks:
            def on_status(self, status):
                publish('status', status=str(status))
                queued()
                log('job.status', job=client_id, status=str(status))
            def on_progress(self, update):
                publish('progress', phase=update.phase, step=update.current_step, steps=update.total_steps, status=update.status)
                log('job.progress', job=client_id, progress=entry['progress'])
            def on_error(self, error):
                log('job.error', job=client_id, error=str(error), stage=getattr(error, 'stage', None))
            def on_complete(self, result):
                log('job.complete', job=client_id, success=result.success, cancelled=result.cancelled, files=result.generated_files, errors=[str(e) for e in result.errors], elapsedMs=int((time.monotonic() - entry['started']) * 1000))
                publish('end', result)
        with self._lock:
            if self._llm.locked():
                log('gpu.busy', refused='render', holder='text', job=client_id, since=self._text, reason='a completion runs on the local LLM')
                return {'busy': 'text', 'message': 'WanGP is answering a text request on its local model; render again when it finishes'}
            settings, fitted = self._fit_reference(settings, client_id)
            if self._session is None:
                from shared.api import WanGPSession
                service = self.state.value.service
                log('session.create', reason='WanGP in-process worker', settings=settings)
                self._session = WanGPSession(webui_state=service._state, console_output=False, console_isatty=False, webui_append=True)
                self._session._gradio_webui_context = {'load_queue': service.load_inline_queue}
            entry['job'] = self._session.submit_task(settings, callbacks=Callbacks())
            self._jobs[client_id] = entry
            log('generate.admitted', job=client_id, settings=settings, reason='no completion holds the GPU')
        return {'job': client_id, **({'reference': fitted} if fitted else {})}

    @staticmethod
    def _publish(job_id, entry, reason, result, progress):
        """What WanGP's job thread says of a job: a change raises the revision and wakes every request that waits for it. It
        always returns: an error raised in a callback would end the job in WanGP."""
        with entry['lock']:
            if result is None and all(k in entry['progress'] and entry['progress'][k] == v for k, v in progress.items()):
                return
            entry['progress'].update(progress)
            if result is not None:
                entry['result'], entry['stop'] = result, False
            entry['revision'] += 1
            revision, waiters = entry['revision'], list(entry['waiters'])
        said = partial(trace, 'job.revision', lambda: dict(job=job_id, revision=revision, reason=reason, progress=entry['progress'], result=result, waiters=len(waiters)))
        for stage, step in [('trace', said), *(('wake', wake) for wake in waiters)]:
            try:
                step()
            except Exception as error:
                log('wait.fail', job=job_id, revision=revision, stage=stage, error=repr(error), trace=traceback.format_exc())

    def _queued(self, job_id, entry):
        """WanGP's first status of a job comes once it has loaded it into its queue: a Stop that came before is carried out now,
        once. Under the lock one side does it: the Stop where the job is queued already, this where it is not."""
        with entry['lock']:
            due, entry['queued'], entry['stop'] = entry['stop'], True, False
        if due:
            try:
                self._stop(job_id, partial(self._said, job_id, time.monotonic(), deferred=True))
            except Exception:
                pass  # `_stop` printed it whole; WanGP's callback goes on, and so does the job.

    @staticmethod
    def _ended(entry):
        """A generate job has ended once `on_complete` handed its result over; WanGP marks it done after that."""
        return entry['result'] is not None or entry['job'].done

    def _render(self):
        """The render that holds the GPU, as the log names it — the helper's own job submitted and not done, WanGP's
        generation in progress or a task in WanGP's queue — or None."""
        for job_id, entry in self._jobs.items():
            if entry['kind'] == 'generate' and not self._ended(entry):
                return dict(job=job_id, since=_since(entry['started']), reason="the helper's render is submitted and not done")
        if self.is_generation_in_progress():
            return dict(job=None, since=None, reason='WanGP renders')
        if self.state.value.service._state['gen'].get('queue'):
            return dict(job=None, since=None, reason="WanGP's queue holds a task")
        return None

    def _job(self, payload):
        job_id = str(payload['job'])
        entry = self._jobs.get(job_id)
        if entry is None:
            return dict(kind=None, state='unknown', progress=None, files=[], error=None)
        if entry['kind'] == 'download':
            return {k: entry[k] for k in ('kind', 'state', 'progress', 'files', 'error')}
        return self._observed(job_id, entry)[0]

    def _observed(self, job_id, entry):
        """A generate job as `filmopen_job` answers it, and the revision its progress and end were read at."""
        with entry['lock']:
            revision, progress, result, done = entry['revision'], dict(entry['progress']), entry['result'], entry['job'].done
        gen = self.state.value.service._state['gen']
        if result is None and done:
            result = entry['job'].result()
        if result is not None:
            state = 'done' if result.success and result.generated_files else 'cancelled' if result.cancelled else 'failed'
            if state == 'done':
                with entry['measuring']:  # Two requests at the end read the files once.
                    if 'measured' not in entry:
                        entry['measured'] = [self._measure_file(f) for f in result.generated_files]
            return dict(kind='generate', state=state, progress=progress, files=result.generated_files, error=[str(e) for e in result.errors] or None,
                        **({'measured': entry['measured']} if state == 'done' else {})), revision
        queue = [t.get('params', {}).get('client_id') for t in gen.get('queue', []) or [] if isinstance(t, dict)]
        running = bool(queue) and queue[0] == job_id and bool(gen.get('in_progress'))
        return dict(kind='generate', state='running' if running else 'queued', progress=dict(progress, download=gen.get('download_progress') if running else None), files=[], error=None), revision

    async def _wait(self, job_id, seen):
        """`GET /filmopen/job/{id}/wait?seen=<revision>`: `filmopen_job`'s object and its `revision`, held while `seen` is the
        present revision of a render that has not ended. It holds no worker thread; WanGP's job thread wakes this loop."""
        started, stage = time.monotonic(), 'look'
        elapsed = lambda: int((time.monotonic() - started) * 1000)
        trace('wait.start', lambda: dict(job=job_id, seen=seen))
        try:
            entry, revision = self._jobs.get(job_id), None
            if entry is None or entry['kind'] == 'download':
                reason = 'unknown to this helper' if entry is None else 'a model download is not waited for'
                answer = self._job({'job': job_id})
            else:
                loop, changed = asyncio.get_running_loop(), asyncio.Event()
                wake = lambda: loop.call_soon_threadsafe(changed.set)
                with entry['lock']:
                    reason = 'the job has ended' if self._ended(entry) else 'no present revision was given' if seen != str(entry['revision']) else None
                    if reason is None:
                        entry['waiters'].add(wake)
                if reason is None:
                    stage, reason = 'wait', 'the request went before the job changed'
                    try:
                        await changed.wait()
                        reason = 'the job changed'
                    finally:
                        with entry['lock']:
                            entry['waiters'].discard(wake)
                        trace('wait.woken' if changed.is_set() else 'wait.left', lambda: dict(job=job_id, seen=seen, reason=reason, heldMs=elapsed()))
                stage = 'answer'
                answer, revision = await asyncio.to_thread(self._observed, job_id, entry)  # It may read a finished file from disk.
            answer = dict(answer, revision=revision)
            trace('wait.end', lambda: dict(job=job_id, seen=seen, reason=reason, answer=answer, elapsedMs=elapsed()))
            return 200, answer
        except Exception as error:
            log('wait.fail', job=job_id, seen=seen, stage=stage, error=repr(error), trace=traceback.format_exc(), elapsedMs=elapsed())
            return 500, dict(error='failed', message=f'{type(error).__name__}: {error}')

    @staticmethod
    def _said(job_id, started, outcome, reason, **values):
        trace('stop.end', lambda: dict(job=job_id, outcome=outcome, reason=reason, **values, elapsedMs=int((time.monotonic() - started) * 1000)))
        return outcome

    def _cancel(self, payload):
        job_id = str(payload['job'])
        entry, said, answer = self._jobs.get(job_id), partial(self._said, job_id, time.monotonic()), {'state': 'requested'}
        if entry is None:
            said('unknown', 'this helper has no such job')
            return {'state': 'unknown'}
        if self._job(payload)['state'] in ('done', 'failed', 'cancelled'):
            said('finished', 'the job has ended')
            return {'state': 'finished'}
        if entry['kind'] == 'download':
            entry['gen']['abort'] = True
            outcome = said('requested', 'a model download reads this flag')
        else:
            with entry['lock']:
                early = not entry['queued'] and not self._ended(entry)
                if early:
                    entry['stop'] = True
            if early:
                outcome = said('remembered', 'WanGP still loads the job: it is stopped at its first status, when it is in the queue')
                answer['message'] = 'WanGP is still loading this job. It will be stopped when WanGP has loaded it.'
            else:
                outcome = self._stop(job_id, said)
        log('job.cancel', job=job_id, outcome=outcome, reason='caller requested cancellation; terminal observation follows')
        return answer

    def _stop(self, job_id, said):
        """Stops this job alone, waiting or running, by its id in WanGP's queue: WanGP looks the id up again under its own lock.
        `SessionJob.cancel` is not used: its flag can reach WanGP's general abort after the job has gone, and end the next one."""
        stage, queue, queue_id = 'list', None, None
        try:
            queue = self._session.list_queue()['tasks']
            queue_id = next((task['queue_id'] for task in queue if task['client_id'] == job_id), None)
            if queue_id is None:
                return said('missing', "the job is not in WanGP's queue: nothing is stopped", queue=queue, queueId=None)
            stage = 'cancel'
            try:
                answer = self._session.cancel_queue_task(queue_id)
            except KeyError as error:
                return said('gone', 'the job left the queue after it was listed: nothing is stopped', queue=queue, queueId=queue_id, answer=str(error))
            return said(answer['status'], 'WanGP removed the waiting job, or signalled the running one', queue=queue, queueId=queue_id, answer=answer)
        except Exception as error:
            log('stop.fail', job=job_id, stage=stage, queue=queue, queueId=queue_id, error=repr(error), trace=traceback.format_exc())
            raise

    def _web_app(self):
        from fastapi import FastAPI
        from fastapi.responses import JSONResponse
        app = FastAPI()
        @app.get('/version')
        def version():  # /filmopen/version, a rented server's readiness probe; it reads nothing but VERSION.
            started = time.monotonic()
            log('version.request', path='/filmopen/version')
            answer = {'filmopen_wan2gp': VERSION}
            log('version.answer', status=200, answer=answer, elapsedMs=int((time.monotonic() - started) * 1000))
            return JSONResponse(answer)
        @app.get('/job/{job_id}/wait')
        async def wait(job_id: str, seen: str = ''):
            status, answer = await self._wait(job_id, seen)
            return JSONResponse(json.loads(json.dumps(answer, default=str)), status_code=status)  # as the six events write it
        @app.post('/v1/chat/completions')
        def chat(body: dict):  # A plain def: FastAPI runs it on a worker thread, so a long generation blocks no other request.
            status, answer = self._complete(body)
            return JSONResponse(answer, status_code=status)
        return app

    def _complete(self, body):
        """One completion on the engine WanGP is set to: {text, tool_calls, usage, finish}, or {error, message}."""
        started, stage = time.monotonic(), 'engine'
        def answer(status, value):
            log('complete.answer', status=status, answer=value, elapsedMs=int((time.monotonic() - started) * 1000))
            return status, value
        log('complete.call', body=body)
        try:
            from shared.remote_llm.config import LOCAL_ENGINE_TO_ENHANCER_ID
            requested, switch = body.get('model'), False
            wanted = LOCAL_ENGINE_TO_ENHANCER_ID.get(requested)
            if wanted is None:
                log('complete.engine', requested=requested, decision='unknown')
                return answer(409, dict(error='unknown-engine', message=f'WanGP has no local LLM named {requested}'))
            with self._lock:  # The render's admission reads `_llm` under this lock too: one decision for both.
                holder = self._render()
                if holder:
                    holder['holder'] = 'render'
                elif self._llm.acquire(blocking=False):
                    self._text = _since(started)
                else:
                    holder = dict(holder='text', job=None, since=self._text, reason='another completion runs')
            if holder:
                log('gpu.busy', refused='text', **holder)
                log('complete.decided', decision='busy', reason=holder['reason'])
                doing = 'rendering' if holder['holder'] == 'render' else 'answering another text request'
                return answer(409, dict(error='busy', message=f'WanGP is busy {doing}; try again when it finishes'))
            cfg, ids, maximum, outcome = self.server_config, None, None, None
            try:
                self._gpu_reset()
                stage = 'input'
                tools, maximum = body.get('tools') or None, int(body['max_tokens'])
                messages = [self._message(m) for m in body['messages']]
                stage = 'load'
                log('complete.load.start', engine=requested)
                # The engine the request names. WanGP's loader reads it from WanGP's shared config, so WanGP's
                # engine, the values to put back and the switch are read and decided under WanGP's own config lock, and the
                # requested values stand there only while it loads: a save WanGP makes meanwhile waits, and writes
                # WanGP's own values. The engine stays loaded for this answer; a reset after it makes WanGP's next own use load its
                # engine again.
                from shared.utils.config_store import config_lock
                waited = time.monotonic()
                with config_lock:
                    held = time.monotonic()
                    try:
                        actual = self._engine()
                        own = (cfg.get('enhancer_enabled', 0), cfg.get('prompt_enhancer_quantization'))
                        switch = requested != actual
                        log('complete.engine', requested=requested, actual=actual, own=own, decision='switch' if switch else 'run',
                            waitedMs=int((held - waited) * 1000), reason="read under WanGP's config lock; its saves wait while the loader runs")
                        # The restoring try opens before the switch's reset, so WanGP's values are put back however
                        # the reset or the load ends.
                        try:
                            if switch:
                                cfg['enhancer_enabled'], cfg['prompt_enhancer_quantization'] = wanted, self._quantization(requested, own[1])
                                self.reset_prompt_enhancer()
                                log('complete.engine.switched', engine=requested, enhancerEnabled=wanted, quantization=cfg['prompt_enhancer_quantization'])
                            model, _ = self.ensure_prompt_enhancer_loaded()
                        except Exception as error:
                            raise RuntimeError(f'WanGP could not load {requested}: {type(error).__name__}: {error}') from error
                        finally:
                            if switch:
                                cfg['enhancer_enabled'], cfg['prompt_enhancer_quantization'] = own
                                log('complete.engine.restored', engine=actual, enhancerEnabled=own[0], quantization=own[1])
                    finally:
                        log('complete.engine.unlocked', engine=requested, heldMs=int((time.monotonic() - held) * 1000))
                log('complete.load.end', engine=requested, elapsedMs=int((time.monotonic() - started) * 1000))
                from shared.prompt_enhancer.qwen35_assistant_runtime import (Qwen35AssistantRuntime, extract_tool_calls,
                    render_assistant_messages, strip_tool_blocks, strip_trailing_stop_markup)
                stage = 'render'
                runtime = Qwen35AssistantRuntime(model)
                ids = render_assistant_messages(runtime.tokenizer, messages, tools, add_generation_prompt=True, thinking_enabled=False)
                log('complete.input', messages=messages, tools=tools, format='native', inputTokens=len(ids), maxTokens=maximum)
                stage = 'generate'
                # The engine is sized at priming from the model's minimum context: WanGP's loader leaves the prompt enhancer's 8000
                # (qwen35_text.py:1472), and a longer prompt then has one token to answer. As Deepy does (shared/deepy/engine.py:7891),
                # the hint is this prompt and its maximum answer; WanGP's value is put back after the answer.
                was = getattr(model, '_prompt_enhancer_min_model_len_hint', None)
                model._prompt_enhancer_min_model_len_hint = len(ids) + maximum
                log('complete.context', inputTokens=len(ids), maxTokens=maximum, hint=len(ids) + maximum, was=was)
                try:
                    runtime.prime_context(ids, seed=0)
                    result = runtime.generate_segment(max_new_tokens=maximum, seed=0, do_sample=False, temperature=None,
                                                      top_p=None, top_k=None, thinking_enabled=False)
                finally:
                    model._prompt_enhancer_min_model_len_hint = was
                log('complete.output', raw=result.raw_text, stop=result.stop_reason, outputTokens=result.token_count)
                outcome = result.stop_reason
            except Exception as error:
                outcome = f'{type(error).__name__}: {error}'
                raise
            finally:
                try:  # Whatever fails here, the call is measured and the GPU given back: renders wait only on a running completion.
                    if switch:
                        self.reset_prompt_enhancer()  # WanGP's next own use loads its engine again.
                        log('complete.engine.reset', engine=requested, reason="WanGP's next own use loads its own engine")
                except Exception as error:
                    outcome = f'{outcome}; engine reset failed: {type(error).__name__}: {error}'
                    raise
                finally:
                    try:
                        self._measure(requested, ids, maximum, started, outcome)
                    finally:
                        self._llm.release()
            usage = dict(inputTokens=len(ids), outputTokens=result.token_count)
            # Before any decoding: an answer stopped at its maximum is refused where tools were offered,
            # where it holds tool markup (offered or not) or where no words came; only words alone keep `length`.
            if result.stop_reason in ('max_tokens', 'context_limit'):
                marked = re.search(r'<\s*/?\s*tool_call\s*>', result.raw_text, re.IGNORECASE) is not None  # as WanGP's own scanner reads a tag
                words = strip_trailing_stop_markup(result.raw_text).strip()
                if tools or marked or not words:
                    log('complete.decided', decision='cutOff', stop=result.stop_reason, tools=bool(tools), calls=marked, words=len(words))
                    return answer(422, dict(error='cutOff', message=f'The local model stopped at its output maximum ({maximum} tokens) before it finished', usage=usage))
            stage = 'decode'
            calls = extract_tool_calls(result.raw_text) if tools else []
            text = strip_trailing_stop_markup(strip_tool_blocks(result.raw_text) if calls else result.raw_text).strip()
            finish = 'tool_calls' if calls else 'length' if result.stop_reason in ('max_tokens', 'context_limit') else 'stop'
            log('complete.decided', decision='calls' if calls else 'length' if finish == 'length' else 'words', stop=result.stop_reason, calls=len(calls))
            return answer(200, dict(text=text, finish=finish, usage=usage, tool_calls=[
                dict(id=f'call_{i}', type='function', function=dict(name=c['name'], arguments=json.dumps(c['arguments'])))
                for i, c in enumerate(calls, 1)]))
        except Exception as error:
            log('complete.fail', stage=stage, error=repr(error), trace=traceback.format_exc())
            return answer(500, dict(error='failed', message=str(error) if stage == 'load' else f'{type(error).__name__}: {error}'))

    @staticmethod
    def _gpu_reset():
        """Starts the peak VRAM counter at an admission, so a measure is this call's and not the process's lifetime peak."""
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    @staticmethod
    def _measure(model, ids, maximum, started, outcome):
        """What one admitted completion took — peak VRAM since its admission, WanGP's RAM, the time and how it
        ended; measured, never bounded. A WanGP that dies leaves no line: its terminal's last lines and dmesg stand in. A
        measure that fails is logged and changes nothing: the answer, or the error that ended the call, stands."""
        values = dict(model=model, inputTokens=None if ids is None else len(ids), maxTokens=maximum,
                      ms=int((time.monotonic() - started) * 1000), outcome=outcome)
        try:
            import psutil
            import torch
            cuda = torch.cuda.is_available()
            values.update(peakVram=torch.cuda.max_memory_allocated() if cuda else None,
                          peakReserved=torch.cuda.max_memory_reserved() if cuda else None,
                          ram=psutil.Process().memory_info().rss, ramUsed=psutil.virtual_memory().used)
        except Exception as error:
            values.update(measureError=f'{type(error).__name__}: {error}')
        log('complete.measure', **values)

    @staticmethod
    def _message(message):
        """A chat-completions message as Qwen's chat template takes it: text parts joined, call arguments as objects."""
        content = message.get('content')
        if isinstance(content, list):
            content = '\n'.join(part.get('text', '') for part in content if part.get('type') == 'text')
        rewritten = dict(role=message['role'], content=content or '')
        if message.get('tool_calls'):
            rewritten['tool_calls'] = [dict(call, function=dict(call['function'], arguments=json.loads(call['function']['arguments'])))
                                       for call in message['tool_calls']]
        if message.get('tool_call_id'):
            rewritten['tool_call_id'] = message['tool_call_id']
        return rewritten

    def create_ui(self):
        # WanGP hands the requested globals over after setup_ui (plugins.py:2004), skipping a name it lacks and setting a
        # restricted one to None (:1876-1880); this is the helper's first code after that.
        for name in GLOBALS:
            if getattr(self, name, None) is None:
                log('helper.global.missing', name=name, reason='requested in setup_ui and not handed over by WanGP; the helper fails where it uses it')
        gr.Markdown('FilmOpen helper ' + VERSION)
        for name, handler in (('info', self._info), ('models', self._models), ('download', self._download_models), ('generate', self._generate), ('job', self._job), ('cancel', self._cancel)):
            box_in, box_out = gr.Textbox(visible=False), gr.Textbox(visible=False)
            def run(text, name=name, handler=handler):
                started = time.monotonic()
                log('filmopen_' + name + '.call', text=text)
                try:
                    answer = handler(json.loads(text))
                except Exception as error:
                    log('filmopen_' + name + '.fail', error=repr(error), trace=traceback.format_exc())
                    answer = {'error': f'{type(error).__name__}: {error}'}
                log('filmopen_' + name + '.answer', answer=answer, elapsedMs=int((time.monotonic() - started) * 1000))
                return json.dumps(answer, default=str)
            box_in.submit(run, inputs=[box_in], outputs=[box_out], api_name='filmopen_' + name)
