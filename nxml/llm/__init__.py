import os
import re

import requests
import json

import time
import base64
import threading
from html import escape as esc
from typing import Optional

from nwebclient import NWebClient
from nwebclient import runner as r
from nwebclient.runner import op
from nwebclient import base as b
from nwebclient import web as w
from nwebclient import util as u
from nwebclient import crypt
from nwebclient import dev as d
from nwebclient.dev import Param, PStr

from nxml import nlp
from nxml.store import NwebTable, nweb_store_of, parse_tags
from nxml.webui import COPY_CSS


class BaseLLM(r.BaseJobExecutor):
    """
    Basisklasse für LLM-Runner, die Prompts (auch verschlüsselt als cprompt) an ein Sprachmodell weitergeben.
    """
    TAGS = ['llm']

    def __init__(self, type='llm'):
        super().__init__()
        self.type = type
        self.count = 0
        self.define_vars('count')
        self.define_sig(Param('prompt', 'str')).set_description("Sendet einen Prompt an das LLM")\
            .r_success(response='str')
        self.define_sig(Param('cprompt', 'str')).set_description("Verschlüsselter Prompt (NPY_KEY), Antwort verschlüsselt")\
            .r_success(response='str')

    def prompt(self, prompt, data={}):
        pass

    def cprompt(self, data: dict):
        from nwebclient import crypt
        args = u.Args()
        pw = args.get('NPY_KEY', 'xxx')
        result = self.prompt(crypt.decrypt_message(data['cprompt'], pw))
        return self.success('ok', response=crypt.encrypt_message(result['response'], pw))

    def execute(self, data):
        if 'prompt' in data:
            self.count += 1
            return self.prompt(data['prompt'], data)
        if 'cprompt' in data:
            return self.cprompt(data)
        return super().execute(data)

    LLM_PAGES = [('index', 'Prompt'), ('queue', 'Queue')]

    def part_llm_nav(self, p: b.Page, name):
        p.nav(*[(title, self.link(page)) for page, title in self.LLM_PAGES], active=self.link(name))

    def part_queue(self, p: b.Page, params={}):
        """ ausstehende Prompts dieses LLM aus queue_prompts (LlmQueue) """
        self.part_llm_nav(p, 'queue')
        part_queue_prompts(p, self)

    def part_index(self, p: b.Page, params={}):
        self.part_llm_nav(p, 'index')
        #p.input('prompt', id='prompt')
        p('<textarea style="width:90%; height:300px" name="prompt" id="prompt"></textarea>')
        func = """
            function x(data) {
                var resp = data["response"].replace('\\n', '<br />');
                document.getElementById("result_view").innerHTML = resp; 
            }
        """
        p(w.button_js("Prompt", 'exec_job_p({"type": "' + self.type + '", "prompt": "#prompt"}, '+func+')'))
        p.div('', id='result_view')
        p.pre('', id='result')


class RLLM(BaseLLM):
    """
      nxml.llm:RLLM
    """

    def __init__(self, type='rllm', args: u.Args = None):
        super().__init__(type)
        if args is None:
            args = u.Args()
        self.count = 0
        self.args = args

    def prompt(self, prompt, data):
        self.count += 1
        prompt = data['prompt']
        url = self.args.get('LLM_URL')
        pw = self.args.get('NPY_KEY', '')
        cprompt = crypt.encrypt_message(prompt, pw)
        resp = requests.post(url, {
            'cprompt': cprompt
        })
        try:
            result = json.loads(resp.text)
            text = crypt.decrypt_message(result['response'], pw)
            return self.success('ok', response=text, count=self.count)
        except Exception as e:
            return self.fail(str(e), response_text=resp.text, status_code=resp.status_code)


class OLLama(BaseLLM):
    """
    Schickt Prompts an ein lokal laufendes Ollama-Modell.
    """

    MODULES = ['ollama']
    TAGS = ['llm']

    def __init__(self, type='ollm', model=None, args: u.Args = None):
        super().__init__(type)
        import ollama as o
        if args is None:
            args = u.Args()
        if model is None:
            model = args.get('ollama_model', 'llama3')
        self.model = model
        self.ollama = o

    def prompt(self, prompt, data={}):
        response = self.ollama.generate(model=self.model, prompt=prompt)
        return self.success('ok', response=str(response.response))


class OLLamaDockerd(BaseLLM):
    """
    Startet Ollama als Docker-Container und schickt Prompts an das darin geladene Modell.
    """

    def __init__(self, type='ollm', model='llama3.2'):
        super().__init__(type)
        self.model = model
        self.define_vars('model')
        import docker
        self.docker = docker.from_env()
        self.inner = OLLama()
        if self.exists():
            self.start()
        else:
            # docker run -d -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama
            self.container = self.docker.containers.run("ollama/ollama", detach=True, name='ollama', port=11434) # remove
            self.delayed(30, self.docker_load)

    def docker_load(self):
        self.container.exec_run('ollama run ' + self.model, detach=True)

    def start(self):
        for c in self.docker.containers.list():
            if c.name == 'ollama':
                c.start()

    def exists(self):
        for c in self.docker.containers.list():
            if c.name == 'ollama':
                return True
        return False

    def execute(self, data):
        return self.inner.execute(data)


class LMStudioError(Exception):
    pass


class LMStudioUiMixin:
    """
    Signaturen und UI (Status, Modelle, Chat, Embeddings) von LMStudio, auch für RemoteLmStudio.
    Die Seiten rufen die Ops per Job auf; lmstudio_cfg()['remote'] schaltet auf asynchrone Jobs um.
    """

    # erlaubte lms-Befehle für op=cli (nur lesend)
    CLI_COMMANDS = {
        'status': ['status'],
        'version': ['version'],
        'ps': ['ps'],
        'ls': ['ls'],
        'server_status': ['server', 'status'],
        'daemon_status': ['daemon', 'status'],
        'runtime_ls': ['runtime', 'ls'],
        'runtime_survey': ['runtime', 'survey']
    }

    def define_lmstudio_sigs(self):
        chat = [d.PStr('model', ''), d.PStr('system', ''), d.NP('temperature', 'float', 0.7),
                d.PInt('max_tokens', -1)]
        self.define_sig(d.PStr('op', 'status'))\
            .set_description("Server-URL, Erreichbarkeit, geladene Modelle und CLI")\
            .r(success='bool', url='str', online='bool', loaded='list', cli='str')
        self.define_sig(d.PStr('op', 'models'), d.PStr('kind', ''))\
            .set_description("Alle Modelle mit state (loaded/not-loaded), kind: llm, embedding oder leer")\
            .r(success='bool', models='list')
        self.define_sig(d.PStr('op', 'chat'), d.Param('messages', 'list'), *chat, d.PStr('image', ''))\
            .set_description("Chat (/v1/chat/completions), messages als Liste oder JSON, "
                             "image: Base64-Bild für Vision-Modelle zur letzten Nachricht")\
            .r(success='bool', response='str', reasoning='str', model='str', usage='dict', stats='dict')
        self.define_sig(d.PStr('op', 'chat'), d.Param('prompt'), *chat)\
            .set_description("Einzelner Prompt mit optionalem Systemprompt").r(success='bool', response='str')
        self.define_sig(d.PStr('op', 'completion'), d.Param('prompt'), d.PStr('model', ''),
                        d.NP('temperature', 'float', 0.7), d.PInt('max_tokens', 256))\
            .set_description("Textvervollständigung ohne Chat-Template (/v1/completions)")\
            .r(success='bool', response='str', usage='dict')
        self.define_sig(d.PStr('op', 'embed'), d.Param('input'), d.PStr('model', ''))\
            .set_description("Embeddings (/v1/embeddings), input: Text oder JSON-Liste von Texten")\
            .r(success='bool', embedding='list', embeddings='list', dims='int')
        self.define_sig(d.PStr('op', 'load'), d.Param('model'), d.PInt('context_length', 0),
                        d.PStr('gpu', ''), d.PInt('ttl', 0), d.PStr('identifier', ''))\
            .set_description("Modell laden (REST), gpu (off, max, 0-1), ttl (s) und identifier über das lms-CLI")\
            .r(success='bool', instance_id='str')
        self.define_sig(d.PStr('op', 'unload'), d.PStr('instance_id', ''), d.PInt('all', 0))\
            .set_description("Modell-Instanz entladen, all=1 entlädt alle").r(success='bool', unloaded='list')
        self.define_sig(d.PStr('op', 'download'), d.Param('model'), d.PStr('quantization', ''))\
            .set_description("Modell herunterladen (z.B. qwen/qwen3-4b oder Hugging-Face-URL), "
                             "Fortschritt über op=download_status").r(success='bool', job_id='str', status='str')
        self.define_sig(d.PStr('op', 'download_status'), d.Param('job_id'))\
            .set_description("Fortschritt eines Downloads")\
            .r(success='bool', status='str', downloaded_bytes='int', total_size_bytes='int')
        self.define_sig(d.PStr('op', 'server_start'), d.PInt('port', 0), d.PStr('bind', ''), d.PInt('cors', 0))\
            .set_description("LM Studio (Daemon) und Server über das lms-CLI starten, port=0: Port aus der URL")\
            .r(success='bool', output='str')
        self.define_sig(d.PStr('op', 'server_stop')).set_description("Server über das lms-CLI stoppen")\
            .r(success='bool', output='str')
        self.define_sig(d.PStr('op', 'daemon'), d.PStr('action', 'up'))\
            .set_description("LM-Studio-Daemon (llmster) starten oder beenden: action=up, down, status")\
            .r(success='bool', output='str')
        self.define_sig(d.PStr('op', 'cli'), d.PStr('cmd', 'status'))\
            .set_description("Lesender lms-Befehl: " + ', '.join(self.CLI_COMMANDS))\
            .r(success='bool', output='str')

    def lmstudio_cfg(self) -> dict:
        """ Konfiguration für das JS der Seiten """
        return {'type': self.type, 'url': self.url, 'model': self.model, 'embedding_model': self.embedding_model}

    # -- Web --

    PAGES = [('index', 'Status'), ('models', 'Modelle'), ('chat', 'Chat'), ('embeddings', 'Embeddings'),
             ('queue', 'Queue')]

    def part_page(self, p: b.Page, name, html, js):
        p.nav(*[(title, self.link(page)) for page, title in self.PAGES], active=self.link(name))
        cfg = self.lmstudio_cfg()
        remote = '<div class="lms-msg" id="lms-remote"></div>' if cfg.get('remote') else ''
        cfg = json.dumps(cfg).replace('</', '<\\/')
        p(f'<style>{LMSTUDIO_CSS}{COPY_CSS}</style>')
        p(f'<div class="lms">{remote}{html}</div>')
        # eigener Scope, damit $ nicht jQuery überdeckt
        p(f'<script>(function() {{\nconst LMS = {cfg};\n{LMSTUDIO_JS}\n{js}\n}})();</script>')

    def part_index(self, p: b.Page, params={}):
        self.part_page(p, 'index', LMSTUDIO_STATUS_HTML, LMSTUDIO_STATUS_JS)

    def part_models(self, p: b.Page, params={}):
        self.part_page(p, 'models', LMSTUDIO_MODELS_HTML, LMSTUDIO_MODELS_JS)

    def part_chat(self, p: b.Page, params={}):
        self.part_page(p, 'chat', LMSTUDIO_CHAT_HTML, LMSTUDIO_CHAT_JS)

    def part_embeddings(self, p: b.Page, params={}):
        self.part_page(p, 'embeddings', LMSTUDIO_EMBED_HTML, LMSTUDIO_EMBED_JS)

    def part_queue(self, p: b.Page, params={}):
        p.nav(*[(title, self.link(page)) for page, title in self.PAGES], active=self.link('queue'))
        part_queue_prompts(p, self)


class LMStudio(LMStudioUiMixin, BaseLLM):
    """
    Nutzt einen LM-Studio-Server (Standard http://localhost:1234):
    OpenAI-kompatible API (/v1/chat/completions, /v1/completions, /v1/embeddings) für Chat, Completion und
    Embeddings, native REST-API (/api/v1, ältere Versionen /api/v0) für Modelle, Laden, Entladen und Download.
    Das lms-CLI startet Daemon und Server, falls LM Studio lokal installiert ist.

    UI: Status/Server -> Modelle -> Chat -> Embeddings

    Konfiguration: LMSTUDIO_URL, LMSTUDIO_MODEL, LMSTUDIO_EMBEDDING_MODEL, LMSTUDIO_LMS (Pfad zu lms)
    """

    TAGS = ['llm']
    ANSI = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')

    def __init__(self, type='lmstudio', url=None, model=None, embedding_model=None, lms=None, timeout=600,
                 args: u.Args = None):
        """
            :param url: Server-URL, Standard LMSTUDIO_URL oder http://localhost:1234
            :param model: Standard-Modell für prompt/chat, sonst das erste geladene LLM
            :param lms: Pfad zum lms-CLI, sonst LMSTUDIO_LMS, PATH oder ~/.lmstudio/bin
        """
        super().__init__(type)
        if args is None:
            args = u.Args()
        self.url = (url or args.get('LMSTUDIO_URL', 'http://localhost:1234')).rstrip('/')
        self.model = model or args.get('LMSTUDIO_MODEL', '')
        self.embedding_model = embedding_model or args.get('LMSTUDIO_EMBEDDING_MODEL', '')
        self.lms = lms or args.get('LMSTUDIO_LMS', None) or self.find_lms()
        self.timeout = float(timeout)
        self.define_vars('url', 'model', 'embedding_model', 'lms')
        self.define_lmstudio_sigs()

    # -- HTTP --

    def api(self, path, payload=None, method=None, timeout=None):
        method = method or ('POST' if payload is not None else 'GET')
        try:
            resp = requests.request(method, self.url + path, json=payload, timeout=timeout or self.timeout)
        except requests.exceptions.ConnectionError:
            raise LMStudioError(f'LM Studio unter {self.url} nicht erreichbar (Server gestartet?)')
        try:
            data = resp.json()
        except ValueError:
            data = {'text': resp.text}
        if resp.status_code >= 400:
            error = data.get('error', data.get('text', resp.status_code)) if isinstance(data, dict) else data
            if isinstance(error, dict):
                error = error.get('message', str(error))
            raise LMStudioError(f'{path}: {error}')
        return data

    def online(self):
        try:
            self.api('/v1/models', timeout=3)
            return True
        except Exception:
            return False

    # -- Modelle --

    @staticmethod
    def kind(model_type):
        """ llm, vlm, embedding(s) -> llm oder embedding """
        return 'embedding' if str(model_type).startswith('embedding') else 'llm'

    def models(self) -> list:
        """ Modelle der nativen API, einheitlich für /api/v1 und /api/v0 """
        try:
            data = self.api('/api/v1/models', timeout=10)
            res = []
            for m in data.get('models', []):
                q = m.get('quantization') or {}
                caps = m.get('capabilities') or {}
                instances = [i.get('id') for i in m.get('loaded_instances', [])]
                res.append({
                    'id': m.get('key'), 'type': m.get('type'), 'kind': self.kind(m.get('type')),
                    'name': m.get('display_name') or m.get('key'), 'publisher': m.get('publisher'),
                    'arch': m.get('architecture'), 'quantization': q.get('name') if isinstance(q, dict) else q,
                    'size_bytes': m.get('size_bytes'), 'params': m.get('params_string'),
                    'max_context_length': m.get('max_context_length'), 'format': m.get('format'),
                    'state': 'loaded' if instances else 'not-loaded', 'instances': instances,
                    'vision': bool(caps.get('vision')), 'tool_use': bool(caps.get('trained_for_tool_use')),
                    'contexts': [(i.get('config') or {}).get('context_length') for i in m.get('loaded_instances', [])]
                })
            return res
        except LMStudioError as e:
            if 'nicht erreichbar' in str(e):
                raise
        # ältere Versionen ohne /api/v1
        data = self.api('/api/v0/models', timeout=10)
        return [{
            'id': m.get('id'), 'type': m.get('type'), 'kind': self.kind(m.get('type')), 'name': m.get('id'),
            'publisher': m.get('publisher'), 'arch': m.get('arch'), 'quantization': m.get('quantization'),
            'size_bytes': None, 'params': None, 'max_context_length': m.get('max_context_length'),
            'format': m.get('compatibility_type'), 'state': m.get('state'),
            'instances': [m.get('id')] if m.get('state') == 'loaded' else [],
            'vision': m.get('type') == 'vlm', 'tool_use': 'tool_use' in m.get('capabilities', []), 'contexts': []
        } for m in data.get('data', [])]

    def default_model(self, kind='llm', model=''):
        """ Angegebenes, konfiguriertes oder erstes geladenes Modell der Art kind """
        if model:
            return model
        configured = self.embedding_model if kind == 'embedding' else self.model
        if configured:
            return configured
        models = [m for m in self.models() if m['kind'] == kind]
        for m in models:
            if m['instances']:
                return m['instances'][0]
        if models:
            # LM Studio lädt das Modell bei Bedarf (JIT)
            return models[0]['id']
        raise LMStudioError(f'Kein Modell vom Typ {kind} vorhanden')

    # -- Inferenz --

    @staticmethod
    def as_list(value):
        if isinstance(value, str):
            value = value.strip()
            if value.startswith('['):
                return json.loads(value)
            return [value]
        return list(value)

    @staticmethod
    def number(data, key, cast, default):
        value = data.get(key, '')
        return default if value in ('', None) else cast(value)

    def options(self, data, max_tokens=-1):
        res = {'temperature': self.number(data, 'temperature', float, 0.7)}
        n = self.number(data, 'max_tokens', int, max_tokens)
        if n > 0:
            res['max_tokens'] = n
        return res

    def chat(self, messages: list, data={}) -> dict:
        model = self.default_model('llm', data.get('model', ''))
        payload = {'model': model, 'messages': messages, 'stream': False, **self.options(data)}
        result = self.api('/v1/chat/completions', payload)
        message = result['choices'][0]['message']
        content = message.get('content') or ''
        reasoning = message.get('reasoning_content') or message.get('reasoning') or ''
        if not reasoning and '</think>' in content:
            reasoning, content = content.split('</think>', 1)
            reasoning = reasoning.replace('<think>', '')
        return {'response': remove_think(content).strip(), 'reasoning': reasoning.strip(),
                'model': result.get('model', model), 'usage': result.get('usage', {}),
                'stats': result.get('stats', {}), 'finish_reason': result['choices'][0].get('finish_reason')}

    def messages(self, data) -> list:
        if 'messages' in data and data['messages'] not in ('', None):
            messages = self.as_list(data['messages'])
        else:
            messages = [{'role': 'user', 'content': data['prompt']}]
        if data.get('system') and not any(m.get('role') == 'system' for m in messages):
            messages.insert(0, {'role': 'system', 'content': data['system']})
        if data.get('image'):
            image = data['image']
            if not image.startswith('data:'):
                image = 'data:image/jpeg;base64,' + image
            last = messages[-1]
            text = last['content'] if isinstance(last['content'], str) else ''
            last['content'] = [{'type': 'text', 'text': text}, {'type': 'image_url', 'image_url': {'url': image}}]
        return messages

    def prompt(self, prompt, data={}):
        try:
            return self.success('ok', **self.chat(self.messages({**data, 'prompt': prompt, 'messages': ''}), data))
        except Exception as e:
            return self.fail(str(e))

    def execute(self, data):
        if 'op' in data:
            # nicht in BaseLLM.execute, dort hat prompt Vorrang vor op
            return r.BaseJobExecutor.execute(self, data)
        return super().execute(data)

    def execute_chat(self, data):
        try:
            self.count += 1
            return self.success('ok', **self.chat(self.messages(data), data))
        except Exception as e:
            return self.fail(str(e))

    def execute_completion(self, data):
        try:
            model = self.default_model('llm', data.get('model', ''))
            result = self.api('/v1/completions', {'model': model, 'prompt': data['prompt'], 'stream': False,
                                                  **self.options(data, 256)})
            return self.success('ok', response=result['choices'][0].get('text', ''), model=result.get('model', model),
                                usage=result.get('usage', {}))
        except Exception as e:
            return self.fail(str(e))

    def embed(self, texts, model=''):
        model = self.default_model('embedding', model)
        result = self.api('/v1/embeddings', {'model': model, 'input': texts})
        return model, [e['embedding'] for e in sorted(result['data'], key=lambda e: e.get('index', 0))]

    def execute_embed(self, data):
        try:
            texts = self.as_list(data['input'])
            model, embeddings = self.embed(texts, data.get('model', ''))
            return self.success('ok', model=model, embedding=embeddings[0] if embeddings else [],
                                embeddings=embeddings, dims=len(embeddings[0]) if embeddings else 0)
        except Exception as e:
            return self.fail(str(e))

    # -- Verwaltung --

    def execute_status(self, data={}):
        res = {'url': self.url, 'online': self.online(), 'cli': self.lms or '', 'model': self.model,
               'embedding_model': self.embedding_model, 'loaded': [], 'count': 0}
        if res['online']:
            try:
                models = self.models()
                res['count'] = len(models)
                res['loaded'] = [{'id': i, 'model': m['id'], 'kind': m['kind']}
                                 for m in models for i in m['instances']]
            except Exception as e:
                res['message'] = str(e)
        return self.success(**res)

    def execute_models(self, data={}):
        try:
            models = self.models()
            if data.get('kind'):
                models = [m for m in models if m['kind'] == data['kind']]
            return self.success(models=models)
        except Exception as e:
            return self.fail(str(e))

    def execute_load(self, data):
        model = data['model']
        context_length = self.number(data, 'context_length', int, 0)
        cli_only = any(data.get(k) not in ('', None, '0', 0) for k in ['gpu', 'ttl', 'identifier'])
        if not cli_only:
            try:
                payload = {'model': model}
                if context_length > 0:
                    payload['context_length'] = context_length
                result = self.api('/api/v1/models/load', payload)
                return self.success('Geladen', **result)
            except LMStudioError as e:
                if self.lms is None or 'nicht erreichbar' in str(e):
                    return self.fail(str(e))
        args = ['load', model, '-y']
        if context_length > 0:
            args += ['-c', str(context_length)]
        for key, opt in [('gpu', '--gpu'), ('ttl', '--ttl'), ('identifier', '--identifier')]:
            if data.get(key) not in ('', None, '0', 0):
                args += [opt, str(data[key])]
        return self.cli_result(args, instance_id=data.get('identifier') or model)

    def execute_unload(self, data):
        try:
            if str(data.get('all', 0)) in ('1', 'true', 'True'):
                ids = [i for m in self.models() for i in m['instances']]
            else:
                ids = [data['instance_id']]
            for instance_id in ids:
                try:
                    self.api('/api/v1/models/unload', {'instance_id': instance_id})
                except LMStudioError as e:
                    if self.lms is None or 'nicht erreichbar' in str(e):
                        raise
                    self.cli(['unload', instance_id])
            return self.success('Entladen', unloaded=ids)
        except Exception as e:
            return self.fail(str(e))

    def execute_download(self, data):
        try:
            payload = {'model': data['model']}
            if data.get('quantization'):
                payload['quantization'] = data['quantization']
            return self.success(**self.api('/api/v1/models/download', payload))
        except Exception as e:
            return self.fail(str(e))

    def execute_download_status(self, data):
        try:
            job_id = data['job_id']
            if not re.fullmatch(r'[\w-]+', str(job_id)):
                raise ValueError(f'Invalid job_id {job_id!r}')
            return self.success(**self.api('/api/v1/models/download/status/' + job_id, timeout=10))
        except Exception as e:
            return self.fail(str(e))

    # -- lms-CLI --

    @staticmethod
    def find_lms():
        import shutil
        path = shutil.which('lms')
        if path:
            return path
        for name in ['lms.exe', 'lms']:
            path = os.path.join(os.path.expanduser('~'), '.lmstudio', 'bin', name)
            if os.path.isfile(path):
                return path
        return None

    def cli(self, args: list, timeout=300) -> str:
        if self.lms is None:
            raise LMStudioError('lms-CLI nicht gefunden (LMSTUDIO_LMS setzen oder LM Studio installieren)')
        import subprocess
        proc = subprocess.run([self.lms, *args], capture_output=True, text=True, encoding='utf-8',
                              errors='replace', timeout=timeout, stdin=subprocess.DEVNULL)
        output = self.ANSI.sub('', (proc.stdout or '') + (proc.stderr or '')).strip()
        if proc.returncode != 0:
            raise LMStudioError(output or f'lms {" ".join(args)}: Exit-Code {proc.returncode}')
        return output

    def cli_result(self, args, timeout=300, **kwargs):
        try:
            return self.success(output=self.cli(args, timeout), **kwargs)
        except Exception as e:
            return self.fail(str(e))

    def port(self):
        from urllib.parse import urlparse
        return urlparse(self.url).port or 1234

    def execute_server_start(self, data={}):
        output = []
        try:
            # startet LM Studio ohne Oberfläche, falls es nicht läuft
            output.append(self.cli(['daemon', 'up'], timeout=120))
        except Exception as e:
            output.append(str(e))
        port = self.number(data, 'port', int, 0) or self.port()
        args = ['server', 'start', '--port', str(port)]
        if data.get('bind'):
            args += ['--bind', data['bind']]
        if str(data.get('cors', 0)) in ('1', 'true', 'True'):
            args.append('--cors')
        try:
            output.append(self.cli(args, timeout=120))
            return self.success('Server gestartet', output='\n'.join(output), online=self.online())
        except Exception as e:
            return self.fail(str(e), output='\n'.join(output))

    def execute_server_stop(self, data={}):
        return self.cli_result(['server', 'stop'])

    def execute_daemon(self, data={}):
        action = data.get('action', 'up')
        if action not in ('up', 'down', 'status'):
            return self.fail(f'Unknown action {action!r}')
        return self.cli_result(['daemon', action], timeout=120)

    def execute_cli(self, data={}):
        cmd = data.get('cmd', 'status')
        if cmd not in self.CLI_COMMANDS:
            return self.fail(f'Unknown cmd {cmd!r}, erlaubt: ' + ', '.join(self.CLI_COMMANDS))
        return self.cli_result(self.CLI_COMMANDS[cmd], timeout=60)


LMSTUDIO_CSS = """
.lms { max-width: 1100px; }
.lms-row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin: 8px 0; }
.lms-row > label:first-child { min-width: 130px; }
.lms input[type=number] { width: 90px; }
.lms textarea { width: 100%; box-sizing: border-box; font: inherit; }
.lms-msg { margin: 6px 0; min-height: 1.2em; }
.lms-msg.error { color: #c33; }
.lms-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; background: #c33; margin-right: 6px; }
.lms-dot.on { background: #2a7; }
.lms-table { border-collapse: collapse; margin-top: 10px; }
.lms-table td, .lms-table th { border: 1px solid #8886; padding: 3px 8px; text-align: left; vertical-align: top; }
.lms-tag { font-size: 80%; border: 1px solid #8888; border-radius: 8px; padding: 0 5px; margin-right: 3px; }
.lms-loaded { color: #2a7; font-weight: bold; }
.lms-chat { border: 1px solid #8886; border-radius: 6px; padding: 8px; min-height: 120px; max-height: 60vh;
  overflow-y: auto; margin: 8px 0; }
.lms-m { margin: 6px 0; padding: 6px 10px; border-radius: 6px; white-space: pre-wrap; }
.lms-m.user { background: #4af2; }
.lms-m.assistant { background: #8882; }
.lms-m .lms-role { font-size: 80%; opacity: .7; display: block; }
.lms-m details { font-size: 90%; opacity: .8; }
.lms-m img { max-height: 120px; display: block; }
.lms-m-row { display: flex; gap: 8px; align-items: flex-start; }
.lms-m-body { flex: 1; min-width: 0; }
.lms-copy { flex: none; font-size: 80%; cursor: pointer; }
.lms pre { white-space: pre-wrap; max-height: 400px; overflow: auto; }
.lms-progress { height: 10px; background: #8884; border-radius: 5px; overflow: hidden; max-width: 500px; }
.lms-progress div { height: 100%; width: 0; background: #2a7; transition: width .2s; }
"""

LMSTUDIO_JS = r"""
const $ = (id) => document.getElementById(id);
function post(data) {
  const body = new URLSearchParams({ type: LMS.type, ...data });
  return fetch(location.protocol + '//' + location.host + '/', { method: 'POST', body: body }).then((r) => r.json());
}
// Remote: Job wird nur eingestellt (remote_guid), das Ergebnis per op=remote_result abholen
function job(data) {
  if (!LMS.remote) return post(data);
  return post({ ...data, async: 1 }).then((r) => {
    remoteStatus();
    return r.remote_guid ? remoteWait(r.remote_guid) : r;
  });
}
function remoteWait(guid) {
  return new Promise((ok) => setTimeout(ok, LMS.poll_ms)).then(() => post({ op: 'remote_result', guid: guid }))
    .then((r) => {
      remoteStatus();
      if (r.success && r.pending) return remoteWait(guid);
      return r.success ? r.result : r;
    });
}
function remoteStatus() {
  if (!LMS.remote) return;
  post({ op: 'remote_state' }).then((r) => {
    $('lms-remote').textContent = 'Remote: ' + r.status;
    $('lms-remote').classList.toggle('error', !!r.error);
  });
}
if (LMS.remote) { remoteStatus(); setInterval(remoteStatus, 5000); }
function msg(id, text, error) {
  const el = $(id);
  el.textContent = text || '';
  el.classList.toggle('error', !!error);
}
function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
}
function size(bytes) {
  if (!bytes) return '';
  const u = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  while (bytes >= 1024 && i < u.length - 1) { bytes /= 1024; i++; }
  return bytes.toFixed(i > 1 ? 1 : 0) + ' ' + u[i];
}
// Modellauswahl füllen: geladene zuerst, kind = llm oder embedding
function fillModels(select, kind, preferred) {
  return job({ op: 'models', kind: kind }).then((r) => {
    select.innerHTML = '';
    if (!r.success) { select.add(new Option('- ' + r.message + ' -', '')); return r; }
    const models = r.models.slice().sort((a, b) => (b.instances.length > 0) - (a.instances.length > 0));
    models.forEach((m) => {
      const ids = m.instances.length ? m.instances : [m.id];
      ids.forEach((id) => select.add(new Option(id + (m.instances.length ? ' (geladen)' : ''), id)));
    });
    if (!models.length) select.add(new Option('- kein Modell -', ''));
    if (preferred) select.value = preferred;
    return r;
  });
}
"""

LMSTUDIO_STATUS_HTML = """
<h2>Server</h2>
<div class="lms-row"><label>URL</label><code id="lms-url"></code></div>
<div class="lms-row"><label>Status</label><span><span class="lms-dot" id="lms-dot"></span><span id="lms-state">...</span></span></div>
<div class="lms-row"><label>Geladene Modelle</label><span id="lms-loaded"></span></div>
<div class="lms-row"><label>lms-CLI</label><code id="lms-cli"></code></div>
<div class="lms-row"><label>Server</label>
  <button id="lms-start">Starten</button><button id="lms-stop">Stoppen</button>
  <label><input type="checkbox" id="lms-cors" /> CORS</label>
  <label><input type="checkbox" id="lms-lan" /> im Netzwerk (0.0.0.0)</label>
  <button id="lms-refresh">Aktualisieren</button></div>
<div class="lms-row"><label>LM Studio (Daemon)</label>
  <button data-daemon="up">Starten</button><button data-daemon="down">Beenden</button>
  <button data-daemon="status">Status</button></div>
<div class="lms-msg" id="lms-msg"></div>
<h2>CLI</h2>
<div class="lms-row">
  <button data-cli="status">lms status</button><button data-cli="version">version</button>
  <button data-cli="ps">ps</button><button data-cli="ls">ls</button>
  <button data-cli="runtime_ls">runtime ls</button><button data-cli="runtime_survey">runtime survey</button></div>
<pre id="lms-output"></pre>
"""

LMSTUDIO_STATUS_JS = r"""
(function() {
  function refresh() {
    job({ op: 'status' }).then((r) => {
      $('lms-url').textContent = r.url;
      $('lms-dot').classList.toggle('on', r.online);
      $('lms-state').textContent = r.online ? 'online, ' + r.count + ' Modelle' : 'nicht erreichbar';
      $('lms-loaded').innerHTML = r.loaded.length
        ? r.loaded.map((m) => '<span class="lms-tag">' + esc(m.kind) + '</span>' + esc(m.id)).join('<br />') : '-';
      $('lms-cli').textContent = r.cli || 'nicht gefunden';
      document.querySelectorAll('[data-cli],[data-daemon],#lms-start,#lms-stop').forEach((b) => b.disabled = !r.cli);
    });
  }
  function output(r) {
    msg('lms-msg', r.success ? (r.message || 'ok') : r.message, !r.success);
    $('lms-output').textContent = r.output || '';
    refresh();
  }
  $('lms-start').addEventListener('click', () => {
    msg('lms-msg', 'Starte LM Studio und Server ...');
    $('lms-output').textContent = '';
    job({ op: 'server_start', cors: $('lms-cors').checked ? 1 : 0, bind: $('lms-lan').checked ? '0.0.0.0' : '' }).then(output);
  });
  $('lms-stop').addEventListener('click', () => job({ op: 'server_stop' }).then(output));
  $('lms-refresh').addEventListener('click', refresh);
  document.querySelectorAll('[data-daemon]').forEach((b) => b.addEventListener('click', () => {
    msg('lms-msg', 'lms daemon ' + b.dataset.daemon + ' ...');
    job({ op: 'daemon', action: b.dataset.daemon }).then(output);
  }));
  document.querySelectorAll('[data-cli]').forEach((b) => b.addEventListener('click', () => {
    $('lms-output').textContent = '...';
    job({ op: 'cli', cmd: b.dataset.cli }).then((r) => { $('lms-output').textContent = r.success ? r.output : r.message; });
  }));
  refresh();
})();
"""

LMSTUDIO_MODELS_HTML = """
<h2>Modelle</h2>
<div class="lms-row"><label>Filter</label>
  <select id="lms-kind"><option value="">alle</option><option value="llm">LLM</option>
    <option value="embedding">Embedding</option></select>
  <button id="lms-refresh">Aktualisieren</button><button id="lms-unload-all">Alle entladen</button></div>
<div class="lms-row"><label>Laden mit</label>
  Kontext <input type="number" id="lms-ctx" min="0" step="1024" value="0" title="0 = Standard" />
  GPU <select id="lms-gpu" title="Über das lms-CLI"><option value="">automatisch</option><option value="max">max</option>
    <option value="0.5">50 %</option><option value="off">aus</option></select>
  TTL (s) <input type="number" id="lms-ttl" min="0" value="0" title="Über das lms-CLI, entlädt nach Leerlauf" /></div>
<div class="lms-msg" id="lms-msg"></div>
<table class="lms-table" id="lms-table">
  <thead><tr><th>Modell</th><th>Typ</th><th>Parameter</th><th>Quant.</th><th>Größe</th><th>max. Kontext</th>
    <th>Status</th><th></th></tr></thead>
  <tbody></tbody>
</table>
<h2>Herunterladen</h2>
<div class="lms-row"><label for="lms-dl">Modell</label>
  <input type="text" id="lms-dl" style="width: 360px" placeholder="qwen/qwen3-4b oder Hugging-Face-URL" />
  <input type="text" id="lms-dl-q" style="width: 90px" placeholder="Quant." title="optional, z.B. q4_k_m" />
  <button id="lms-dl-btn">Herunterladen</button></div>
<div class="lms-progress"><div id="lms-dl-progress"></div></div>
<div class="lms-msg" id="lms-dl-msg"></div>
"""

LMSTUDIO_MODELS_JS = r"""
(function() {
  const tbody = document.querySelector('#lms-table tbody');
  // keep: Meldung einer Aktion stehen lassen
  function refresh(keep) {
    job({ op: 'models', kind: $('lms-kind').value }).then((r) => {
      if (!r.success) { msg('lms-msg', r.message, true); return; }
      tbody.innerHTML = '';
      r.models.forEach((m) => {
        const tr = document.createElement('tr');
        const tags = (m.vision ? '<span class="lms-tag">Vision</span>' : '') + (m.tool_use ? '<span class="lms-tag">Tools</span>' : '');
        const state = m.instances.length
          ? '<span class="lms-loaded">geladen</span><br />' + m.instances.map((id, i) =>
              esc(id) + (m.contexts[i] ? ' (' + m.contexts[i] + ')' : '') +
              ' <button data-unload="' + esc(id) + '">Entladen</button>').join('<br />')
          : 'nicht geladen';
        tr.innerHTML = '<td><b>' + esc(m.name) + '</b><br /><code>' + esc(m.id) + '</code></td>' +
          '<td>' + esc(m.type) + '<br />' + tags + '</td><td>' + esc(m.params || '') + '</td>' +
          '<td>' + esc(m.quantization || '') + '</td><td>' + size(m.size_bytes) + '</td>' +
          '<td>' + esc(m.max_context_length || '') + '</td><td>' + state + '</td>' +
          '<td><button data-load="' + esc(m.id) + '">Laden</button></td>';
        tbody.appendChild(tr);
      });
      if (keep !== true) msg('lms-msg', r.models.length + ' Modelle');
    });
  }
  tbody.addEventListener('click', (e) => {
    const b = e.target;
    if (b.dataset.load) {
      msg('lms-msg', 'Lade ' + b.dataset.load + ' ...');
      b.disabled = true;
      job({ op: 'load', model: b.dataset.load, context_length: $('lms-ctx').value, gpu: $('lms-gpu').value,
            ttl: $('lms-ttl').value }).then((r) => {
        msg('lms-msg', r.success ? 'Geladen: ' + (r.instance_id || b.dataset.load) +
          (r.load_time_seconds ? ' in ' + r.load_time_seconds + ' s' : '') : r.message, !r.success);
        refresh(true);
      });
    } else if (b.dataset.unload) {
      job({ op: 'unload', instance_id: b.dataset.unload }).then((r) => {
        msg('lms-msg', r.success ? 'Entladen: ' + r.unloaded.join(', ') : r.message, !r.success);
        refresh(true);
      });
    }
  });
  $('lms-unload-all').addEventListener('click', () => job({ op: 'unload', all: 1 }).then((r) => {
    msg('lms-msg', r.success ? 'Entladen: ' + (r.unloaded.join(', ') || '-') : r.message, !r.success);
    refresh(true);
  }));
  $('lms-kind').addEventListener('change', () => refresh());
  $('lms-refresh').addEventListener('click', () => refresh());

  function poll(jobId) {
    job({ op: 'download_status', job_id: jobId }).then((r) => {
      if (!r.success) { msg('lms-dl-msg', r.message, true); return; }
      const total = r.total_size_bytes || 0, done = r.downloaded_bytes || 0;
      $('lms-dl-progress').style.width = (total ? 100 * done / total : 0) + '%';
      msg('lms-dl-msg', r.status + ': ' + size(done) + ' / ' + size(total), r.status === 'failed');
      if (r.status === 'downloading' || r.status === 'paused') setTimeout(() => poll(jobId), 1500);
      else refresh();
    });
  }
  $('lms-dl-btn').addEventListener('click', () => {
    msg('lms-dl-msg', 'Starte Download ...');
    job({ op: 'download', model: $('lms-dl').value, quantization: $('lms-dl-q').value }).then((r) => {
      if (!r.success) { msg('lms-dl-msg', r.message, true); return; }
      if (r.job_id) poll(r.job_id); else msg('lms-dl-msg', r.status || 'ok');
    });
  });
  refresh();
})();
"""

LMSTUDIO_CHAT_HTML = """
<h2>Chat</h2>
<div class="lms-row"><label for="lms-model">Modell</label><select id="lms-model"></select>
  <label><input type="radio" name="lms-mode" value="chat" checked /> Chat</label>
  <label><input type="radio" name="lms-mode" value="completion" /> Completion (ohne Chat-Template)</label></div>
<div class="lms-row"><label for="lms-system">Systemprompt</label>
  <textarea id="lms-system" rows="2" style="flex: 1" placeholder="optional"></textarea></div>
<div class="lms-row"><label>Parameter</label>
  temperature <input type="number" id="lms-temp" min="0" max="2" step="0.1" value="0.7" />
  max_tokens <input type="number" id="lms-max" min="-1" step="1" value="-1" title="-1 = unbegrenzt" />
  <label><input type="checkbox" id="lms-history" checked /> Verlauf mitschicken</label></div>
<div class="lms-chat" id="lms-chat"></div>
<textarea id="lms-prompt" rows="4" placeholder="Nachricht (Strg+Enter sendet)"></textarea>
<div class="lms-row"><button id="lms-send">Senden</button><button id="lms-clear">Neuer Chat</button>
  <label>Bild <input type="file" id="lms-image" accept="image/*" title="Für Vision-Modelle" /></label>
  <span id="lms-stats"></span></div>
<div class="lms-msg" id="lms-msg"></div>
"""

LMSTUDIO_CHAT_JS = r"""
(function() {
  let history = [];
  fillModels($('lms-model'), 'llm', LMS.model);
  const mode = () => document.querySelector('[name=lms-mode]:checked').value;
  // navigator.clipboard nur bei https/localhost, sonst über eine Textarea
  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text);
    return new Promise((ok, fail) => {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const done = document.execCommand('copy');
      ta.remove();
      done ? ok() : fail();
    });
  }
  function add(role, text, extra) {
    const div = document.createElement('div');
    div.className = 'lms-m ' + role;
    if (role === 'assistant') {
      // Kopieren rechts neben der Antwort, ohne Reasoning
      div.innerHTML = '<span class="lms-role">' + esc(role) + '</span><div class="lms-m-row"><div class="lms-m-body">' +
        (extra || '') + esc(text) + '</div><button type="button" class="lms-copy nx-copy nx-copy-only" title="Antwort kopieren"></button></div>';
      const btn = div.querySelector('.lms-copy');
      btn.addEventListener('click', () => copyText(text).then(() => {
        btn.textContent = '✓';
        setTimeout(() => { btn.textContent = ''; }, 1500);
      }, () => { btn.textContent = 'Fehler'; }));
    } else {
      div.innerHTML = '<span class="lms-role">' + esc(role) + '</span>' + (extra || '') + esc(text);
    }
    $('lms-chat').appendChild(div);
    $('lms-chat').scrollTop = $('lms-chat').scrollHeight;
    return div;
  }
  function readImage() {
    const file = $('lms-image').files[0];
    if (!file) return Promise.resolve('');
    return new Promise((ok) => { const fr = new FileReader(); fr.onload = () => ok(fr.result); fr.readAsDataURL(file); });
  }
  function send() {
    const text = $('lms-prompt').value;
    if (!text.trim()) return;
    $('lms-send').disabled = true;
    readImage().then((image) => {
      add('user', text, image ? '<img src="' + image + '" alt="" />' : '');
      const params = { model: $('lms-model').value, temperature: $('lms-temp').value, max_tokens: $('lms-max').value };
      let data;
      if (mode() === 'completion') {
        data = { op: 'completion', prompt: text, ...params };
      } else {
        const messages = ($('lms-history').checked ? history : []).concat([{ role: 'user', content: text }]);
        data = { op: 'chat', messages: JSON.stringify(messages), system: $('lms-system').value, image: image, ...params };
      }
      $('lms-prompt').value = '';
      $('lms-image').value = '';
      msg('lms-msg', 'Generiere ...');
      const t0 = Date.now();
      return job(data).then((r) => {
        if (!r.success) { msg('lms-msg', r.message, true); return; }
        const think = r.reasoning ? '<details><summary>Reasoning</summary>' + esc(r.reasoning) + '</details>' : '';
        add('assistant', r.response, think);
        history.push({ role: 'user', content: text }, { role: 'assistant', content: r.response });
        const u = r.usage || {}, s = r.stats || {};
        $('lms-stats').textContent = (r.model || '') + ' | ' + (u.prompt_tokens || 0) + ' + ' + (u.completion_tokens || 0) +
          ' Tokens | ' + (s.tokens_per_second ? s.tokens_per_second.toFixed(1) + ' Tokens/s | ' : '') +
          ((Date.now() - t0) / 1000).toFixed(1) + ' s';
        msg('lms-msg', r.finish_reason === 'length' ? 'Abgebrochen: max_tokens erreicht' : '');
      });
    }).finally(() => { $('lms-send').disabled = false; });
  }
  $('lms-send').addEventListener('click', send);
  $('lms-prompt').addEventListener('keydown', (e) => { if (e.key === 'Enter' && e.ctrlKey) send(); });
  $('lms-clear').addEventListener('click', () => { history = []; $('lms-chat').innerHTML = ''; $('lms-stats').textContent = ''; });
})();
"""

LMSTUDIO_EMBED_HTML = """
<h2>Embeddings</h2>
<div class="lms-row"><label for="lms-model">Modell</label><select id="lms-model"></select></div>
<textarea id="lms-input" rows="6" placeholder="Ein Text pro Zeile"></textarea>
<div class="lms-row"><button id="lms-embed">Embeddings berechnen</button>
  <button id="lms-copy" class="nx-copy" disabled>JSON kopieren</button></div>
<div class="lms-msg" id="lms-msg"></div>
<div id="lms-sim"></div>
<pre id="lms-vectors"></pre>
"""

LMSTUDIO_EMBED_JS = r"""
(function() {
  let last = null;
  fillModels($('lms-model'), 'embedding', LMS.embedding_model);
  function cosine(a, b) {
    let d = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return d / (Math.sqrt(na) * Math.sqrt(nb) || 1);
  }
  $('lms-embed').addEventListener('click', () => {
    const texts = $('lms-input').value.split('\n').filter((t) => t.trim());
    if (!texts.length) { msg('lms-msg', 'Bitte Text eingeben', true); return; }
    msg('lms-msg', 'Berechne ...');
    job({ op: 'embed', model: $('lms-model').value, input: JSON.stringify(texts) }).then((r) => {
      if (!r.success) { msg('lms-msg', r.message, true); return; }
      last = r.embeddings;
      $('lms-copy').disabled = false;
      msg('lms-msg', r.embeddings.length + ' Vektoren mit ' + r.dims + ' Dimensionen (' + r.model + ')');
      $('lms-vectors').textContent = r.embeddings.map((e, i) => texts[i].slice(0, 40) + ': [' +
        e.slice(0, 8).map((v) => v.toFixed(4)).join(', ') + ', ...]').join('\n');
      if (texts.length > 1) {
        let html = '<table class="lms-table"><tr><th>Kosinus-Ähnlichkeit</th>' +
          texts.map((t, i) => '<th>' + (i + 1) + '</th>').join('') + '</tr>';
        texts.forEach((t, i) => {
          html += '<tr><th>' + (i + 1) + '. ' + esc(t.slice(0, 40)) + '</th>' +
            r.embeddings.map((e) => '<td>' + cosine(r.embeddings[i], e).toFixed(3) + '</td>').join('') + '</tr>';
        });
        $('lms-sim').innerHTML = html + '</table>';
      } else {
        $('lms-sim').innerHTML = '';
      }
    });
  });
  $('lms-copy').addEventListener('click', () => navigator.clipboard.writeText(JSON.stringify(last))
    .then(() => msg('lms-msg', 'Kopiert')));
})();
"""


# -- OpenAI-kompatible API ohne openai-Paket --------------------------------------------------------------
#
#     llm_api: nxml.llm:LlmApi                                    # Anbieter aus LLMAPI_PROVIDER, Standard openai
#     openrouter: nxml.llm:LlmApi(type="openrouter", provider="openrouter", model="openai/gpt-4o-mini")
#     gpt: nxml.llm:LlmApi(type="gpt", model="gpt-4o", key="sk-...")
#     local: nxml.llm:LlmApi(type="local", url="http://localhost:8000/v1", model="qwen3")
#
#     {"type": "llm_api", "op": "chat", "prompt": "Liste drei Farben", "response_format": "json"}
#     {"type": "llm_api", "op": "chat", "prompt": "Wie viele Dokumente zu X?", "tool_runners": ["rag"]}


class LlmApiError(Exception):

    def __init__(self, message, status=0):
        super().__init__(message)
        self.status = status


# Anbieter: Basis-URL und Umgebungsvariablen für den API-Key
LLMAPI_PROVIDERS = {
    'openai': ('https://api.openai.com/v1', ['OPENAI_API_KEY', 'OPENAI_KEY']),
    'openrouter': ('https://openrouter.ai/api/v1', ['OPENROUTER_API_KEY', 'OPENROUTER_KEY']),
    'groq': ('https://api.groq.com/openai/v1', ['GROQ_API_KEY']),
    'mistral': ('https://api.mistral.ai/v1', ['MISTRAL_API_KEY']),
    'deepseek': ('https://api.deepseek.com/v1', ['DEEPSEEK_API_KEY']),
    'together': ('https://api.together.xyz/v1', ['TOGETHER_API_KEY']),
    'ollama': ('http://localhost:11434/v1', []),
    'lmstudio': ('http://localhost:1234/v1', []),
    'vllm': ('http://localhost:8000/v1', ['VLLM_API_KEY']),
}

# Parameter, die unverändert an /chat/completions gehen
LLMAPI_CHAT_PARAMS = {'top_p': float, 'frequency_penalty': float, 'presence_penalty': float, 'seed': int, 'n': int,
               'top_k': int, 'min_p': float, 'repetition_penalty': float, 'logprobs': bool, 'top_logprobs': int,
               'parallel_tool_calls': bool, 'user': str}

LLMAPI_RETRY_STATUS = (408, 409, 429, 500, 502, 503, 504)

LLMAPI_JSON_TYPES = {'int': 'integer', 'integer': 'integer', 'float': 'number', 'double': 'number', 'number': 'number',
              'bool': 'boolean', 'boolean': 'boolean', 'list': 'array', 'dict': 'object'}


class LlmApi(BaseLLM):
    """
    LLM über eine OpenAI-kompatible API (nur requests, ohne openai-Paket), auch OpenRouter.

    Chat mit Verlauf, Systemprompt, Bildern, JSON-Modus/JSON-Schema, Function Calling (auch mit anderen Runnern
    als Tools), Reasoning, Completion, Embeddings, Modellliste mit Preisen, Audio (Transkription, Sprache),
    Bildgenerierung, Moderation, OpenRouter-Key/Guthaben und Generierungsstatistik.
    Wiederholt bei 429/5xx mit Backoff (Retry-After), zählt Tokens und Kosten.

    UI: Status -> Modelle -> Chat -> Embeddings -> Queue

    Konfiguration (Parameter vor Umgebung): LLMAPI_PROVIDER, LLMAPI_URL, LLMAPI_KEY (sonst z.B. OPENROUTER_API_KEY),
    LLMAPI_MODEL, LLMAPI_EMBEDDING_MODEL
    """

    TAGS = ['llm']

    def __init__(self, type='llm_api', model=None, key=None, url=None, provider=None, embedding_model=None,
                 timeout=600, retries=3, min_interval=0.0, temperature=None, max_tokens=0, app_name='nxml',
                 app_url='https://bsnx.net', headers=None, args: u.Args = None):
        """
            :param model: Standard-Modell (bei OpenRouter z.B. openai/gpt-4o-mini)
            :param key: API-Key, sonst LLMAPI_KEY oder der Key des Anbieters (z.B. OPENROUTER_API_KEY)
            :param url: Basis-URL inkl. /v1, sonst LLMAPI_URL oder die URL des Anbieters
            :param provider: openai, openrouter, groq, mistral, deepseek, together, ollama, lmstudio, vllm
            :param retries: Wiederholungen bei 429/5xx und Verbindungsfehlern
            :param min_interval: Mindestabstand zwischen zwei Anfragen in Sekunden
            :param temperature: Standard-temperature, None: Standard des Modells
            :param app_name: X-Title für OpenRouter
            :param headers: zusätzliche HTTP-Header (dict oder JSON)
        """
        super().__init__(type)
        if args is None:
            args = u.Args()
        self.provider = (provider or args.get('LLMAPI_PROVIDER', '') or '').lower()
        if not self.provider:
            self.provider = self.detect_provider(url or args.get('LLMAPI_URL', ''))
        default_url, key_vars = LLMAPI_PROVIDERS.get(self.provider, ('', []))
        self.url = (url or args.get('LLMAPI_URL', '') or default_url).rstrip('/')
        if not self.url:
            raise ValueError(f'Unbekannter provider {self.provider!r} und keine url')
        self.key = key or args.get('LLMAPI_KEY', None)
        for var in key_vars:
            if not self.key:
                self.key = args.get(var, None)
        self.model = model or args.get('LLMAPI_MODEL', '') or ''
        self.embedding_model = embedding_model or args.get('LLMAPI_EMBEDDING_MODEL', '') or ''
        self.timeout = float(timeout)
        self.retries = int(retries)
        self.min_interval = float(min_interval)
        self.temperature = None if temperature in (None, '') else float(temperature)
        self.max_tokens = int(max_tokens or 0)
        self.app_name = app_name
        self.app_url = app_url
        self.extra_headers = json.loads(headers) if isinstance(headers, str) else dict(headers or {})
        self.requests = 0
        self.errors = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost = 0.0
        self.last_error = ''
        self._last_request = 0.0
        self._lock = threading.Lock()
        self._models_cache = (0.0, [])
        self.define_vars('provider', 'url', 'model', 'embedding_model', 'requests', 'errors', 'prompt_tokens',
                         'completion_tokens', 'cost', 'last_error')
        self.define_llmapi_sigs()

    @staticmethod
    def detect_provider(url):
        url = str(url or '')
        for name, (base, _) in LLMAPI_PROVIDERS.items():
            if url and url.rstrip('/').startswith(base.split('/v1')[0].split('/api')[0]):
                return name
        return 'openai' if not url else 'custom'

    @property
    def is_openrouter(self):
        return 'openrouter.ai' in self.url

    def define_llmapi_sigs(self):
        chat = [d.PStr('model', ''), d.PStr('system', ''), d.NP('temperature', 'float', ''),
                d.PInt('max_tokens', 0), d.PStr('response_format', ''), d.PStr('reasoning', '')]
        self.define_sig(d.PStr('op', 'status')) \
            .set_description("URL, Anbieter, Erreichbarkeit, Key gesetzt, Zähler (Tokens, Kosten), "
                             "bei OpenRouter Key-Limit und Guthaben") \
            .r(success='bool', url='str', online='bool', key_set='bool', requests='int', cost='float')
        self.define_sig(d.PStr('op', 'models'), d.PStr('kind', ''), d.PStr('search', ''), d.PInt('refresh', 0)) \
            .set_description("Modelle (/models) mit Kontext, Preisen pro 1M Tokens und Fähigkeiten, "
                             "kind: llm oder embedding") \
            .r(success='bool', models='list')
        self.define_sig(d.PStr('op', 'chat'), d.Param('messages', 'list'), *chat, d.PStr('image', ''),
                        d.Param('tools', 'list'), d.Param('tool_runners', 'list'), d.PInt('max_tool_rounds', 5)) \
            .set_description("Chat (/chat/completions). response_format: json, JSON-Schema oder dict; "
                             "reasoning: low/medium/high; tools: OpenAI-Tools (tool_calls im Ergebnis); "
                             "tool_runners: Runner-Typen, deren Ops das Modell als Tools aufrufen darf; "
                             "außerdem top_p, stop, seed, frequency_penalty, presence_penalty, "
                             "models (Fallback-Liste) und provider (OpenRouter), extra (dict für den Request)") \
            .r(success='bool', response='str', reasoning='str', model='str', usage='dict', cost='float',
               tool_calls='list', json='dict', finish_reason='str', id='str')
        self.define_sig(d.PStr('op', 'chat'), d.Param('prompt'), *chat) \
            .set_description("Einzelner Prompt mit optionalem Systemprompt").r(success='bool', response='str')
        self.define_sig(d.PStr('op', 'completion'), d.Param('prompt'), d.PStr('model', ''),
                        d.NP('temperature', 'float', ''), d.PInt('max_tokens', 256)) \
            .set_description("Textvervollständigung (/completions)").r(success='bool', response='str', usage='dict')
        self.define_sig(d.PStr('op', 'embed'), d.Param('input'), d.PStr('model', ''), d.PInt('dimensions', 0)) \
            .set_description("Embeddings (/embeddings), input: Text oder Liste") \
            .r(success='bool', embedding='list', embeddings='list', dims='int')
        self.define_sig(d.PStr('op', 'transcribe'), d.Param('audio'), d.PStr('model', 'whisper-1'),
                        d.PStr('language', ''), d.PStr('prompt', '')) \
            .set_description("Audio zu Text (/audio/transcriptions), audio: Base64 oder Dateipfad") \
            .r(success='bool', text='str')
        self.define_sig(d.PStr('op', 'speech'), d.Param('input'), d.PStr('model', 'gpt-4o-mini-tts'),
                        d.PStr('voice', 'alloy'), d.PStr('format', 'mp3'), d.PStr('instructions', '')) \
            .set_description("Text zu Sprache (/audio/speech)").r(success='bool', audio='str', mime='str')
        self.define_sig(d.PStr('op', 'image'), d.Param('prompt'), d.PStr('model', ''), d.PStr('size', '1024x1024'),
                        d.PInt('n', 1)) \
            .set_description("Bildgenerierung (/images/generations)").r(success='bool', images='list', urls='list')
        self.define_sig(d.PStr('op', 'moderate'), d.Param('input'), d.PStr('model', '')) \
            .set_description("Moderation (/moderations)").r(success='bool', flagged='bool', results='list')
        self.define_sig(d.PStr('op', 'key')) \
            .set_description("OpenRouter: Key-Info (Label, Verbrauch, Limit, Free-Tier)").r(success='bool')
        self.define_sig(d.PStr('op', 'credits')) \
            .set_description("OpenRouter: Guthaben").r(success='bool', total_credits='float', total_usage='float')
        self.define_sig(d.PStr('op', 'generation'), d.Param('id')) \
            .set_description("OpenRouter: Statistik einer Generierung (Kosten, Anbieter, Latenz) per id") \
            .r(success='bool')

    # -- HTTP --

    def headers(self, content_type='application/json') -> dict:
        res = {}
        if content_type:
            res['Content-Type'] = content_type
        if self.key:
            res['Authorization'] = 'Bearer ' + self.key
        if self.is_openrouter:
            if self.app_url:
                res['HTTP-Referer'] = self.app_url
            if self.app_name:
                res['X-Title'] = self.app_name
        res.update(self.extra_headers)
        return res

    def throttle(self):
        with self._lock:
            wait = self._last_request + self.min_interval - time.time()
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.time()

    @staticmethod
    def error_message(resp) -> str:
        try:
            data = resp.json()
        except ValueError:
            return resp.text[:500] or str(resp.status_code)
        error = data.get('error', data) if isinstance(data, dict) else data
        if isinstance(error, dict):
            msg = error.get('message') or json.dumps(error)
            raw = (error.get('metadata') or {}).get('raw') if isinstance(error.get('metadata'), dict) else None
            return f'{msg} ({raw})' if raw else msg
        return str(error)

    def request(self, method, path, payload=None, files=None, form=None, timeout=None, raw=False):
        """ Anfrage an url + path mit Wiederholung bei 429/5xx, raw=True liefert die Response """
        url = self.url + path
        headers = self.headers(None if files else 'application/json')
        attempt = 0
        while True:
            self.throttle()
            self.requests += 1
            try:
                if files:
                    resp = requests.request(method, url, headers=headers, data=form, files=files,
                                            timeout=timeout or self.timeout)
                else:
                    resp = requests.request(method, url, headers=headers, json=payload,
                                            timeout=timeout or self.timeout)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                if attempt < self.retries:
                    attempt += 1
                    time.sleep(min(30, 2 ** attempt))
                    continue
                self.errors += 1
                self.last_error = f'{self.url} nicht erreichbar: {e}'
                raise LlmApiError(self.last_error)
            if resp.status_code in LLMAPI_RETRY_STATUS and attempt < self.retries:
                attempt += 1
                retry_after = resp.headers.get('Retry-After', '')
                try:
                    delay = float(retry_after)
                except ValueError:
                    delay = 2 ** attempt
                time.sleep(min(60.0, max(0.0, delay)))
                continue
            if resp.status_code >= 400:
                self.errors += 1
                self.last_error = f'{path}: HTTP {resp.status_code}: {self.error_message(resp)}'
                raise LlmApiError(self.last_error, resp.status_code)
            if raw:
                return resp
            try:
                data = resp.json()
            except ValueError:
                raise LlmApiError(f'{path}: keine JSON-Antwort: {resp.text[:200]}')
            # OpenRouter meldet manche Fehler mit HTTP 200
            if isinstance(data, dict) and isinstance(data.get('error'), dict) and 'choices' not in data:
                self.errors += 1
                self.last_error = f"{path}: {data['error'].get('message', data['error'])}"
                raise LlmApiError(self.last_error, data['error'].get('code', 0))
            return data

    def get(self, path, timeout=None):
        return self.request('GET', path, timeout=timeout)

    def post(self, path, payload, timeout=None):
        return self.request('POST', path, payload, timeout=timeout)

    def online(self):
        try:
            self.get('/models', timeout=5)
            return True
        except Exception:
            return False

    def track_usage(self, usage: dict) -> float:
        usage = usage or {}
        self.prompt_tokens += int(usage.get('prompt_tokens') or 0)
        self.completion_tokens += int(usage.get('completion_tokens') or 0)
        cost = usage.get('cost')
        if isinstance(cost, (int, float)):
            self.cost += float(cost)
            return float(cost)
        return 0.0

    # -- Modelle --

    @staticmethod
    def per_million(value):
        try:
            return round(float(value) * 1_000_000, 4)
        except (TypeError, ValueError):
            return None

    def normalize_model(self, m: dict) -> dict:
        arch = m.get('architecture') or {}
        inputs = arch.get('input_modalities') or []
        outputs = arch.get('output_modalities') or []
        params = m.get('supported_parameters') or []
        pricing = m.get('pricing') or {}
        mid = m.get('id', '')
        embedding = 'embeddings' in outputs or 'embedding' in outputs or 'embed' in mid.lower()
        return {
            'id': mid, 'name': m.get('name') or mid, 'kind': 'embedding' if embedding else 'llm',
            'type': 'embedding' if embedding else ('vlm' if 'image' in inputs else 'llm'),
            'owned_by': m.get('owned_by') or (mid.split('/')[0] if '/' in mid else ''),
            'created': m.get('created'), 'description': m.get('description', ''),
            'context_length': m.get('context_length') or (m.get('top_provider') or {}).get('context_length'),
            'max_completion_tokens': (m.get('top_provider') or {}).get('max_completion_tokens'),
            'prompt_price': self.per_million(pricing.get('prompt')),
            'completion_price': self.per_million(pricing.get('completion')),
            'free': mid.endswith(':free') or (pricing.get('prompt') in ('0', 0) and pricing.get('completion') in ('0', 0)),
            'vision': 'image' in inputs, 'tool_use': 'tools' in params, 'reasoning': 'reasoning' in params,
            'structured_outputs': 'structured_outputs' in params or 'response_format' in params,
            # kompatibel mit dem Modell-Select der LM-Studio-Seiten
            'instances': [], 'state': ''
        }

    def models(self, refresh=False) -> list:
        cached_at, cached = self._models_cache
        if cached and not refresh and time.time() - cached_at < 600:
            return cached
        data = self.get('/models', timeout=30)
        items = data.get('data', data.get('models', [])) if isinstance(data, dict) else data
        res = [self.normalize_model(m) for m in items or []]
        if self.is_openrouter:
            try:
                emb = self.get('/embeddings/models', timeout=30)
                known = {m['id'] for m in res}
                for m in emb.get('data', []):
                    item = self.normalize_model(m)
                    item['kind'], item['type'] = 'embedding', 'embedding'
                    if item['id'] not in known:
                        res.append(item)
            except Exception:
                pass
        res.sort(key=lambda m: m['id'])
        self._models_cache = (time.time(), res)
        return res

    def default_model(self, kind='llm', model=''):
        if model:
            return model
        configured = self.embedding_model if kind == 'embedding' else self.model
        if configured:
            return configured
        if self.provider == 'openai':
            return 'text-embedding-3-small' if kind == 'embedding' else 'gpt-4o-mini'
        if self.is_openrouter:
            return 'openai/text-embedding-3-small' if kind == 'embedding' else 'openrouter/auto'
        models = [m for m in self.models() if m['kind'] == kind]
        if models:
            return models[0]['id']
        raise LlmApiError(f'Kein Modell vom Typ {kind} (model setzen)')

    # -- Parameter --

    @staticmethod
    def as_list(value):
        if value in (None, ''):
            return []
        if isinstance(value, str):
            value = value.strip()
            if value.startswith('['):
                return json.loads(value)
            return [value]
        return list(value)

    @staticmethod
    def as_obj(value):
        """ dict/list oder JSON-Text, sonst None """
        if value in (None, ''):
            return None
        if isinstance(value, str):
            value = value.strip()
            if value[:1] in ('{', '['):
                return json.loads(value)
            return None
        return value

    @staticmethod
    def number(data, key, cast, default):
        value = data.get(key, '')
        if value in ('', None):
            return default
        if cast is bool:
            return str(value).lower() in ('1', 'true', 'yes', 'on')
        return cast(value)

    def response_format(self, value):
        """ json -> json_object, JSON-Schema -> json_schema, dict mit type -> unverändert """
        if value in (None, '', 'text'):
            return None
        if value in ('json', 'json_object'):
            return {'type': 'json_object'}
        obj = self.as_obj(value)
        if obj is None:
            raise ValueError(f'response_format {value!r}: json, JSON-Schema oder dict erwartet')
        if obj.get('type') in ('json_object', 'json_schema', 'text'):
            return obj
        if 'schema' in obj:
            return {'type': 'json_schema', 'json_schema': {'name': obj.get('name', 'result'), 'strict': True, **obj}}
        return {'type': 'json_schema', 'json_schema': {'name': 'result', 'strict': True, 'schema': obj}}

    def reasoning_params(self, value) -> dict:
        if value in (None, '', 'none', '0'):
            return {}
        obj = self.as_obj(value)
        if self.is_openrouter:
            return {'reasoning': obj if isinstance(obj, dict) else {'effort': str(value)}}
        return {'reasoning_effort': obj.get('effort', 'medium') if isinstance(obj, dict) else str(value)}

    def chat_payload(self, messages, data) -> dict:
        payload = {'model': self.default_model('llm', data.get('model', '')), 'messages': messages, 'stream': False}
        temperature = self.number(data, 'temperature', float, self.temperature)
        if temperature is not None:
            payload['temperature'] = temperature
        max_tokens = self.number(data, 'max_tokens', int, self.max_tokens)
        if max_tokens and max_tokens > 0:
            payload['max_tokens'] = max_tokens
        for key, cast in LLMAPI_CHAT_PARAMS.items():
            if data.get(key) not in (None, ''):
                payload[key] = self.number(data, key, cast, None)
        if data.get('stop') not in (None, ''):
            payload['stop'] = self.as_list(data['stop'])
        fmt = self.response_format(data.get('response_format'))
        if fmt:
            payload['response_format'] = fmt
        payload.update(self.reasoning_params(data.get('reasoning')))
        tools = self.as_obj(data.get('tools'))
        if tools:
            payload['tools'] = tools
        if data.get('tool_choice') not in (None, ''):
            payload['tool_choice'] = self.as_obj(data['tool_choice']) or data['tool_choice']
        if self.is_openrouter:
            payload['usage'] = {'include': True}
            if data.get('models') not in (None, ''):
                payload['models'] = self.as_list(data['models'])
            if data.get('provider') not in (None, ''):
                payload['provider'] = self.as_obj(data['provider']) or {'order': self.as_list(data['provider'])}
            for key in ('transforms', 'plugins'):
                if data.get(key) not in (None, ''):
                    payload[key] = self.as_obj(data[key])
        extra = self.as_obj(data.get('extra'))
        if isinstance(extra, dict):
            payload.update(extra)
        return payload

    @staticmethod
    def image_url(image):
        if isinstance(image, dict):
            return image
        image = str(image)
        if not image.startswith(('data:', 'http://', 'https://')):
            if os.path.isfile(image):
                ext = os.path.splitext(image)[1].lower().lstrip('.') or 'jpeg'
                with open(image, 'rb') as f:
                    image = f'data:image/{"jpeg" if ext == "jpg" else ext};base64,' + base64.b64encode(f.read()).decode()
            else:
                image = 'data:image/jpeg;base64,' + image
        return {'url': image}

    def messages(self, data) -> list:
        if data.get('messages') not in ('', None):
            messages = [dict(m) for m in self.as_list(data['messages'])]
        else:
            messages = [{'role': 'user', 'content': data['prompt']}]
        if data.get('system') and not any(m.get('role') == 'system' for m in messages):
            messages.insert(0, {'role': 'system', 'content': data['system']})
        images = self.as_list(data.get('images')) + ([data['image']] if data.get('image') else [])
        if images:
            last = messages[-1]
            content = last['content'] if isinstance(last['content'], list) else [{'type': 'text', 'text': last['content']}]
            last['content'] = content + [{'type': 'image_url', 'image_url': self.image_url(i)} for i in images]
        return messages

    # -- Chat --

    def chat_once(self, messages, data) -> dict:
        payload = self.chat_payload(messages, data)
        result = self.post('/chat/completions', payload)
        if not result.get('choices'):
            raise LlmApiError('Antwort ohne choices: ' + json.dumps(result)[:300])
        choice = result['choices'][0]
        message = choice.get('message') or {}
        content = message.get('content') or ''
        if isinstance(content, list):
            content = ''.join(p.get('text', '') for p in content if isinstance(p, dict))
        reasoning = message.get('reasoning') or message.get('reasoning_content') or ''
        if not reasoning and '</think>' in content:
            reasoning, content = content.split('</think>', 1)
            reasoning = reasoning.replace('<think>', '')
        usage = result.get('usage') or {}
        res = {'response': remove_think(content).strip(), 'reasoning': str(reasoning).strip(),
               'model': result.get('model', payload['model']), 'usage': usage, 'cost': self.track_usage(usage),
               'finish_reason': choice.get('finish_reason') or '', 'id': result.get('id', ''),
               'tool_calls': message.get('tool_calls') or [], 'message': message}
        if result.get('provider'):
            res['provider'] = result['provider']
        if 'response_format' in payload and res['response']:
            try:
                res['json'] = json.loads(self.strip_fence(res['response']))
            except ValueError:
                pass
        return res

    @staticmethod
    def strip_fence(text: str) -> str:
        text = text.strip()
        if text.startswith('```'):
            text = text.split('\n', 1)[1] if '\n' in text else ''
            text = text.rsplit('```', 1)[0]
        return text.strip()

    def chat(self, messages: list, data={}) -> dict:
        """ Chat, mit tool_runners werden Tool-Aufrufe als Jobs der Runner ausgeführt (höchstens max_tool_rounds) """
        runner_tools = self.runner_tools(self.as_list(data.get('tool_runners')))
        if not runner_tools:
            res = self.chat_once(messages, data)
            res.pop('message', None)
            return res
        data = {**data, 'tools': (self.as_obj(data.get('tools')) or []) + [t['tool'] for t in runner_tools.values()]}
        messages = list(messages)
        executed, total_cost = [], 0.0
        usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
        rounds = self.number(data, 'max_tool_rounds', int, 5)
        for i in range(rounds + 1):
            if i == rounds:
                data = {**data, 'tool_choice': 'none'}
            res = self.chat_once(messages, data)
            total_cost += res['cost']
            for k in usage:
                usage[k] += int(res['usage'].get(k) or 0)
            calls = res['tool_calls']
            unknown = [c for c in calls if (c.get('function') or {}).get('name') not in runner_tools]
            if not calls or unknown:
                break
            messages.append({'role': 'assistant', 'content': res['message'].get('content') or '', 'tool_calls': calls})
            for call in calls:
                fn = call.get('function') or {}
                output = self.call_runner_tool(runner_tools[fn['name']], fn.get('arguments') or '{}')
                executed.append({'name': fn['name'], 'arguments': fn.get('arguments'), 'result': output})
                messages.append({'role': 'tool', 'tool_call_id': call.get('id', ''),
                                 'content': json.dumps(output, ensure_ascii=False, default=str)[:20000]})
        res.pop('message', None)
        res.update(cost=total_cost, usage=usage, tool_results=executed)
        return res

    # -- Runner als Tools --

    def dispatcher(self):
        parents = self.getParents() if hasattr(self, 'getParents') else []
        for x in list(parents or []) + [self.getRoot()]:
            if x is not None and x is not self and hasattr(x, 'loaded'):
                return x
            inner = getattr(x, 'jobexecutor', None)
            if inner is not None and hasattr(inner, 'loaded'):
                return inner
        return None

    def find_runner(self, runner_type):
        dispatcher = self.dispatcher()
        if dispatcher is None:
            raise LlmApiError('kein Dispatcher für tool_runners')
        for runner in dispatcher.loaded():
            if getattr(runner, 'type', None) == runner_type:
                return runner
        raise LlmApiError(f'Runner {runner_type!r} nicht geladen')

    @staticmethod
    def tool_name(text):
        return ''.join(c if c.isalnum() or c in '_-' else '_' for c in text)[:64]

    def runner_tools(self, specs: list) -> dict:
        """
          specs: Runner-Typen oder "typ.op" -> {Toolname: {type, op, tool}}
          Je Signatur mit festem op ein Tool, Parameter aus der Signatur.
        """
        res = {}
        for spec in specs:
            runner_type, _, only_op = str(spec).partition('.')
            runner = self.find_runner(runner_type)
            doc = (type(runner).__doc__ or '').strip().split('\n')[0].strip()
            for sig in getattr(runner, 'signatures', []):
                params = list(sig)
                op = next((p.default_value for p in params if p.name == 'op'), None)
                if only_op and op != only_op:
                    continue
                name = self.tool_name(f'{runner_type}__{op}' if op else runner_type)
                if name in res:
                    continue
                props, required = {}, []
                for p in params:
                    if p.name in ('op', 'type'):
                        continue
                    props[p.name] = {'type': LLMAPI_JSON_TYPES.get(str(p.type).lower(), 'string')}
                    if props[p.name]['type'] == 'array':
                        props[p.name]['items'] = {}
                    if p.description:
                        props[p.name]['description'] = p.description
                    if p.default_value in (None,) and not getattr(p, '_has_default_value', False):
                        required.append(p.name)
                desc = getattr(sig, 'description', '') or doc or f'Runner {runner_type}'
                res[name] = {'type': runner_type, 'op': op, 'tool': {'type': 'function', 'function': {
                    'name': name, 'description': str(desc)[:1000],
                    'parameters': {'type': 'object', 'properties': props, 'required': required}}}}
        return res

    def call_runner_tool(self, tool: dict, arguments) -> dict:
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
            job = {**args, 'type': tool['type']}
            if tool['op']:
                job['op'] = tool['op']
            if tool['type'] == self.type:
                raise LlmApiError('Runner ruft sich selbst auf')
            result = self.dispatcher().execute(job)
            return result if isinstance(result, dict) else {'result': result}
        except Exception as e:
            return {'success': False, 'message': str(e)}

    # -- Jobs --

    def prompt(self, prompt, data={}):
        try:
            return self.success('ok', **self.chat(self.messages({**data, 'prompt': prompt, 'messages': ''}), data))
        except Exception as e:
            return self.fail(str(e))

    def execute(self, data):
        if 'op' in data:
            # nicht in BaseLLM.execute, dort hat prompt Vorrang vor op
            return r.BaseJobExecutor.execute(self, data)
        return super().execute(data)

    def execute_chat(self, data):
        try:
            self.count += 1
            return self.success('ok', **self.chat(self.messages(data), data))
        except Exception as e:
            return self.fail(str(e))

    def execute_completion(self, data):
        try:
            model = self.default_model('llm', data.get('model', ''))
            payload = {'model': model, 'prompt': data['prompt'], 'stream': False,
                       'max_tokens': self.number(data, 'max_tokens', int, 256) or 256}
            temperature = self.number(data, 'temperature', float, self.temperature)
            if temperature is not None:
                payload['temperature'] = temperature
            if data.get('stop') not in (None, ''):
                payload['stop'] = self.as_list(data['stop'])
            result = self.post('/completions', payload)
            usage = result.get('usage') or {}
            return self.success('ok', response=result['choices'][0].get('text', ''), model=result.get('model', model),
                                usage=usage, cost=self.track_usage(usage))
        except Exception as e:
            return self.fail(str(e))

    def embed(self, texts, model='', dimensions=0):
        model = self.default_model('embedding', model)
        payload = {'model': model, 'input': texts}
        if dimensions:
            payload['dimensions'] = int(dimensions)
        result = self.post('/embeddings', payload)
        self.track_usage(result.get('usage'))
        return model, [e['embedding'] for e in sorted(result['data'], key=lambda e: e.get('index', 0))]

    def execute_embed(self, data):
        try:
            texts = self.as_list(data['input'])
            model, embeddings = self.embed(texts, data.get('model', ''), self.number(data, 'dimensions', int, 0))
            return self.success('ok', model=model, embedding=embeddings[0] if embeddings else [],
                                embeddings=embeddings, dims=len(embeddings[0]) if embeddings else 0)
        except Exception as e:
            return self.fail(str(e))

    def execute_models(self, data={}):
        try:
            models = self.models(self.number(data, 'refresh', bool, False))
            if data.get('kind'):
                models = [m for m in models if m['kind'] == data['kind']]
            search = str(data.get('search') or '').lower()
            if search:
                models = [m for m in models if search in m['id'].lower() or search in str(m['name']).lower()]
            return self.success(models=models)
        except Exception as e:
            return self.fail(str(e))

    def execute_status(self, data={}):
        res = {'url': self.url, 'provider': self.provider, 'online': self.online(), 'key_set': bool(self.key),
               'model': self.model, 'embedding_model': self.embedding_model, 'requests': self.requests,
               'errors': self.errors, 'prompt_tokens': self.prompt_tokens, 'completion_tokens': self.completion_tokens,
               'cost': round(self.cost, 6), 'last_error': self.last_error, 'openrouter': self.is_openrouter}
        if self.is_openrouter and self.key and res['online']:
            try:
                res['key_info'] = self.get('/key', timeout=10).get('data', {})
            except Exception as e:
                res['key_info'] = {'error': str(e)}
        return self.success(**res)

    def openrouter_only(self):
        if not self.is_openrouter:
            raise LlmApiError('nur mit OpenRouter verfügbar')

    def execute_key(self, data={}):
        try:
            self.openrouter_only()
            return self.success(**self.get('/key', timeout=10).get('data', {}))
        except Exception as e:
            return self.fail(str(e))

    def execute_credits(self, data={}):
        try:
            self.openrouter_only()
            return self.success(**self.get('/credits', timeout=10).get('data', {}))
        except Exception as e:
            return self.fail(str(e))

    def execute_generation(self, data):
        try:
            self.openrouter_only()
            from urllib.parse import quote
            return self.success(**self.get('/generation?id=' + quote(str(data['id'])), timeout=10).get('data', {}))
        except Exception as e:
            return self.fail(str(e))

    def execute_transcribe(self, data):
        try:
            audio = data['audio']
            if isinstance(audio, str) and os.path.isfile(audio):
                name = os.path.basename(audio)
                with open(audio, 'rb') as f:
                    content = f.read()
            else:
                name = data.get('filename', 'audio.mp3')
                content = base64.b64decode(str(audio).split(',', 1)[-1])
            form = {'model': data.get('model') or 'whisper-1'}
            for key in ('language', 'prompt', 'temperature', 'response_format'):
                if data.get(key) not in (None, ''):
                    form[key] = str(data[key])
            result = self.request('POST', '/audio/transcriptions', files={'file': (name, content)}, form=form)
            return self.success('ok', **(result if isinstance(result, dict) else {'text': str(result)}))
        except Exception as e:
            return self.fail(str(e))

    def execute_speech(self, data):
        try:
            fmt = data.get('format') or 'mp3'
            payload = {'model': data.get('model') or 'gpt-4o-mini-tts', 'input': data['input'],
                       'voice': data.get('voice') or 'alloy', 'response_format': fmt}
            if data.get('instructions'):
                payload['instructions'] = data['instructions']
            resp = self.request('POST', '/audio/speech', payload, raw=True)
            mime = resp.headers.get('Content-Type', f'audio/{fmt}')
            return self.success('ok', audio=base64.b64encode(resp.content).decode(), mime=mime, format=fmt)
        except Exception as e:
            return self.fail(str(e))

    def execute_image(self, data):
        try:
            payload = {'prompt': data['prompt'], 'n': self.number(data, 'n', int, 1),
                       'size': data.get('size') or '1024x1024'}
            if data.get('model'):
                payload['model'] = data['model']
            for key in ('quality', 'style', 'background', 'response_format'):
                if data.get(key):
                    payload[key] = data[key]
            result = self.post('/images/generations', payload)
            items = result.get('data', [])
            return self.success('ok', images=[i['b64_json'] for i in items if i.get('b64_json')],
                                urls=[i['url'] for i in items if i.get('url')],
                                revised_prompts=[i.get('revised_prompt', '') for i in items])
        except Exception as e:
            return self.fail(str(e))

    def execute_moderate(self, data):
        try:
            payload = {'input': data['input']}
            if data.get('model'):
                payload['model'] = data['model']
            result = self.post('/moderations', payload)
            results = result.get('results', [])
            return self.success('ok', flagged=any(x.get('flagged') for x in results), results=results)
        except Exception as e:
            return self.fail(str(e))

    # -- Web --

    PAGES = [('index', 'Status'), ('models', 'Modelle'), ('chat', 'Chat'), ('embeddings', 'Embeddings'),
             ('queue', 'Queue')]

    def part_page(self, p: b.Page, name, html, js):
        p.nav(*[(title, self.link(page)) for page, title in self.PAGES], active=self.link(name))
        cfg = {'type': self.type, 'url': self.url, 'model': self.model, 'embedding_model': self.embedding_model}
        cfg = json.dumps(cfg).replace('</', '<\\/')
        p(f'<style>{LMSTUDIO_CSS}{COPY_CSS}</style>')
        p(f'<div class="lms">{html}</div>')
        p(f'<script>(function() {{\nconst LMS = {cfg};\n{LMSTUDIO_JS}\n{js}\n}})();</script>')

    def part_index(self, p: b.Page, params={}):
        self.part_page(p, 'index', LLMAPI_STATUS_HTML, LLMAPI_STATUS_JS)

    def part_models(self, p: b.Page, params={}):
        self.part_page(p, 'models', LLMAPI_MODELS_HTML, LLMAPI_MODELS_JS)

    def part_chat(self, p: b.Page, params={}):
        self.part_page(p, 'chat', LMSTUDIO_CHAT_HTML + LLMAPI_CHAT_EXTRA_HTML, LMSTUDIO_CHAT_JS + LLMAPI_CHAT_EXTRA_JS)

    def part_embeddings(self, p: b.Page, params={}):
        self.part_page(p, 'embeddings', LMSTUDIO_EMBED_HTML, LMSTUDIO_EMBED_JS)

    def part_queue(self, p: b.Page, params={}):
        p.nav(*[(title, self.link(page)) for page, title in self.PAGES], active=self.link('queue'))
        part_queue_prompts(p, self)


class OpenAiLLM(LlmApi):
    """
    Kompatibel zum früheren gptllm (OPENAI_MODEL, OPENAI_KEY, OPENAI_BASEURL), ohne openai-Paket.
    """

    MODELS = ['gpt-4o', 'gpt-4o-mini', 'gpt-4']

    def __init__(self, api_key=None, args: u.Args = None, type='gptllm', model=None, url=None, **kwargs):
        if args is None:
            args = u.Args()
        super().__init__(type=type, model=model or args.get('OPENAI_MODEL', 'gpt-4o'),
                         key=api_key or args.get('OPENAI_KEY', None) or args.get('OPENAI_API_KEY', None),
                         url=url or args.get('OPENAI_BASEURL', None), temperature=kwargs.pop('temperature', 0),
                         args=args, **kwargs)


LLMAPI_STATUS_HTML = """
<h2>API</h2>
<div class="lms-row"><label>URL</label><code id="lms-url"></code> <span id="lms-provider" class="lms-tag"></span></div>
<div class="lms-row"><label>Status</label><span><span class="lms-dot" id="lms-dot"></span><span id="lms-state">...</span></span></div>
<div class="lms-row"><label>API-Key</label><span id="lms-key"></span></div>
<div class="lms-row"><label>Modell</label><code id="lms-model-cfg"></code></div>
<div class="lms-row"><label>Embedding-Modell</label><code id="lms-emb-cfg"></code></div>
<div class="lms-row"><label>Anfragen</label><span id="lms-requests"></span></div>
<div class="lms-row"><label>Tokens</label><span id="lms-tokens"></span></div>
<div class="lms-row"><label>Kosten</label><span id="lms-cost"></span></div>
<div class="lms-row"><label>Letzter Fehler</label><span id="lms-error"></span></div>
<div id="lms-or" style="display: none">
  <h2>OpenRouter</h2>
  <div class="lms-row"><label>Key</label><span id="lms-or-key"></span></div>
  <div class="lms-row"><label>Guthaben</label><span id="lms-credits">-</span> <button id="lms-credits-btn">Abfragen</button></div>
</div>
<div class="lms-row"><button id="lms-refresh">Aktualisieren</button></div>
<div class="lms-msg" id="lms-msg"></div>
"""

LLMAPI_STATUS_JS = r"""
(function() {
  const money = (v) => v == null ? '-' : '$' + Number(v).toFixed(4);
  function refresh() {
    job({ op: 'status' }).then((r) => {
      if (!r.success) { msg('lms-msg', r.message, true); return; }
      $('lms-url').textContent = r.url;
      $('lms-provider').textContent = r.provider;
      $('lms-dot').classList.toggle('on', r.online);
      $('lms-state').textContent = r.online ? 'erreichbar' : 'nicht erreichbar';
      $('lms-key').textContent = r.key_set ? 'gesetzt' : 'nicht gesetzt';
      $('lms-model-cfg').textContent = r.model || '(Standard)';
      $('lms-emb-cfg').textContent = r.embedding_model || '(Standard)';
      $('lms-requests').textContent = r.requests + ' (' + r.errors + ' Fehler)';
      $('lms-tokens').textContent = r.prompt_tokens + ' Prompt + ' + r.completion_tokens + ' Antwort';
      $('lms-cost').textContent = money(r.cost);
      $('lms-error').textContent = r.last_error || '-';
      $('lms-or').style.display = r.openrouter ? '' : 'none';
      const k = r.key_info || {};
      $('lms-or-key').textContent = k.error ? k.error : (k.label || '') + ' | Verbrauch ' + money(k.usage) +
        ' | Limit ' + (k.limit == null ? 'keins' : money(k.limit)) +
        (k.limit_remaining != null ? ' | übrig ' + money(k.limit_remaining) : '') + (k.is_free_tier ? ' | Free-Tier' : '');
    });
  }
  $('lms-credits-btn').addEventListener('click', () => job({ op: 'credits' }).then((r) => {
    $('lms-credits').textContent = r.success ? money(r.total_credits - r.total_usage) + ' (' + money(r.total_usage) +
      ' von ' + money(r.total_credits) + ' verbraucht)' : r.message;
  }));
  $('lms-refresh').addEventListener('click', refresh);
  refresh();
})();
"""

LLMAPI_MODELS_HTML = """
<h2>Modelle</h2>
<div class="lms-row"><label>Filter</label>
  <select id="lms-kind"><option value="">alle</option><option value="llm">LLM</option>
    <option value="embedding">Embedding</option></select>
  <input type="text" id="lms-search" placeholder="Suche (z.B. claude, :free)" />
  <label><input type="checkbox" id="lms-vision" /> Vision</label>
  <label><input type="checkbox" id="lms-tools" /> Tools</label>
  <label><input type="checkbox" id="lms-free" /> kostenlos</label>
  <button id="lms-refresh">Neu laden</button></div>
<div class="lms-msg" id="lms-msg"></div>
<table class="lms-table" id="lms-table">
  <thead><tr><th>Modell</th><th>Typ</th><th>Kontext</th><th>$/1M Prompt</th><th>$/1M Antwort</th></tr></thead>
  <tbody></tbody>
</table>
"""

LLMAPI_MODELS_JS = r"""
(function() {
  const tbody = document.querySelector('#lms-table tbody');
  let all = [];
  function render() {
    const s = $('lms-search').value.toLowerCase();
    const list = all.filter((m) => (!s || (m.id + ' ' + m.name).toLowerCase().includes(s)) &&
      (!$('lms-vision').checked || m.vision) && (!$('lms-tools').checked || m.tool_use) && (!$('lms-free').checked || m.free));
    tbody.innerHTML = list.slice(0, 500).map((m) => {
      const tags = ['vision', 'tool_use', 'reasoning', 'structured_outputs', 'free'].filter((t) => m[t])
        .map((t) => '<span class="lms-tag">' + t + '</span>').join('');
      return '<tr><td><b>' + esc(m.name) + '</b><br /><code>' + esc(m.id) + '</code></td><td>' + esc(m.kind) +
        '<br />' + tags + '</td><td>' + esc(m.context_length || '') + '</td><td>' +
        esc(m.prompt_price == null ? '' : m.prompt_price) + '</td><td>' +
        esc(m.completion_price == null ? '' : m.completion_price) + '</td></tr>';
    }).join('');
    msg('lms-msg', list.length + ' von ' + all.length + ' Modellen');
  }
  function load(refresh) {
    msg('lms-msg', 'Lade ...');
    job({ op: 'models', kind: $('lms-kind').value, refresh: refresh ? 1 : 0 }).then((r) => {
      if (!r.success) { msg('lms-msg', r.message, true); return; }
      all = r.models;
      render();
    });
  }
  $('lms-kind').addEventListener('change', () => load(false));
  ['lms-search', 'lms-vision', 'lms-tools', 'lms-free'].forEach((id) => $(id).addEventListener('input', render));
  $('lms-refresh').addEventListener('click', () => load(true));
  load(false);
})();
"""

# Zusatzoptionen der Chat-Seite: Werte gehen über einen Hook in job() mit
LLMAPI_CHAT_EXTRA_HTML = """
<div class="lms-row"><label>Erweitert</label>
  <label><input type="checkbox" id="lms-json" /> JSON-Antwort</label>
  Reasoning <select id="lms-reasoning"><option value="">aus</option><option>low</option><option>medium</option>
    <option>high</option></select>
  Tool-Runner <input type="text" id="lms-tool-runners" placeholder="z.B. rag, order_extract" style="width: 220px" /></div>
"""

LLMAPI_CHAT_EXTRA_JS = r"""
(function() {
  const orig = job;
  job = function(data) {
    if (data.op === 'chat') {
      if ($('lms-json').checked) data.response_format = 'json';
      if ($('lms-reasoning').value) data.reasoning = $('lms-reasoning').value;
      const tr = $('lms-tool-runners').value.split(',').map((s) => s.trim()).filter((s) => s);
      if (tr.length) data.tool_runners = JSON.stringify(tr);
    }
    return orig(data).then((r) => {
      // nach dem Handler der Chat-Seite, der lms-stats neu setzt
      if (r && r.cost) setTimeout(() => { $('lms-stats').textContent += ' | $' + Number(r.cost).toFixed(5); }, 0);
      if (r && r.tool_results && r.tool_results.length) {
        setTimeout(() => msg('lms-msg', 'Tools: ' + r.tool_results.map((t) => t.name).join(', ')), 0);
      }
      return r;
    });
  };
})();
"""


class CohereLlm(BaseLLM):
    """
    Schickt Prompts an die Cohere-Chat-API.
    """

    MODULES = ['cohere']
    TAGS = ['external-api', 'llm']

    def __init__(self, api_key=None, args:u.Args=None):
        super().__init__('cohere')
        self.model = 'command'
        self.last_request = 0
        self.define_vars('model', 'last_request')
        if args is None:
            args = u.Args()
        import cohere
        self.cohere = cohere
        self.co = cohere.Client(api_key=args.get('COHERE_API_KEY', api_key))

    def prompt(self, prompt, data={}):
        if time.time() - self.last_request < 2:
            time.sleep(2)
        self.last_request = time.time()
        resp = self.co.chat(message=prompt, model=self.model)
        return self.success('ok', response=resp.text)


class Gemini(BaseLLM):
    """
    Schickt Prompts an Google Gemini (gemini-2.5-flash).
    """

    MODULES = ['google-genai']
    TAGS = ['external-api', 'llm']

    MODEL = 'gemini-3.8-flash'

    def __init__(self, api_key=None, args:u.Args=None):
        super().__init__('gemini')
        from google import genai
        if api_key is None:
            if args is None:
                args = u.Args()
            api_key = args['gemini']
        os.environ["GEMINI_API_KEY"] = str(api_key)
        #genai.configure(api_key=api_key)
        self.client = genai.Client(api_key=api_key)

    def prompt(self, prompt, data={}):
        response = self.client.models.generate_content(
            model=self.MODEL,
            contents=prompt
        )
        return self.success('ok', response=response.text)


class TransformText(nlp.TextExecutor):
    """
      Template für einen Prompt der auf dem llm_type ausgefuehrt wird
    """

    TAGS = [r.TAG.TEXT_TRANSFORM]

    generation_strings = [
        'Ja gerne, '
    ]
    
    def __init__(self, type=None, llm_type='llm', pre='', post=''):
        super().__init__()
        if type is not None:
            self.type = type
        self.define_vars('llm_type', 'pre', 'post')
        self.llm_type = llm_type
        self.post = post
        self.pre = pre
        self.text_result("Formt den Text per LLM-Prompt (pre + text + post) um", response='str', value='str')

    def remove_generation_string(self, response: str):
        # TODO remove LLM "Hier ist der Text"
        for s in self.generation_strings:
            if response.startswith(s):
                response = response[len(s):]
                break
        return response

    def execute_text(self, text, data={}):
        d = self.getParentClass(r.LazyDispatcher)
        prompt = self.pre + text + self.post
        resp = d(type=self.llm_type, prompt=prompt)
        resp['response'] = self.remove_generation_string(resp['response'])
        resp['value'] = resp['response']
        return resp


class Tool:
    @staticmethod
    def add_two_numbers(a: int, b: int) -> int:
        """
        Add two numbers

        Args:
          a: The first integer number
          b: The second integer number

        Returns:
          int: The sum of the two numbers
        """
        print("Tool Call")
        return a + b

    def run(self):
        # via https://ollama.com/blog/functions-as-tools
        import ollama
        response = ollama.chat(
            'qwen3:14b',
            messages=[{'role': 'user', 'content': 'What is Paris?'}],
            tools=[self.add_two_numbers],  # Actual function reference
        )
        print(response)
        # response enthält tool_calls=None oder array
        # ToolCall(function=Function(name='add_two_numbers', arguments={'a': 10, 'b': 10}))]




def remove_think(text):
    """
    Removes everything between the markers ' Start' and '' in a string.
    Parameters:
    - text: The input string to process.
    Returns:
    - The processed string with the content between the markers removed.
    """
    start_marker = "[THINK]"
    end_marker = "[/THINK]"
    start_index = text.find(start_marker)
    end_index = text.find(end_marker)
    if start_index != -1 and end_index != -1:
        return text[:start_index] + text[end_index + len(end_marker):]
    else:
        return text


def query(image_path, prompt, model="mistralai/magistral-small-2509", api_key=None):
    """
    Query an OpenAI model with an image and a text prompt.
    Parameters:
    - api_key: Your OpenAI API key.
    - image_path: Path to the image file you want to send.
    - prompt: The text prompt to accompany the image.
    - model: The model to use (default is gpt-4-vision-preview).
    Returns:
    - The response from the OpenAI API as a JSON object.
    """
    with open(image_path, "rb") as image_file:
        base64_image = base64.b64encode(image_file.read()).decode('utf-8')
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                ]
            }
        ],
        "max_tokens": 900
    }
    try:
        response = requests.post(
            "http://127.0.0.1:1234/v1/chat/completions",
            headers=headers,
            json=payload
        )
        response.raise_for_status()  # Raise an error for bad status codes
        data = response.json()
        choice = data['choices'][0]
        message = choice['message']
        choice['message']['content'] = remove_think(message['content']).strip()
        data['choices'][0] = choice
        data['response_text'] = choice['message']['content']
        return data
    except requests.exceptions.RequestException as e:
        print(f"An error occurred: {e}")
        return None

# query('/mnt/c/Users/bsalg/Desktop/QwenImageEdit/1.png', "Beschreibe das Bild")
# query('/mnt/c/Users/bsalg/Desktop/QwenImageEdit/1.png', "Beschreibe das Bild! Antworte als JSON mit {\"Beschreibung\": \"...\"} ")


class Vision(r.BaseJobExecutor):
    """
    Lässt Bilder aus nweb von einem Vision-Modell beschreiben und speichert die Beschreibung als Metadaten.
    """
    meta_ns = 'ai'
    meta_name = 'description_de'
    limit = 10
    prompt = "Beschreibe das Bild! Antworte als JSON mit {\"Beschreibung\": \"...\"} "

    def __init__(self):
        super().__init__('vision')
        self.define_vars('meta_ns', 'meta_name', 'limit', 'prompt')
        self.define_sig(PStr('op', 'map'))\
            .set_description("Beschreibt nweb-Bilder per Vision-LLM und speichert das Ergebnis als Meta-Attribut")\
            .r_success()

    def execute_map(self, data):
        self.nweb_map()
        return self.success('ok')

    def mapFn(self, doc, n):
        filename = 'current.jpg'
        doc.downloadThumbnail(file=filename, size='m')
        r = query(filename, self.prompt)
        t = r['response_text']
        response = json.loads(t.replace('```json', '').replace('```', ''))
        return response['Beschreibung']

    def nweb_map(self):
        from nwebclient import NWebClient
        nc = NWebClient(None)
        nc.mapDocMeta(self.meta_ns, self.meta_name, filterArgs='kind=image', limit=self.limit, update=True, mapFunction=self.mapFn)


class QueuePromptTable(NwebTable):
    """
      Prompts in queue_prompts der nweb-Persistence (sqlite oder MySQL), ohne Persistence nur im Speicher.

      status: held (wartet auf run_batch), queued (ausstehend), running, done, error
      tags: JSON-Liste, Prompts mit gleichem Tag können per LlmQueue.run_batch gesammelt verarbeitet werden
    """

    TABLE = 'queue_prompts'
    SCHEMA = {
        'guid': 'varchar(64)',
        'llm': 'varchar(255) DEFAULT NULL',
        'prompt': 'text',
        'on_done': 'text',
        'status': 'varchar(32) DEFAULT NULL',
        'created': 'REAL DEFAULT NULL',
        'started': 'REAL DEFAULT NULL',
        'done': 'REAL DEFAULT NULL',
        'response': 'text',
        'message': 'text',
        'tags': 'text',
    }
    JSON_COLS = ('on_done', 'tags')
    OPEN = ('held', 'queued', 'running')

    def rows(self, llm: str = None, status=None, limit=500, oldest_first=False, tag: str = None) -> list:
        """ :return: neueste zuerst (oldest_first: älteste zuerst) """
        return self.find({'llm': llm, 'status': tuple(status) if status is not None else None},
                         limit=limit, oldest_first=oldest_first, tag=tag)

    def tag_counts(self, status=('held', 'queued')) -> dict:
        """ Anzahl der Prompts je Tag (mit status) """
        res = {}
        for row in self.rows(status=status, limit=0):
            for t in row.get('tags') or []:
                res[t] = res.get(t, 0) + 1
        return res


def replace_response(value, response: str):
    """ ersetzt '#response' in Werten (auch verschachtelt) durch die Antwort des LLM """
    if isinstance(value, dict):
        return {k: replace_response(v, response) for k, v in value.items()}
    if isinstance(value, list):
        return [replace_response(v, response) for v in value]
    if isinstance(value, str):
        return response if value == '#response' else value.replace('#response', response)
    return value


class LlmQueue(r.BaseJobExecutor):
    """
      Allgemeine Warteschlange für Prompts an beliebige LLM-Runner: Prompts werden in queue_prompts
      (nweb-Persistence) gespeichert und nacheinander vom jeweils angegebenen LLM-Runner verarbeitet.
      Danach wird der Job on_done ausgeführt, '#response' wird darin durch die Antwort ersetzt.

        Config (runners):
            llm_queue: nxml.llm:LlmQueue

        Jobs:
            {"type": "llm_queue", "op": "prompt", "llm": "lmstudio", "prompt": "Hallo",
             "on_done": {"type": "log", "message": "#response"}}

        Stapel: Prompts mit tags und hold=1 bleiben liegen (status held), bis run_batch alle Prompts eines
        Tags auf einmal verarbeitet (je LLM-Runner direkt nacheinander, das Modell bleibt dabei geladen):
            {"type": "llm_queue", "op": "prompt", "llm": "lmstudio", "prompt": "...", "tags": ["order"], "hold": 1}
            {"type": "llm_queue", "op": "run_batch", "tag": "order"}
    """

    TAGS = ['llm']

    def __init__(self, type='llm_queue', interval=5):
        """
        :param interval: Sekunden, nach denen der Worker erneut nach ausstehenden Prompts sucht
        """
        super().__init__(type)
        self.interval = float(interval)
        self.table = None
        self.table_lock = threading.Lock()
        # Worker und run_batch verarbeiten nie gleichzeitig
        self.process_lock = threading.RLock()
        self.batches = {}
        self.wakeup = threading.Event()
        self.worker = None
        self.processed = 0
        self.define_vars('interval', 'processed')

    # --- Persistenz -----------------------------------------------------------------------------

    def prompts_table(self) -> QueuePromptTable:
        """ Tabelle beim ersten Zugriff anlegen (root.nweb ist erst dann gesetzt) und den Worker starten """
        with self.table_lock:
            if self.table is None:
                try:
                    self.table = QueuePromptTable(nweb_store_of(self))
                except Exception as e:
                    self.error("queue_prompts nicht verfügbar: " + str(e))
                    self.table = QueuePromptTable(None)
                # nach einem Neustart abgebrochene Prompts erneut verarbeiten
                for row in self.table.rows(status=('running',)):
                    self.table.update(row['guid'], status='queued')
            self.start_worker()
            return self.table

    # --- Worker ---------------------------------------------------------------------------------

    def start_worker(self):
        if self.worker is None or not self.worker.is_alive():
            self.worker = threading.Thread(target=self.work, daemon=True, name=f'{self.type}-worker')
            self.worker.start()

    def work(self):
        while True:
            try:
                with self.process_lock:
                    rows = self.table.rows(status=('queued',), limit=1, oldest_first=True)
                    if rows:
                        self.process(rows[0])
                if rows:
                    continue
            except Exception as e:
                self.error("LlmQueue: " + str(e))
            self.wakeup.wait(self.interval)
            self.wakeup.clear()

    def run_job(self, job: dict) -> dict:
        root = self.getRoot()
        if root is None or root is self:
            raise Exception('kein Dispatcher für ' + str(job.get('type')))
        return root.execute(dict(job))

    def process(self, row: dict):
        guid = row['guid']
        llm = row['llm']
        self.table.update(guid, status='running', started=time.time())
        try:
            if not llm:
                raise Exception('kein LLM-Runner angegeben')
            res = self.run_job({'type': llm, 'prompt': row['prompt']})
            if not isinstance(res, dict) or 'response' not in res:
                msg = res.get('message', '') if isinstance(res, dict) else str(res)
                raise Exception('keine Antwort vom LLM ' + llm + (': ' + str(msg) if msg else ''))
            response = str(res['response'])
        except Exception as e:
            self.table.update(guid, status='error', done=time.time(), message=str(e))
            self.error(f"Prompt {guid}: {e}")
            return
        self.table.update(guid, status='done', done=time.time(), response=response, message='ok')
        self.processed += 1
        self.emit_event('prompt_done', guid=guid, llm=llm, response=response)
        if row.get('on_done'):
            try:
                res = self.run_job(replace_response(row['on_done'], response))
                if isinstance(res, dict) and res.get('success') is False:
                    self.table.update(guid, message='on_done: ' + str(res.get('message', 'fehlgeschlagen')))
            except Exception as e:
                self.table.update(guid, message='on_done: ' + str(e))
                self.error(f"on_done {guid}: {e}")

    # --- Ops ------------------------------------------------------------------------------------

    @op("Stellt einen Prompt in die Queue (queue_prompts). on_done: Job, der ausgeführt wird, wenn der Prompt "
        "verarbeitet wurde, '#response' wird darin durch die Antwort ersetzt. llm: type des LLM-Runners",
        result={'success': 'bool', 'guid': 'str'})
    def prompt(self, prompt: str, llm: str, guid: str = None, on_done: dict = None, tags=None, hold: bool = False):
        """
        :param tags: Liste oder Komma-getrennt, z.B. ['mailextract', 'order']
        :param hold: nicht sofort verarbeiten, sondern erst mit run_batch(tag) (nur mit tags)
        """
        if not llm:
            return self.fail('llm fehlt: type des LLM-Runners angeben')
        tags = parse_tags(tags)
        hold = str(hold).strip().lower() in ('1', 'true', 'yes', 'on') if isinstance(hold, str) else bool(hold)
        if hold and not tags:
            return self.fail('hold braucht tags, sonst kann run_batch den Prompt nicht finden')
        table = self.prompts_table()
        guid = guid or u.guid()
        if table.get(guid) is not None:
            return self.fail('guid existiert bereits: ' + guid, guid=guid)
        status = 'held' if hold else 'queued'
        table.insert({'guid': guid, 'llm': llm, 'prompt': prompt, 'on_done': on_done or None, 'tags': tags or None,
                      'status': status, 'created': time.time()})
        if not hold:
            self.wakeup.set()
        return self.success(status, guid=guid, status=status)

    @op("Verarbeitet alle wartenden Prompts (held und queued) mit dem Tag auf einmal, je LLM-Runner direkt "
        "nacheinander. background=1: im Hintergrund, Ergebnis per Event batch_done",
        result={'success': 'bool', 'count': 'int', 'done': 'int', 'errors': 'int'})
    def run_batch(self, tag: str, llm: str = '', limit: int = 0, background: bool = False):
        if not tag:
            return self.fail('tag fehlt')
        table = self.prompts_table()
        with self.table_lock:
            if self.batches.get(tag, {}).get('running'):
                return self.fail('Stapel läuft schon: ' + tag, count=0, done=0, errors=0)
            rows = table.rows(llm or None, ('held', 'queued'), limit=int(limit or 0), oldest_first=True, tag=tag)
            # Reihenfolge: nach LLM gruppiert, darin älteste zuerst
            rows.sort(key=lambda row: (str(row.get('llm') or ''), row.get('created') or 0))
            self.batches[tag] = {'running': True, 'count': len(rows), 'done': 0, 'errors': 0, 'started': time.time()}
        if background:
            threading.Thread(target=self._run_batch, args=(tag, rows), daemon=True,
                             name=f'{self.type}-batch-{tag}').start()
            return self.success('gestartet', count=len(rows), done=0, errors=0)
        state = self._run_batch(tag, rows)
        return self.success('ok', count=state['count'], done=state['done'], errors=state['errors'])

    def _run_batch(self, tag: str, rows: list) -> dict:
        state = self.batches[tag]
        try:
            with self.process_lock:
                for row in rows:
                    current = self.table.get(row['guid'])
                    if current is None or current.get('status') not in ('held', 'queued'):
                        continue  # inzwischen gelöscht oder verarbeitet
                    self.process(current)
                    if (self.table.get(row['guid']) or {}).get('status') == 'done':
                        state['done'] += 1
                    else:
                        state['errors'] += 1
        finally:
            state['running'] = False
            state['finished'] = time.time()
        self.emit_event('batch_done', tag=tag, count=state['count'], done=state['done'], errors=state['errors'])
        return state

    @op("Anzahl wartender Prompts (held, queued) je Tag", result={'success': 'bool', 'tags': 'dict'})
    def batch_tags(self):
        return self.success('ok', tags=self.prompts_table().tag_counts())

    @op("Status und Antwort eines Prompts", result={'success': 'bool', 'prompt': 'dict'})
    def get(self, guid: str):
        row = self.prompts_table().get(guid)
        return self.success('ok', prompt=row) if row else self.fail('unbekannte guid')

    @op("Prompts aus queue_prompts, status: Komma-getrennt (z.B. held,queued,running), leer: alle, tag: nur mit Tag",
        result={'success': 'bool', 'prompts': 'list'})
    def list_prompts(self, status: str = '', llm: str = '', limit: int = 100, tag: str = ''):
        st = tuple(s.strip() for s in status.split(',') if s.strip()) or None
        return self.success('ok', prompts=self.prompts_table().rows(llm or None, st, limit, tag=tag or None))

    @op("Prompt aus der Queue entfernen", result={'success': 'bool'})
    def delete(self, guid: str):
        self.prompts_table().delete(guid)
        return self.success('gelöscht')

    # --- Web ------------------------------------------------------------------------------------

    def part_index(self, p: b.Page, params={}):
        table = self.prompts_table()
        p.prop("Gespeichert", f'ja ({QueuePromptTable.TABLE})' if table.persistent else
               'nein, keine nweb-Persistence, nur bis zum Neustart')
        p.prop("Verarbeitet", str(self.processed))
        counts = table.tag_counts()
        if counts:
            p.h3("Wartende Stapel")
            for tag, n in sorted(counts.items()):
                state = self.batches.get(tag, {})
                info = f" (läuft: {state['done'] + state['errors']}/{state['count']})" if state.get('running') else ''
                p.div(f"{esc(tag)}: {n} Prompts{info} " +
                      self.action_btn_parametric("Jetzt verarbeiten",
                                                 {'type': self.type, 'op': 'run_batch', 'tag': tag, 'background': 1}))
        p.h3("Ausstehende Prompts")
        part_prompt_table(p, table.rows(status=QueuePromptTable.OPEN, oldest_first=True))
        p.h3("Zuletzt verarbeitet")
        part_prompt_table(p, table.rows(status=('done', 'error'), limit=20))


def part_prompt_table(p: b.Page, rows: list):
    if not rows:
        p.div('Keine Prompts.')
        return
    html = '<table class="table"><tr><th>Erstellt</th><th>LLM</th><th>Status</th><th>Tags</th><th>Prompt</th>' \
           '<th>on_done</th><th>Antwort / Meldung</th></tr>'
    for row in rows:
        created = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(row['created'])) if row.get('created') else ''
        prompt = str(row.get('prompt') or '')
        info = str(row.get('response') or row.get('message') or '')
        on_done = json.dumps(row['on_done']) if row.get('on_done') else ''
        html += f'<tr title="{esc(str(row["guid"]))}"><td>{esc(created)}</td><td>{esc(str(row.get("llm") or ""))}</td>' \
                f'<td>{esc(str(row.get("status") or ""))}</td><td>{esc(", ".join(row.get("tags") or []))}</td>' \
                f'<td>{esc(prompt[:300])}</td>' \
                f'<td><code>{esc(on_done[:200])}</code></td><td>{esc(info[:300])}</td></tr>'
    p(html + '</table>')


def part_queue_prompts(p: b.Page, llm_runner):
    """ ausstehende Prompts für den LLM-Runner (aus geladenen LlmQueue-Runnern bzw. direkt aus queue_prompts) """
    dispatcher = next((x for x in llm_runner.getParents() if hasattr(x, 'get_runner_by_class')), None)
    queues = dispatcher.get_runner_by_class('LlmQueue') if dispatcher is not None else []
    rows, persistent = {}, False
    try:
        for q in queues:
            table = q.prompts_table()
            persistent = persistent or table.persistent
            for row in table.rows(llm_runner.type, QueuePromptTable.OPEN):
                rows[row['guid']] = row
        nw = nweb_store_of(llm_runner)
        if not persistent and nw is not None:
            for row in QueuePromptTable(nw).rows(llm_runner.type, QueuePromptTable.OPEN):
                rows[row['guid']] = row
    except Exception as e:
        p.div('Fehler beim Lesen der Queue: ' + esc(str(e)))
    p.h3(f"Ausstehende Prompts ({len(rows)})")
    part_prompt_table(p, sorted(rows.values(), key=lambda row: row.get('created') or 0))
    if not queues:
        p.div('Kein LlmQueue-Runner geladen, z.B. llm_queue: nxml.llm:LlmQueue')
