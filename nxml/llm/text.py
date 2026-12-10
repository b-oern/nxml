#
# Project: nxml
#
# Konfigurierte Text-Operationen (Prompts) auf einem LLM ausführen
#
#   LlmTextOperations:   ruft den LLM-Runner direkt auf
#   LlmQueuedOperations: stellt die Prompts in eine LlmQueue, Ergebnisse liegen in der nweb-Persistence
#
#   runners:
#     llmtextops1: nxml.llm.text:LlmTextOperations(type='llmtextops1', llm='lmstudio')
#     llmqueuedops1: nxml.llm.text:LlmQueuedOperations(type='llmqueuedops1', queue_type='llm_queue', ops_key='llmtextops1')
#
#   llmtextops1:
#     llm: lmstudio                # optional, sonst Parameter llm
#     highlight_diff: true         # optional, Änderungen zum Original standardmäßig hervorheben
#     tabs_from: 7                 # optional, ab so vielen Operationen Buttons in Reitern nach tags gruppieren
#     post_prompt: Antworte nur mit dem Text, kein ok gerne, hier der überarbeitete Text.
#     operations:
#       - title: Umgangssprachlich
#         prompt: Formuliere den Text umgangssprachlich
#         tags: ["Stil"]             # optional, Reiter (ohne tags: Sonstige)
#
# Die Einstellungen stehen in args[ops_key] (Standard: args[type]). Der Button "Config neu laden" auf der
# Einstellungsseite (op reload_settings) erzeugt ein neues Args-Objekt und liest sie erneut ein.
#
import difflib
import json
import re
import time
import threading
from html import escape as esc

from nwebclient import runner as r
from nwebclient.runner import op
from nwebclient import base as b
from nwebclient import util as u

from nxml.llm import remove_think
from nxml.store import NwebTable, nweb_store_of, parse_tags
from nxml.webui import COPY_CSS


def to_bool(value, default=False) -> bool:
    if value is None or value == '':
        return default
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes', 'on', 'ja')
    return bool(value)


def parse_operations(value) -> list:
    """ operations als Liste [{title, prompt, tags}] oder Dict {title: prompt} -> [{title, prompt, tags}] """
    if isinstance(value, dict):
        value = [{'title': k, 'prompt': v} for k, v in value.items()]
    res = []
    for item in value or []:
        if isinstance(item, dict) and item.get('prompt'):
            prompt = str(item['prompt'])
            res.append({'title': str(item.get('title') or prompt[:40]), 'prompt': prompt,
                        'tags': [str(t) for t in parse_tags(item.get('tags'))]})
    return res


OTHER_TAG = 'Sonstige'


def group_operations(operations: list) -> dict:
    """ Tag -> Operationen (Reihenfolge des ersten Auftretens), ohne Tag unter OTHER_TAG """
    groups = {}
    for o in operations:
        for tag in o.get('tags') or [OTHER_TAG]:
            groups.setdefault(tag, []).append(o)
    if OTHER_TAG in groups:
        groups[OTHER_TAG] = groups.pop(OTHER_TAG)
    return groups


def build_prompt(prompt: str, text: str, post_prompt: str = '') -> str:
    parts = [prompt.strip(), 'Text:\n' + text.strip()]
    if post_prompt and post_prompt.strip():
        parts.append(post_prompt.strip())
    return '\n\n'.join(parts)


def clean_response(response: str) -> str:
    return remove_think(str(response or '')).strip()


_TOKENS = re.compile(r'\s+|\w+|[^\w\s]')


def diff_html(original: str, changed: str) -> str:
    """ Wort-Diff als HTML: neue Teile in <ins>, entfernte in <del> """
    a, b_ = _TOKENS.findall(original or ''), _TOKENS.findall(changed or '')
    res = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b_, autojunk=False).get_opcodes():
        if tag == 'equal':
            res.append(esc(''.join(b_[j1:j2])))
            continue
        old, new = ''.join(a[i1:i2]), ''.join(b_[j1:j2])
        if old.strip():
            res.append(f'<del>{esc(old)}</del>')
        if new.strip():
            res.append(f'<ins>{esc(new)}</ins>')
        elif new:
            res.append(esc(new))
    return ''.join(res)


class TextOperationsBase(r.BaseJobExecutor):
    """ Gemeinsame Einstellungen und Seiten von LlmTextOperations und LlmQueuedOperations """

    TAGS = [r.TAG.TEXT_TRANSFORM]
    QUEUED = False

    def __init__(self, type, llm='lmstudio', ops_key=None, highlight_diff=False, tabs_from=7, args: u.Args = None):
        super().__init__(type)
        self.ops_key = ops_key or type
        self.default_tabs_from = int(tabs_from)
        self.tabs_from = self.default_tabs_from
        self.default_llm = llm
        self.default_highlight_diff = to_bool(highlight_diff)
        self.llm = llm
        self.highlight_diff = self.default_highlight_diff
        self.post_prompt = ''
        self.operations = []
        self.define_vars('llm', 'ops_key', 'post_prompt', 'highlight_diff')
        self.reload(args)

    # --- Einstellungen --------------------------------------------------------------------------

    def config(self, args: u.Args = None) -> dict:
        cfg = (args if args is not None else u.Args()).get(self.ops_key, {})
        return cfg if isinstance(cfg, dict) else {}

    def reload(self, args: u.Args = None) -> dict:
        """ liest args[ops_key] (neu) ein, ohne args wird u.Args() neu erzeugt """
        self.args = args if args is not None else u.Args()
        cfg = self.config(self.args)
        self.llm = str(cfg.get('llm') or self.default_llm)
        self.post_prompt = str(cfg.get('post_prompt') or '')
        self.highlight_diff = to_bool(cfg.get('highlight_diff'), self.default_highlight_diff)
        self.tabs_from = int(cfg.get('tabs_from') or self.default_tabs_from)
        self.operations = parse_operations(cfg.get('operations'))
        return cfg

    @op("Einstellungen aus args[ops_key] neu einlesen", result={'success': 'bool', 'operations': 'list'})
    def reload_settings(self):
        self.reload()
        return self.success('ok', llm=self.llm, post_prompt=self.post_prompt, operations=self.operations)

    @op("Konfigurierte Operationen", result={'success': 'bool', 'operations': 'list'})
    def list_operations(self):
        return self.success('ok', llm=self.llm, operations=self.operations)

    def find_operation(self, operation: str):
        for o in self.operations:
            if o['title'] == operation:
                return o
        if str(operation).isdigit() and int(operation) < len(self.operations):
            return self.operations[int(operation)]
        return None

    def prepare(self, text: str, operation: str):
        """ :return: (operation, prompt) oder wirft Exception """
        o = self.find_operation(operation)
        if o is None:
            raise Exception('unbekannte Operation: ' + str(operation))
        if not str(text or '').strip():
            raise Exception('kein Text')
        return o, build_prompt(o['prompt'], text, self.post_prompt)

    def run_job(self, job: dict) -> dict:
        root = self.getRoot()
        if root is None or root is self:
            raise Exception('kein Dispatcher für ' + str(job.get('type')))
        return root.execute(dict(job))

    def execute_text(self, text, data={}):
        return self.apply(text, data.get('operation', '0'))

    # --- Web ------------------------------------------------------------------------------------

    def nav(self, p: b.Page, active):
        p.nav(("Texte", self.link(self.part_index)), ("Ausführen", self.link(self.part_exec)),
              ("Einstellungen", self.link(self.part_settings)), active=self.link(active))

    def runners(self) -> list:
        """ geladene Runner des Dispatchers (ohne Dispatcher nur dieser) """
        root = self.getRoot()
        if root is None or root is self:
            return [self]
        loaded = getattr(root, 'loaded', None)
        try:
            return list(loaded()) if callable(loaded) else list(root)
        except Exception:
            return [self]

    @staticmethod
    def scalar(value) -> bool:
        return isinstance(value, (str, int, float, bool))

    def text_signature(self, runner, sig) -> dict:
        """ Signatur als dict für die Exec-Seite, None wenn sie keinen freien str-Parameter hat """
        params = [x for x in sig if x.name not in ('type', 'op')]
        free = [x for x in params if not x.has_default_value()]
        text_params = [x.name for x in free if str(x.type).lower() in ('str', 'string')]
        if not text_params:
            return None
        named = isinstance(sig.name, str) and sig.name != ''
        fixed = {}
        for x in params:
            if not x.has_default_value() or not self.scalar(x.default_value):
                continue
            base_param = next((y for y in sig.base if y.name == x.name), None) if sig.base is not None else None
            if not named or (sig.base is not None and (base_param is None or
                                                        base_param.default_value != x.default_value)):
                fixed[x.name] = x.default_value  # unbenannte Signaturen und vorbelegte Werte abgeleiteter
        if named:
            fixed['op'] = sig.name
        prefer = next((n for n in ('text', 'prompt', 'value', 'content') if n in text_params), text_params[0])
        return {'runner': runner.type, 'label': sig.label(), 'description': sig.description or '',
                'text_params': text_params, 'text_param': prefer, 'fixed': fixed,
                'free': [{'name': x.name, 'type': str(x.type)} for x in free]}

    def text_signatures(self) -> list:
        res = []
        for runner in sorted(self.runners(), key=lambda x: str(getattr(x, 'type', ''))):
            for sig in getattr(runner, 'signatures', None) or []:
                try:
                    item = self.text_signature(runner, sig)
                except Exception as e:
                    self.debug('Signatur ' + str(sig) + ': ' + str(e))
                    continue
                if item is not None:
                    res.append(item)
        return res

    def part_exec(self, p: b.Page, params={}):
        """ Text (aus localStorage, vom exec-Link eines Ergebnisses) mit einer Signatur ausführen, die str erwartet """
        self.nav(p, self.part_exec)
        cfg = json.dumps({'sigs': self.text_signatures()}, ensure_ascii=False, default=str).replace('</', '<\\/')
        p(f'<style>{CSS}</style>')
        p('<div class="lto"><div class="lto-block">'
          '<textarea id="lto-exec-text" rows="8" placeholder="Text"></textarea>'
          '<input type="search" id="lto-exec-filter" placeholder="Signaturen filtern" />'
          '</div><div id="lto-exec-result"></div><div id="lto-sigs"></div>'
          '<div class="lto-meta">Nur Signaturen bereits geladener Runner mit einem str-Parameter ohne Standardwert.'
          '</div></div>')
        p(f'<script>(function() {{\nconst LTX = {cfg};\n{EXEC_JS}\n}})();</script>')

    def part_index(self, p: b.Page, params={}):
        self.nav(p, self.part_index)
        cfg = json.dumps({'type': self.type, 'queued': self.QUEUED, 'tabs_id': TABS_TPL_ID,
                          'exec_url': self.link(self.part_exec)})
        cfg = cfg.replace('</', '<\\/')
        p(f'<style>{CSS}\n{COPY_CSS}\n{b.PageTabs.CSS}</style>')
        p('<template id="lto-ops-tpl">')
        self.part_op_buttons(p)
        p('</template>')
        if not self.operations:
            p.div(f'Keine Operationen konfiguriert (args[{esc(self.ops_key)}].operations), siehe Einstellungen.')
        checked = ' checked' if self.highlight_diff else ''
        p('<div class="lto"><div class="lto-block" id="lto-input">'
          '<textarea id="lto-text" rows="10" placeholder="Text"></textarea>'
          '<div class="lto-tools"><button type="button" id="lto-paste" title="Text aus der Zwischenablage einfügen">'
          'Einfügen</button></div>'
          '<div class="lto-ops"></div>'
          f'<label><input type="checkbox" id="lto-diff"{checked} /> Änderungen hervorheben</label>'
          '</div><div id="lto-results"></div></div>')
        p(f'<script>(function() {{\nconst LTO = {cfg};\n{JS}\n}})();</script>')

    @staticmethod
    def op_button(o: dict) -> str:
        return f'<button type="button" class="lto-op" data-op="{esc(o["title"])}" title="{esc(o["prompt"])}">' \
               f'{esc(o["title"])}</button>'

    def part_op_buttons(self, p: b.Page):
        """ Vorlage der Aktions-Buttons, ab tabs_from Operationen in Reitern nach tags gruppiert """
        groups = group_operations(self.operations)
        if len(self.operations) < self.tabs_from or len(groups) < 2:
            p(''.join(self.op_button(o) for o in self.operations))
            return
        with p.tabs(id=TABS_TPL_ID, css=False) as t:
            for tag, ops in groups.items():
                with t(f'{tag} ({len(ops)})'):
                    p(''.join(self.op_button(o) for o in ops))

    def part_settings_extra(self, p: b.Page):
        pass

    def part_settings(self, p: b.Page, params={}):
        self.nav(p, self.part_settings)
        cfg = self.config(self.args)
        p(self.action_btn_parametric('Config neu laden', {'type': self.type, 'op': 'reload_settings'},
                                     on_success='function() { location.reload(); }',
                                     hint=f'Neues Args-Objekt erzeugen und args[{self.ops_key}] neu einlesen'))
        p.prop("Konfiguration", f"args[{esc(self.ops_key)}]")
        p.prop("LLM", esc(self.llm))
        self.part_settings_extra(p)
        p.prop("post_prompt", esc(self.post_prompt) or '-')
        p.prop("Änderungen hervorheben", 'ja' if self.highlight_diff else 'nein')
        p.prop("Reiter ab", f"{self.tabs_from} Operationen")
        html = '<table class="table"><tr><th>Titel</th><th>Prompt</th><th>Tags</th></tr>'
        for o in self.operations:
            html += f'<tr><td>{esc(o["title"])}</td><td>{esc(o["prompt"])}</td>' \
                    f'<td>{esc(", ".join(o["tags"]))}</td></tr>'
        p(html + '</table>')
        p.pre(esc(json.dumps(cfg, indent=2, ensure_ascii=False, default=str)))
        p('<h3>Referenz (YAML)</h3>')
        p.pre(esc(self.config_reference()))

    def config_reference(self) -> str:
        """ Beispiel-Config mit allen Schlüsseln von args[ops_key] """
        return CONFIG_REF.format(key=self.ops_key, llm=self.default_llm,
                                 highlight_diff=str(self.default_highlight_diff).lower(),
                                 tabs_from=self.default_tabs_from)


class LlmTextOperations(TextOperationsBase):
    """
      Führt konfigurierte Text-Operationen (Prompt + Text + post_prompt) direkt auf einem LLM-Runner aus.

        {"type": "llmtextops1", "op": "apply", "text": "...", "operation": "Umgangssprachlich"}

      Einstellungen aus args[ops_key] (Standard args[type]): post_prompt, operations [{title, prompt}], optional llm,
      highlight_diff.
    """

    def __init__(self, type='llmtextops', llm='lmstudio', ops_key=None, highlight_diff=False, tabs_from=7,
                 args: u.Args = None):
        """
        :param llm: type des LLM-Runners (args[ops_key].llm hat Vorrang)
        :param ops_key: Schlüssel der Einstellungen in args, Standard: type
        :param highlight_diff: Änderungen zum Original standardmäßig hervorheben
        :param tabs_from: ab so vielen Operationen die Buttons in Reitern nach tags gruppieren
        """
        super().__init__(type, llm, ops_key, highlight_diff, tabs_from, args=args)

    def ask_llm(self, prompt: str) -> str:
        res = self.run_job({'type': self.llm, 'prompt': prompt})
        if not isinstance(res, dict) or 'response' not in res:
            msg = res.get('message', '') if isinstance(res, dict) else str(res)
            raise Exception('keine Antwort vom LLM ' + str(self.llm) + (': ' + str(msg) if msg else ''))
        return clean_response(res['response'])

    @op("Wendet eine Operation (title oder Index) auf den Text an",
        result={'success': 'bool', 'response': 'str', 'value': 'str', 'operation': 'str', 'diff_html': 'str'})
    def apply(self, text: str, operation: str):
        try:
            o, prompt = self.prepare(text, operation)
            response = self.ask_llm(prompt)
        except Exception as e:
            return self.fail(str(e), response='')
        return self.success('ok', response=response, value=response, operation=o['title'], status='done',
                            diff_html=diff_html(text, response))


class TextResultTable(NwebTable):
    """
      Ergebnisse von LlmQueuedOperations (llm_text_results)

      status: queued (wartet in der LlmQueue), done, error
      parent: guid des Ergebnisses, auf dessen Text die Operation angewendet wurde (leer: Eingabe)
    """

    TABLE = 'llm_text_results'
    SCHEMA = {
        'guid': 'varchar(64)',
        'owner': 'varchar(255) DEFAULT NULL',
        'parent': 'varchar(64) DEFAULT NULL',
        'operation': 'varchar(255) DEFAULT NULL',
        'source_text': 'text',
        'prompt_guid': 'varchar(64) DEFAULT NULL',
        'status': 'varchar(32) DEFAULT NULL',
        'response': 'text',
        'message': 'text',
        'created': 'REAL DEFAULT NULL',
        'done': 'REAL DEFAULT NULL',
    }


class LlmQueuedOperations(TextOperationsBase):
    """
      Wie LlmTextOperations, die Prompts laufen aber über eine LlmQueue (queue_type). Eingaben und Ergebnisse
      werden in llm_text_results (nweb-Persistence) gespeichert, die Queue meldet die Antwort per on_done
      an op store_result zurück.

        {"type": "llmqueuedops1", "op": "apply", "text": "...", "operation": "Umgangssprachlich"}
        {"type": "llmqueuedops1", "op": "results"}

      ops_key: Einstellungen aus args[ops_key] statt args[type], z.B. die eines LlmTextOperations.
    """

    QUEUED = True

    def __init__(self, type='llmqueuedops', queue_type='llm_queue', ops_key=None, llm='lmstudio',
                 highlight_diff=False, tabs_from=7, args: u.Args = None):
        """
        :param queue_type: type des LlmQueue-Runners
        :param ops_key: Schlüssel der Einstellungen in args, Standard: type
        :param llm: type des LLM-Runners (args[ops_key].llm hat Vorrang)
        """
        self.queue_type = queue_type
        self.table = None
        self.table_lock = threading.Lock()
        super().__init__(type, llm, ops_key, highlight_diff, tabs_from, args=args)
        self.define_vars('queue_type')

    def results_table(self) -> TextResultTable:
        with self.table_lock:
            if self.table is None:
                try:
                    self.table = TextResultTable(nweb_store_of(self))
                except Exception as e:
                    self.error(TextResultTable.TABLE + " nicht verfügbar: " + str(e))
                    self.table = TextResultTable(None)
            return self.table

    @op("Stellt eine Operation (title oder Index) auf den Text in die LlmQueue. parent: guid des Ergebnisses, "
        "auf dessen Text sie angewendet wird", result={'success': 'bool', 'guid': 'str', 'status': 'str'})
    def apply(self, text: str, operation: str, parent: str = ''):
        try:
            o, prompt = self.prepare(text, operation)
        except Exception as e:
            return self.fail(str(e), response='')
        table = self.results_table()
        guid = u.guid()
        table.insert({'guid': guid, 'owner': self.type, 'parent': parent or None, 'operation': o['title'],
                      'source_text': text, 'status': 'queued', 'created': time.time()})
        on_done = {'type': self.type, 'op': 'store_result', 'guid': guid, 'response': '#response'}
        try:
            res = self.run_job({'type': self.queue_type, 'op': 'prompt', 'llm': self.llm, 'prompt': prompt,
                                'on_done': on_done, 'tags': [self.type]})
            if not isinstance(res, dict) or res.get('success') is False or not res.get('guid'):
                raise Exception(str(res.get('message') if isinstance(res, dict) else res))
        except Exception as e:
            table.update(guid, status='error', done=time.time(), message='LlmQueue: ' + str(e))
            return self.fail('LlmQueue: ' + str(e), guid=guid, status='error')
        table.update(guid, prompt_guid=res['guid'])
        return self.success('queued', guid=guid, status='queued', operation=o['title'])

    @op("Ziel von on_done der LlmQueue: Antwort speichern", result={'success': 'bool'})
    def store_result(self, guid: str, response: str):
        table = self.results_table()
        if table.get(guid) is None:
            return self.fail('unbekannte guid: ' + str(guid))
        table.update(guid, status='done', done=time.time(), response=clean_response(response), message='ok')
        return self.success('ok', guid=guid)

    def sync_errors(self, rows: list):
        """ Prompts, die in der Queue fehlgeschlagen oder verschwunden sind, als error markieren """
        for row in rows:
            if row.get('status') != 'queued' or not row.get('prompt_guid'):
                continue
            try:
                res = self.run_job({'type': self.queue_type, 'op': 'get', 'guid': row['prompt_guid']})
            except Exception:
                continue
            prompt = res.get('prompt') if isinstance(res, dict) else None
            if prompt is None and isinstance(res, dict) and res.get('success') is False:
                msg = 'Prompt nicht mehr in der Queue'
            elif isinstance(prompt, dict) and prompt.get('status') == 'error':
                msg = str(prompt.get('message') or 'Fehler')
            else:
                continue
            self.results_table().update(row['guid'], status='error', done=time.time(), message=msg)
            row.update(status='error', message=msg)

    def result_view(self, row: dict) -> dict:
        res = {k: row.get(k) for k in ('guid', 'parent', 'operation', 'status', 'response', 'message', 'created')}
        if row.get('status') == 'done':
            res['diff_html'] = diff_html(row.get('source_text') or '', row.get('response') or '')
        return res

    @op("Ergebnisse dieses Runners (neueste zuerst), guids: Komma-getrennt, nur diese",
        result={'success': 'bool', 'results': 'list'})
    def results(self, limit: int = 50, guids: str = ''):
        table = self.results_table()
        if guids:
            rows = [x for x in (table.get(g.strip()) for g in str(guids).split(',') if g.strip()) if x]
        else:
            rows = table.find({'owner': self.type}, limit=int(limit or 0))
        self.sync_errors(rows)
        return self.success('ok', results=[self.result_view(x) for x in rows])

    @op("Ergebnis löschen", result={'success': 'bool'})
    def delete(self, guid: str):
        self.results_table().delete(guid)
        return self.success('gelöscht')

    def part_settings_extra(self, p: b.Page):
        table = self.results_table()
        p.prop("Queue", esc(self.queue_type))
        p.prop("Gespeichert", f'ja ({TextResultTable.TABLE})' if table.persistent else
               'nein, keine nweb-Persistence, nur bis zum Neustart')


TABS_TPL_ID = 'lto_tpl'

CONFIG_REF = """{key}:
  llm: {llm}                   # optional, type des LLM-Runners (Standard: Parameter llm)
  highlight_diff: {highlight_diff}         # optional, Änderungen zum Original standardmäßig hervorheben
  tabs_from: {tabs_from}                  # optional, ab so vielen Operationen Buttons in Reitern nach tags
  post_prompt: Antworte nur mit dem Text, kein ok gerne, hier der überarbeitete Text.   # optional, nach dem Text
  operations:                    # Liste, alternativ Dict {{Titel: Prompt}}
    - title: Umgangssprachlich   # Button-Beschriftung (ohne: Anfang des Prompts)
      prompt: Formuliere den Text umgangssprachlich
      tags: [Stil]               # optional, Reiter (ohne tags: Sonstige)
    - title: Kürzen
      prompt: Kürze den Text auf das Wesentliche
      tags: [Länge]
"""

CSS = """
.lto textarea { width: 100%; box-sizing: border-box; }
.lto-block { border: 1px solid #ccc; border-radius: 6px; padding: 8px; margin: 8px 0; }
.lto-meta { font-size: 0.85em; color: #666; margin-bottom: 4px; }
.lto-text { white-space: pre-wrap; margin: 6px 0; }
.lto-text ins { background: #d4f8d4; text-decoration: none; }
.lto-text del { background: #f8d4d4; color: #888; }
.lto-ops button.lto-op, .lto-tools > button { margin: 4px 4px 0 0; }
.lto-ops .page_tabs { margin-top: 4px; }
.lto-error { color: #b00; }
.lto-wait { color: #888; font-style: italic; }
#lto-results .lto-block { position: relative; }
#lto-results .lto-meta { padding-right: 32px; }
.lto-copy { position: absolute; top: 6px; right: 6px; font-size: 1.1em; }
.lto-foot { display: flex; justify-content: space-between; align-items: center; margin-top: 6px; }
.lto-exec { font-size: 0.8em; color: #888; }
.lto-sig { border-top: 1px solid #eee; padding: 6px 0; }
.lto-sig .lto-meta { margin: 2px 0; }
.lto-sig input, .lto-sig select { margin: 2px 6px 2px 0; }
#lto-exec-filter { width: 100%; box-sizing: border-box; margin-top: 6px; }
"""

EXEC_JS = r"""
const $ = (id) => document.getElementById(id);
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
function post(data) {
  const body = new URLSearchParams();
  for (const [k, v] of Object.entries(data)) body.append(k, v);
  return fetch(location.protocol + '//' + location.host + '/', { method: 'POST', body: body }).then((r) => r.json());
}
const textArea = $('lto-exec-text');
textArea.value = localStorage.getItem('lto_exec_text') || '';
textArea.oninput = () => localStorage.setItem('lto_exec_text', textArea.value);
function showResult(sig, res) {
  const out = $('lto-exec-result');
  out.innerHTML = '';
  const block = el('div', 'lto-block');
  block.appendChild(el('div', 'lto-meta', sig.runner + ' · ' + sig.label));
  const main = res && ['response', 'value', 'text', 'result'].map((k) => res[k]).find((v) => typeof v === 'string');
  if (res && res.success === false) block.appendChild(el('div', 'lto-text lto-error', res.message || 'Fehler'));
  else if (main) block.appendChild(el('div', 'lto-text', main));
  const pre = el('pre', '', JSON.stringify(res, null, 2));
  block.appendChild(pre);
  out.appendChild(block);
  out.scrollIntoView({ behavior: 'smooth' });
}
function row(sig) {
  const r = el('div', 'lto-sig');
  r.dataset.search = (sig.runner + ' ' + sig.label + ' ' + sig.description).toLowerCase();
  const head = el('div');
  head.appendChild(el('b', '', sig.label));
  head.appendChild(document.createTextNode(' · ' + sig.runner));
  r.appendChild(head);
  if (sig.description) r.appendChild(el('div', 'lto-meta', sig.description));
  const form = el('div');
  let target = sig.text_param;
  if (sig.text_params.length > 1) {
    const sel = el('select');
    sel.title = 'Parameter für den Text';
    sig.text_params.forEach((n) => { const o = el('option', '', 'Text → ' + n); o.value = n; sel.appendChild(o); });
    sel.value = target;
    sel.onchange = () => { target = sel.value; inputs(); };
    form.appendChild(sel);
  }
  const fields = el('span');
  form.appendChild(fields);
  const values = {};
  function inputs() {
    fields.innerHTML = '';
    sig.free.filter((x) => x.name !== target).forEach((x) => {
      const i = el('input');
      i.placeholder = x.name + ': ' + x.type;
      i.value = values[x.name] || '';
      i.oninput = () => values[x.name] = i.value;
      fields.appendChild(i);
    });
  }
  inputs();
  const btn = el('button', '', 'Ausführen');
  btn.type = 'button';
  btn.onclick = () => {
    const data = Object.assign({ type: sig.runner }, sig.fixed);
    for (const x of sig.free) if (x.name !== target && values[x.name]) data[x.name] = values[x.name];
    data[target] = textArea.value;
    btn.disabled = true;
    post(data).then((res) => showResult(sig, res))
      .catch((e) => showResult(sig, { success: false, message: String(e) }))
      .finally(() => btn.disabled = false);
  };
  form.appendChild(btn);
  r.appendChild(form);
  return r;
}
const list = $('lto-sigs');
LTX.sigs.forEach((sig) => list.appendChild(row(sig)));
if (!LTX.sigs.length) list.appendChild(el('div', 'lto-meta', 'Keine passenden Signaturen gefunden.'));
$('lto-exec-filter').oninput = (e) => {
  const q = e.target.value.toLowerCase();
  list.querySelectorAll('.lto-sig').forEach((r) => r.style.display = r.dataset.search.includes(q) ? '' : 'none');
};
"""

JS = r"""
const $ = (id) => document.getElementById(id);
const blocks = {};
let timer = null;
function schedule() { if (!timer) timer = setTimeout(() => { timer = null; refresh(); }, 3000); }
function post(data) {
  const body = new URLSearchParams({ type: LTO.type });
  for (const [k, v] of Object.entries(data)) body.append(k, v);
  return fetch(location.protocol + '//' + location.host + '/', { method: 'POST', body: body }).then((r) => r.json());
}
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
let seq = 0;
function opButtons(container, getText, parent) {
  container.innerHTML = '';
  const frag = $('lto-ops-tpl').content.cloneNode(true);
  const uid = 'lto_t' + (++seq);
  const rename = (v) => v.startsWith(LTO.tabs_id) ? uid + v.slice(LTO.tabs_id.length) : v;
  frag.querySelectorAll('style').forEach((s) => s.remove());
  frag.querySelectorAll('[id]').forEach((e) => e.id = rename(e.id));
  frag.querySelectorAll('[data-panel]').forEach((e) => e.dataset.panel = rename(e.dataset.panel));
  frag.querySelectorAll('.page_tabs').forEach((t) => t.querySelectorAll(':scope > .page_tab_panel')
    .forEach((d, i) => d.style.display = i ? 'none' : 'block'));
  frag.querySelectorAll('button.lto-op').forEach((btn) => btn.onclick = () => run(btn.dataset.op, getText(), btn, parent));
  container.appendChild(frag);
}
function copy(text, btn) {
  const done = () => { btn.textContent = '✓'; setTimeout(() => btn.textContent = '', 1200); };
  if (navigator.clipboard && window.isSecureContext) { navigator.clipboard.writeText(text).then(done); return; }
  const t = el('textarea'); t.value = text; document.body.appendChild(t); t.select();
  document.execCommand('copy'); t.remove(); done();
}
function fill(block, item) {
  block.innerHTML = '';
  block.appendChild(el('div', 'lto-meta', item.operation || ''));
  if (item.status === 'queued') { block.appendChild(el('div', 'lto-wait', 'wartet in der Queue …')); return; }
  if (item.status === 'error') { block.appendChild(el('div', 'lto-text lto-error', item.message || 'Fehler')); }
  else {
    const text = item.response || '';
    const view = el('div', 'lto-text');
    if ($('lto-diff').checked && item.diff_html) view.innerHTML = item.diff_html; else view.textContent = text;
    block.appendChild(view);
    const cp = el('button', 'lto-copy nx-copy nx-copy-only');
    cp.type = 'button'; cp.title = 'Kopieren';
    cp.onclick = () => copy(text, cp);
    block.appendChild(cp);
    const tools = el('div', 'lto-tools');
    const ops = el('div', 'lto-ops');
    opButtons(ops, () => text, item.guid || '');
    tools.appendChild(ops);
    block.appendChild(tools);
  }
  const foot = el('div', 'lto-foot');
  if (item.status !== 'error') {
    const ex = el('a', 'lto-exec', 'exec');
    ex.href = LTO.exec_url; ex.target = '_blank'; ex.title = 'Text mit einer Signatur ausführen';
    ex.onclick = () => localStorage.setItem('lto_exec_text', item.response || '');
    foot.appendChild(ex);
  }
  if (LTO.queued && item.guid) {
    const del = el('button', '', 'Löschen');
    del.onclick = () => post({ op: 'delete', guid: item.guid }).then(() => { block.remove(); delete blocks[item.guid]; });
    foot.appendChild(del);
  }
  if (foot.childNodes.length) block.appendChild(foot);
}
function show(item, append) {
  let block = item.guid ? blocks[item.guid] : null;
  if (!block) {
    block = el('div', 'lto-block');
    if (item.guid) blocks[item.guid] = block;
    if (append) $('lto-results').appendChild(block); else $('lto-results').prepend(block);
  }
  block.item = item;
  fill(block, item);
}
function refresh() {
  post({ op: 'results' }).then((res) => {
    (res.results || []).forEach((item) => show(item, !blocks[item.guid]));
    if ((res.results || []).some((x) => x.status === 'queued')) schedule();
  });
}
function run(title, text, btn, parent) {
  if (!text.trim()) return;
  btn.disabled = true;
  const label = btn.textContent; btn.textContent = label + ' …';
  post({ op: 'apply', operation: title, text: text, parent: parent || '' })
    .then((res) => {
      if (res.success === false) show({ operation: title, status: 'error', message: res.message || 'Fehler' });
      else if (LTO.queued) { show({ guid: res.guid, operation: title, status: 'queued' }); schedule(); }
      else show(res);
    })
    .catch((e) => show({ operation: title, status: 'error', message: String(e) }))
    .finally(() => { btn.disabled = false; btn.textContent = label; });
}
$('lto-paste').onclick = () => {
  const t = $('lto-text'), btn = $('lto-paste');
  const hint = (msg) => { btn.textContent = msg; setTimeout(() => btn.textContent = 'Einfügen', 2000); };
  if (!navigator.clipboard || !navigator.clipboard.readText || !window.isSecureContext) {
    t.focus(); t.select(); hint('Strg+V drücken'); return;
  }
  navigator.clipboard.readText()
    .then((text) => { t.value = text; t.focus(); hint('Eingefügt'); })
    .catch(() => { t.focus(); t.select(); hint('Strg+V drücken'); });
};
$('lto-diff').onchange =() => document.querySelectorAll('#lto-results .lto-block').forEach((b) => b.item && fill(b, b.item));
opButtons(document.querySelector('#lto-input .lto-ops'), () => $('lto-text').value, '');
if (LTO.queued) refresh();
"""
