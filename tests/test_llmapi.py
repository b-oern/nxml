"""
Unittests fuer nxml.llm:LlmApi (OpenAI-kompatible API, OpenRouter) mit gemocktem HTTP

    python -m unittest tests.test_llmapi
"""
import json
import sys
import types
import unittest
from unittest import mock

from nwebclient import runner as r

try:
    import nxml.nlp  # noqa: F401
except ImportError:
    # nltk & Co. fehlen: nxml.llm braucht nxml.nlp nur für TransformText
    stub = types.ModuleType('nxml.nlp')
    stub.TextExecutor = r.BaseJobExecutor
    sys.modules['nxml.nlp'] = stub

from nwebclient import dev as d  # noqa: E402
from nxml.llm import LlmApi, OpenAiLLM, LlmApiError  # noqa: E402


class Resp:

    def __init__(self, data=None, status=200, headers=None, content=b''):
        self.data, self.status_code, self.headers, self.content = data, status, headers or {}, content
        self.text = json.dumps(data) if data is not None else ''

    def json(self):
        if self.data is None:
            raise ValueError('no json')
        return self.data


def chat_resp(content='Hallo', tool_calls=None, usage=None, **extra):
    message = {'role': 'assistant', 'content': content}
    if tool_calls:
        message['tool_calls'] = tool_calls
    return Resp({'id': 'gen-1', 'model': 'm', 'choices': [{'message': message,
                                                          'finish_reason': 'tool_calls' if tool_calls else 'stop'}],
                 'usage': usage or {'prompt_tokens': 3, 'completion_tokens': 2, 'total_tokens': 5}, **extra})


class FakeHttp:
    """ requests.request-Ersatz: liefert nacheinander die Antworten, merkt sich die Aufrufe """

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, method, url, headers=None, json=None, data=None, files=None, timeout=None):
        self.calls.append({'method': method, 'url': url, 'headers': headers, 'json': json, 'data': data,
                           'files': files})
        return self.responses.pop(0)


class Tools(r.BaseJobExecutor):

    def __init__(self):
        super().__init__('calc')
        self.define_sig(d.PStr('op', 'add'), d.Param('a', 'int'), d.Param('b', 'int')).set_description('Addiert a und b')

    def execute_add(self, data):
        return {'success': True, 'sum': int(data['a']) + int(data['b'])}


class Dispatcher:

    def __init__(self, *runners):
        self.runners = {x.type: x for x in runners}

    def loaded(self):
        return list(self.runners.values())

    def execute(self, job):
        return self.runners[job['type']].execute(job)


class LlmApiTest(unittest.TestCase):

    def make(self, *responses, **kwargs):
        self.http = FakeHttp(*responses)
        patcher = mock.patch('nxml.llm.requests.request', self.http)
        patcher.start()
        self.addCleanup(patcher.stop)
        sleep = mock.patch('nxml.llm.time.sleep')
        sleep.start()
        self.addCleanup(sleep.stop)
        return LlmApi(**{'key': 'sk-test', 'model': 'm', 'args': mock.Mock(get=lambda k, dflt=None: dflt),
                         **kwargs})

    def test_init_type_model_key_url(self):
        x = self.make(type='gpt', model='gpt-4o', key='k1', url='http://host:8000/v1/')
        self.assertEqual((x.type, x.model, x.key, x.url), ('gpt', 'gpt-4o', 'k1', 'http://host:8000/v1'))
        self.assertEqual(x.provider, 'custom')
        x = self.make(provider='openrouter')
        self.assertEqual(x.url, 'https://openrouter.ai/api/v1')
        self.assertTrue(x.is_openrouter)
        self.assertEqual(self.make().url, 'https://api.openai.com/v1')

    def test_prompt_headers_openrouter(self):
        x = self.make(chat_resp('Hi', usage={'prompt_tokens': 3, 'completion_tokens': 2, 'cost': 0.001}),
                      provider='openrouter')
        res = x.execute({'prompt': 'Hallo'})
        self.assertTrue(res['success'], res)
        self.assertEqual(res['response'], 'Hi')
        self.assertAlmostEqual(res['cost'], 0.001)
        call = self.http.calls[0]
        self.assertEqual(call['url'], 'https://openrouter.ai/api/v1/chat/completions')
        self.assertEqual(call['headers']['Authorization'], 'Bearer sk-test')
        self.assertEqual(call['headers']['X-Title'], 'nxml')
        self.assertEqual(call['json']['usage'], {'include': True})
        self.assertEqual(call['json']['messages'], [{'role': 'user', 'content': 'Hallo'}])
        self.assertEqual((x.prompt_tokens, x.completion_tokens), (3, 2))

    def test_chat_options(self):
        x = self.make(chat_resp('{"a": 1}'), provider='openrouter')
        res = x.execute({'op': 'chat', 'messages': json.dumps([{'role': 'user', 'content': 'x'}]), 'system': 'sys',
                         'temperature': '0.2', 'max_tokens': '50', 'response_format': 'json', 'reasoning': 'high',
                         'image': 'QUJD', 'models': '["a/b", "c/d"]', 'seed': '7', 'stop': 'END'})
        self.assertTrue(res['success'], res)
        self.assertEqual(res['json'], {'a': 1})
        p = self.http.calls[0]['json']
        self.assertEqual(p['messages'][0], {'role': 'system', 'content': 'sys'})
        self.assertEqual(p['messages'][1]['content'][1]['image_url']['url'], 'data:image/jpeg;base64,QUJD')
        self.assertEqual((p['temperature'], p['max_tokens'], p['seed'], p['stop']), (0.2, 50, 7, ['END']))
        self.assertEqual(p['response_format'], {'type': 'json_object'})
        self.assertEqual(p['reasoning'], {'effort': 'high'})
        self.assertEqual(p['models'], ['a/b', 'c/d'])

    def test_json_schema_and_openai_reasoning(self):
        x = self.make(chat_resp('```json\n{"n": 2}\n```'))
        res = x.execute({'op': 'chat', 'prompt': 'x', 'reasoning': 'low',
                         'response_format': {'type': 'object', 'properties': {'n': {'type': 'integer'}}}})
        self.assertEqual(res['json'], {'n': 2})
        p = self.http.calls[0]['json']
        self.assertEqual(p['response_format']['type'], 'json_schema')
        self.assertEqual(p['reasoning_effort'], 'low')
        self.assertNotIn('usage', p)

    def test_think_tags(self):
        x = self.make(chat_resp('<think>hmm</think>Antwort'))
        res = x.execute({'op': 'chat', 'prompt': 'x'})
        self.assertEqual((res['response'], res['reasoning']), ('Antwort', 'hmm'))

    def test_retry_after_429(self):
        x = self.make(Resp({'error': {'message': 'rate'}}, 429, {'Retry-After': '1'}), chat_resp('ok'))
        self.assertEqual(x.execute({'prompt': 'x'})['response'], 'ok')
        self.assertEqual(len(self.http.calls), 2)

    def test_error_message(self):
        x = self.make(Resp({'error': {'message': 'Invalid key'}}, 401))
        res = x.execute({'prompt': 'x'})
        self.assertFalse(res['success'])
        self.assertIn('Invalid key', res['message'])
        self.assertEqual(x.errors, 1)

    def test_error_with_status_200(self):
        x = self.make(Resp({'error': {'message': 'Provider down', 'code': 502}}), provider='openrouter')
        self.assertIn('Provider down', x.execute({'prompt': 'x'})['message'])

    def test_tool_calls_returned(self):
        call = {'id': 'c1', 'type': 'function', 'function': {'name': 'f', 'arguments': '{}'}}
        x = self.make(chat_resp('', [call]))
        res = x.execute({'op': 'chat', 'prompt': 'x', 'tools': [{'type': 'function', 'function': {'name': 'f'}}]})
        self.assertEqual(res['tool_calls'], [call])

    def test_tool_runners(self):
        call = {'id': 'c1', 'type': 'function', 'function': {'name': 'calc__add', 'arguments': '{"a": 2, "b": 3}'}}
        x = self.make(chat_resp('', [call]), chat_resp('Summe ist 5'))
        dispatcher = Dispatcher(Tools(), x)
        x.getRoot = lambda: dispatcher
        res = x.execute({'op': 'chat', 'prompt': '2+3?', 'tool_runners': '["calc"]'})
        self.assertTrue(res['success'], res)
        self.assertEqual(res['response'], 'Summe ist 5')
        self.assertEqual(res['tool_results'][0]['result']['sum'], 5)
        tool = self.http.calls[0]['json']['tools'][0]['function']
        self.assertEqual(tool['name'], 'calc__add')
        self.assertEqual(tool['parameters']['properties']['a'], {'type': 'integer'})
        self.assertEqual(sorted(tool['parameters']['required']), ['a', 'b'])
        second = self.http.calls[1]['json']['messages']
        self.assertEqual(second[-1]['role'], 'tool')
        self.assertEqual(json.loads(second[-1]['content'])['sum'], 5)
        self.assertEqual(res['usage']['total_tokens'], 10)

    def test_embed(self):
        x = self.make(Resp({'data': [{'index': 1, 'embedding': [0, 1]}, {'index': 0, 'embedding': [1, 0]}]}))
        res = x.execute({'op': 'embed', 'input': ['a', 'b'], 'input_type': 'passage'})
        self.assertEqual(res['embeddings'], [[1, 0], [0, 1]])
        self.assertEqual(res['dims'], 2)
        self.assertEqual(self.http.calls[0]['json']['model'], 'text-embedding-3-small')

    def test_models_openrouter(self):
        x = self.make(Resp({'data': [{'id': 'a/b:free', 'name': 'B', 'context_length': 8000,
                                      'pricing': {'prompt': '0', 'completion': '0'},
                                      'architecture': {'input_modalities': ['text', 'image']},
                                      'supported_parameters': ['tools']},
                                     {'id': 'x/y', 'pricing': {'prompt': '0.000001', 'completion': '0.000002'}}]}),
                      Resp({'data': [{'id': 'e/emb'}]}), provider='openrouter')
        res = x.execute({'op': 'models', 'kind': 'llm'})
        self.assertEqual([m['id'] for m in res['models']], ['a/b:free', 'x/y'])
        a, b = res['models']
        self.assertTrue(a['vision'] and a['tool_use'] and a['free'])
        self.assertEqual((b['prompt_price'], b['completion_price']), (1.0, 2.0))
        self.assertEqual([m['id'] for m in x.execute({'op': 'models', 'kind': 'embedding'})['models']], ['e/emb'])
        self.assertEqual(len(self.http.calls), 2)  # gecacht

    def test_status_hides_key(self):
        x = self.make(Resp({'data': []}), Resp({'data': {'label': 'L', 'usage': 1.5}}), provider='openrouter')
        res = x.execute({'op': 'status'})
        self.assertTrue(res['key_set'])
        self.assertNotIn('sk-test', json.dumps(res))
        self.assertEqual(res['key_info']['label'], 'L')

    def test_openrouter_only_ops(self):
        x = self.make()
        self.assertFalse(x.execute({'op': 'credits'})['success'])

    def test_speech_and_transcribe(self):
        x = self.make(Resp(None, 200, {'Content-Type': 'audio/mpeg'}, b'MP3'), Resp({'text': 'hallo'}))
        res = x.execute({'op': 'speech', 'input': 'Hallo'})
        self.assertEqual((res['audio'], res['mime']), ('TVAz', 'audio/mpeg'))
        res = x.execute({'op': 'transcribe', 'audio': 'TVAz', 'language': 'de'})
        self.assertEqual(res['text'], 'hallo')
        call = self.http.calls[1]
        self.assertEqual(call['files']['file'][1], b'MP3')
        self.assertEqual(call['data'], {'model': 'whisper-1', 'language': 'de'})
        self.assertNotIn('Content-Type', call['headers'])

    def test_openai_llm_compat(self):
        args = {'OPENAI_KEY': 'k', 'OPENAI_MODEL': 'gpt-4o-mini', 'OPENAI_BASEURL': 'https://openrouter.ai/api/v1'}
        self.http = FakeHttp(chat_resp('ok'))
        with mock.patch('nxml.llm.requests.request', self.http):
            x = OpenAiLLM(args=mock.Mock(get=lambda k, dflt=None: args.get(k, dflt)))
            self.assertEqual(x.type, 'gptllm')
            self.assertEqual(x.execute({'prompt': 'x'})['response'], 'ok')
        p = self.http.calls[0]
        self.assertEqual(p['json']['temperature'], 0)
        self.assertEqual(p['json']['model'], 'gpt-4o-mini')
        self.assertTrue(p['url'].startswith('https://openrouter.ai/'))

    def test_unknown_provider(self):
        with self.assertRaises(ValueError):
            LlmApi(provider='nope', args=mock.Mock(get=lambda k, dflt=None: dflt))


if __name__ == '__main__':
    unittest.main()
