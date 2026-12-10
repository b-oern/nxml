"""
Unittests fuer nxml.llm.text (LlmTextOperations, LlmQueuedOperations)

    python -m unittest tests.test_llm_text
"""
import time
import unittest

from nwebclient import base as b
from nwebclient import runner as r
from nwebclient import util as u

from nxml.llm import LlmQueue
from nxml.llm.text import (LlmTextOperations, LlmQueuedOperations, parse_operations, build_prompt, diff_html,
                           group_operations)
from tests.test_order_extract import SqliteNweb, create_root

CFG = {'llmtextops1': {
    'post_prompt': 'Antworte nur mit dem Text.',
    'operations': [{'title': 'Umgangssprachlich', 'prompt': 'Formuliere den Text umgangssprachlich'}]}}


def make_args(cfg):
    args = u.Args([])
    args.cfg = cfg
    return args


class FakeLLM(r.BaseJobExecutor):
    def __init__(self, fail=False):
        super().__init__('fakellm')
        self.prompts = []
        self.fail_ = fail

    def execute(self, data):
        if 'prompt' not in data:
            return super().execute(data)
        self.prompts.append(data['prompt'])
        if self.fail_:
            return self.fail('kaputt')
        return self.success('ok', response="[THINK]x[/THINK] Na, wie geht's?")


class HelperTest(unittest.TestCase):

    def test_parse_operations(self):
        self.assertEqual(parse_operations({'A': 'pa'}), [{'title': 'A', 'prompt': 'pa', 'tags': []}])
        self.assertEqual(parse_operations([{'title': 'B', 'prompt': 'pb', 'tags': ['Stil', 'XY']}, {'title': 'leer'}]),
                         [{'title': 'B', 'prompt': 'pb', 'tags': ['Stil', 'XY']}])
        self.assertEqual(parse_operations([{'prompt': 'p', 'tags': 'a, b'}])[0]['tags'], ['a', 'b'])

    def test_group_operations(self):
        ops = parse_operations([{'title': 'A', 'prompt': 'p', 'tags': ['Stil', 'XY']}, {'title': 'B', 'prompt': 'p'},
                                {'title': 'C', 'prompt': 'p', 'tags': ['XY']}])
        groups = group_operations(ops)
        self.assertEqual(list(groups), ['Stil', 'XY', 'Sonstige'])
        self.assertEqual([o['title'] for o in groups['XY']], ['A', 'C'])
        self.assertEqual(parse_operations(None), [])

    def test_build_prompt(self):
        self.assertEqual(build_prompt('P', ' T ', 'Post'), 'P\n\nText:\nT\n\nPost')

    def test_diff_html(self):
        self.assertEqual(diff_html('Guten Tag Herr <X>', 'Hallo Herr <X>'),
                         '<del>Guten Tag</del><ins>Hallo</ins> Herr &lt;X&gt;')
        self.assertEqual(diff_html('a b', 'a b'), 'a b')


class TextOperationsTest(unittest.TestCase):

    def test_reads_args_of_type(self):
        ops = LlmTextOperations('llmtextops1', 'fakellm', args=make_args(CFG))
        self.assertEqual(ops.post_prompt, 'Antworte nur mit dem Text.')
        self.assertEqual(ops.operations[0]['title'], 'Umgangssprachlich')
        self.assertEqual(ops.llm, 'fakellm')
        ops.reload(make_args({'llmtextops1': {'llm': 'other', 'highlight_diff': 'ja', 'operations': {'X': 'px'}}}))
        self.assertEqual(ops.llm, 'other')
        self.assertTrue(ops.highlight_diff)
        self.assertEqual(ops.operations, [{'title': 'X', 'prompt': 'px', 'tags': []}])

    def test_apply(self):
        llm = FakeLLM()
        ops = LlmTextOperations('llmtextops1', 'fakellm', args=make_args(CFG))
        root = create_root(None, llm, ops)
        res = root.execute({'type': 'llmtextops1', 'op': 'apply', 'text': 'Guten Tag', 'operation': 'Umgangssprachlich'})
        self.assertTrue(res['success'], res)
        self.assertEqual(res['response'], "Na, wie geht's?")
        self.assertIn('<ins>', res['diff_html'])
        self.assertIn('Guten Tag', llm.prompts[0])
        self.assertTrue(llm.prompts[0].endswith('Antworte nur mit dem Text.'))
        self.assertFalse(ops.apply('Text', 'gibtsnicht')['success'])

    def test_pages(self):
        ops = LlmTextOperations('llmtextops1', 'fakellm', args=make_args(CFG))
        p = b.Page(owner=ops)
        ops.part_index(p)
        self.assertIn('Umgangssprachlich', str(p))
        self.assertNotIn('data-panel=', str(p))

    def test_tabs_from_7(self):
        operations = [{'title': f'Op{i}', 'prompt': f'p{i}', 'tags': ['Stil' if i % 2 else 'Kategorie XY']}
                      for i in range(7)]
        ops = LlmTextOperations('x', 'fakellm', args=make_args({'x': {'operations': operations[:6]}}))
        p = b.Page(owner=ops)
        ops.part_op_buttons(p)
        self.assertNotIn('data-panel=', str(p))
        ops.reload(make_args({'x': {'operations': operations}}))
        p = b.Page(owner=ops)
        ops.part_op_buttons(p)
        html = str(p)
        self.assertIn('data-panel=', html)
        self.assertIn('Kategorie XY (4)', html)
        self.assertIn('Stil (3)', html)
        self.assertEqual(html.count('class="lto-op"'), 7)


class QueuedOperationsTest(unittest.TestCase):

    def setUp(self):
        self.nw = SqliteNweb()
        self.llm = FakeLLM()
        self.queue = LlmQueue(interval=0.05)
        # Einstellungen eines anderen Runners über ops_key
        self.ops = LlmQueuedOperations('queuedops', 'llm_queue', ops_key='llmtextops1', llm='fakellm',
                                       args=make_args(CFG))
        self.root = create_root(self.nw, self.llm, self.queue, self.ops)

    def wait_done(self, guid, timeout=5):
        end = time.time() + timeout
        while time.time() < end:
            row = self.ops.results(guids=guid)['results'][0]
            if row['status'] != 'queued':
                return row
            time.sleep(0.05)
        self.fail('Timeout')

    def test_flow(self):
        self.assertEqual(self.ops.operations[0]['title'], 'Umgangssprachlich')
        res = self.root.execute({'type': 'queuedops', 'op': 'apply', 'text': 'Guten Tag',
                                 'operation': 'Umgangssprachlich'})
        self.assertTrue(res['success'], res)
        self.assertEqual(res['status'], 'queued')
        row = self.wait_done(res['guid'])
        self.assertEqual((row['status'], row['response']), ('done', "Na, wie geht's?"))
        self.assertIn('<del>Guten</del><ins>Na,</ins>', row['diff_html'])
        # Folge-Operation auf dem Ergebnis
        res2 = self.ops.apply(row['response'], 'Umgangssprachlich', parent=res['guid'])
        self.assertEqual(self.wait_done(res2['guid'])['parent'], res['guid'])
        self.assertEqual([x['guid'] for x in self.ops.results()['results']], [res2['guid'], res['guid']])
        # in der nweb-Persistence gespeichert
        self.assertEqual(self.nw.select('SELECT COUNT(*) FROM llm_text_results')[0][0], 2)
        self.ops.delete(res2['guid'])
        self.assertEqual(len(self.ops.results()['results']), 1)
        p = b.Page(owner=self.ops)
        self.ops.part_settings_extra(p)
        self.assertIn('llm_text_results', str(p))

    def test_llm_error(self):
        self.llm.fail_ = True
        res = self.ops.apply('Guten Tag', 'Umgangssprachlich')
        row = self.wait_done(res['guid'])
        self.assertEqual(row['status'], 'error')
        self.assertIn('LLM', row['message'])


if __name__ == '__main__':
    unittest.main()
