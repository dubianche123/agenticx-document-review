"""Privacy and offline regressions using invented inputs only."""
import asyncio
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import app
import engine
import mzt_common
from cost import call_cost
from sample_data import RULES, REPORT_TEXT, scripts

ROOT = Path(__file__).resolve().parents[1]


class PublicReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.environ = patch.dict(os.environ, {
            'MZT_CONFIG_DIR': str(self.root / 'config'),
            'MZT_DATA_DIR': str(self.root / 'data'),
        })
        self.environ.start()
        for name in list(os.environ):
            if name.startswith('MZT_') and name not in ('MZT_CONFIG_DIR', 'MZT_DATA_DIR'):
                os.environ.pop(name)
        self.client = TestClient(app.app)
        self.mock = patch.object(app, 'MOCK', True)
        self.mock.start()

    def tearDown(self):
        self.mock.stop()
        self.client.close()
        self.environ.stop()
        self.temp.cleanup()

    def test_clean_home_has_no_key_or_endpoint(self):
        self.assertIsNone(mzt_common.read_key())
        self.assertEqual(mzt_common.resolve_endpoint(), ('', ''))
        self.assertEqual(mzt_common.resolve_stage('vision')['model'], '')

    def test_global_environment_inherited_by_stages(self):
        with patch.dict(os.environ, {'MZT_LLM_MODEL': 'synthetic-model',
                                    'MZT_LLM_BASE_URL': 'https://provider.example/v1'}):
            cfg = mzt_common.resolve_stage('main')
            self.assertEqual(cfg['model'], 'synthetic-model')
            self.assertEqual(cfg['base_url'], 'https://provider.example/v1')

    def test_settings_never_echo_global_or_stage_secrets(self):
        profile = {'key': 'synthetic-global-secret', 'stages': {
            'vision': {'key': 'synthetic-stage-secret',
                       'base_url': 'https://user:synthetic-password@provider.example/v1?token=synthetic-query'}}}
        mzt_common.write_private(mzt_common.config_path('.mzt_demo_profile.json'), json.dumps(profile))
        response = self.client.get('/api/settings')
        self.assertEqual(response.status_code, 200)
        for value in ('synthetic-global-secret', 'synthetic-stage-secret', 'synthetic-password', 'synthetic-query'):
            self.assertNotIn(value, response.text)

    def test_key_files_restrict_permissions_and_urls_reject_secrets(self):
        response = self.client.post('/api/settings', json={'key': 'synthetic-local-secret',
             'base_url': 'https://provider.example/v1', 'model': 'synthetic-model'})
        self.assertEqual(response.status_code, 200)
        for name in ('.mzt_demo_key', '.mzt_demo_profile.json'):
            self.assertEqual(mzt_common.config_path(name).stat().st_mode & 0o777, 0o600)
        self.assertNotIn('synthetic-local-secret', self.client.get('/api/settings').text)
        self.assertEqual(self.client.post('/api/settings', json={
             'base_url': 'https://provider.example/v1?key=synthetic'}).status_code, 422)

    def test_traversal_and_symlink_outside_data_rejected(self):
        root = mzt_common.data_dir()
        root.mkdir()
        sibling = self.root / 'data-other'
        sibling.mkdir()
        (sibling / 'test.pdf').write_bytes(b'synthetic')
        (root / 'link').symlink_to(sibling, target_is_directory=True)
        for path in ('../data-other/test.pdf', 'link/test.pdf'):
            # Test the actual resolver; mock audits intentionally do not open files.
            with self.assertRaises(app.HTTPException):
                app.resolve_workspace('pdf:' + path)
            with self.assertRaises(ValueError):
                mzt_common.contained_path(root, path)

    def test_mock_sse_respects_selected_rules_without_network(self):
        with patch.object(socket, 'create_connection', side_effect=AssertionError('Network forbidden')):
            response = self.client.post('/api/audit/run', json={'rule_ids': [RULES[0]['id']], 'mock': True})
        self.assertEqual(response.status_code, 200)
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
        items = [e for e in events if e['event'] == 'item_result']
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]['item_id'], RULES[0]['id'])
        self.assertFalse(items[0]['blocked'])
        self.assertEqual(items[0]['usage']['prompt_tokens'], 0)
        self.assertEqual(events[-1]['event'], 'eof')

    def test_custom_mock_rule_is_explicitly_blocked(self):
        rule = dict(RULES[0], id='custom')
        events = asyncio.run(self.collect(engine.audit_stream([rule], {'kind': 'demo'}, mock=True)))
        self.assertTrue(events[1]['blocked'])

    @staticmethod
    async def collect(stream):
        return [item async for item in stream]

    def test_missing_tool_evidence_and_bad_json_blocked(self):
        for output in ('not-json', '{}', '{"evidence":"synthetic"}'):
            self.assertTrue(engine.validate_item(output, [], require_tool=True, tool_name='check_test')['blocked'])

    def test_synthetic_quotes_and_arithmetic(self):
        for rule in RULES:
            output = json.loads(scripts()[rule['id']][-1]['final'])
            self.assertIn(output['evidence'].split('] ', 1)[1], REPORT_TEXT)
        self.assertAlmostEqual(call_cost(1000, 200, 0, 1, 2, .5), .0014)
        self.assertEqual(engine.check_evidence_count(3, 2, 2)['verdict'], '不合格')
        self.assertEqual(engine.check_evidence_count(3, 4, 2)['verdict'], '不合格')
        self.assertEqual(engine.check_evidence_count(3, 3, 2)['verdict'], '合格')

    def test_all_cli_mocks_work_without_data_credentials_or_network(self):
        for script in ('mztdemo.py', 'mztdemo_v2.py', 'mztdemo_v3_baseline.py'):
            bootstrap = '''import socket, runpy, sys
from pathlib import Path
import mzt_common
mzt_common.REPO_ROOT = Path(sys.argv[1])
def deny(*a, **kw):
    raise AssertionError("Network forbidden in offline mode")
socket.socket.connect = deny
socket.socket.connect_ex = deny
socket.create_connection = deny
script = sys.argv[2]
sys.argv = [script, "--mock"]
runpy.run_path(script, run_name="__main__")
'''
            result = subprocess.run([sys.executable, '-c', bootstrap, str(self.root), str(ROOT / script)],
                                    cwd=ROOT, text=True, capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)

    def test_all_tools_expose_non_empty_openai_schema(self):
        tools_expected = [
            (engine.SearchTextTool('abc'), {'keyword', 'window', 'max_hits'}, ['keyword']),
            (engine.NumericRangeTool({'id': 'r1', 'params': {'min': 1}}), {'value'}, ['value']),
            (engine.DateDeadlineTool({'id': 'r2', 'params': {}}), {'report_date', 'report_year'}, ['report_date', 'report_year']),
            (engine.FieldPresenceTool({'id': 'r3', 'params': {}}), {'field_value'}, ['field_value']),
            (engine.ListFilesTool([{'path': 'a.pdf', 'size_kb': 1}]), {'pattern'}, []),
            (engine.ReadPdfTextTool(self.root), {'path', 'keyword', 'window', 'max_chars'}, ['path']),
        ]
        for tool, expected_props, expected_req in tools_expected:
            schema = tool.to_openai_schema()
            params = schema['function']['parameters']
            self.assertEqual(set(params['properties'].keys()), expected_props, tool.name)
            self.assertEqual(params['required'], expected_req, tool.name)

    def test_local_endpoint_stage_config_and_key_policy(self):
        for local_url in ('http://127.0.0.1:8088/v1', 'http://localhost:8088/v1', 'http://192.168.1.5:8080/v1', 'http://100.96.152.22:8088/v1'):
            self.assertTrue(mzt_common.is_local_base_url(local_url), local_url)
        for remote_url in ('https://api.example.com/v1', 'https://dashscope.aliyuncs.com/compatible-mode/v1', ''):
            self.assertFalse(mzt_common.is_local_base_url(remote_url), remote_url)

        with patch.dict(os.environ, {
            'MZT_LLM_BASE_URL': 'http://127.0.0.1:8088/v1',
            'MZT_LLM_MODEL': 'local-model',
            'MZT_LLM_THINKING': 'on',
            'MZT_DECOMPOSE_THINKING': 'off',
            'MZT_LLM_MAX_TOKENS': '4096',
            'MZT_CONCURRENCY': '4',
        }):
            self.assertEqual(mzt_common.resolve_stage('main')['thinking'], True)
            self.assertEqual(mzt_common.resolve_stage('decompose')['thinking'], False)
            self.assertEqual(mzt_common.resolve_stage('main')['max_tokens'], 4096)
            self.assertEqual(mzt_common.resolve_concurrency(), 4)
            provider = engine.build_provider('main')
            self.assertEqual(provider.api_key, 'local')
            self.assertEqual(provider.extra_body, {'chat_template_kwargs': {'enable_thinking': True}})
            self.assertEqual(provider.default_max_tokens, 4096)

        with patch.dict(os.environ, {
            'MZT_LLM_BASE_URL': 'https://provider.example/v1',
            'MZT_LLM_MODEL': 'cloud-model',
        }):
            with self.assertRaises(SystemExit):
                engine.build_provider('main')

    def test_pdf_text_strips_nul_bytes(self):
        class _Page:
            def extract_text(self):
                return '第一页\x00内容'

        class _Reader:
            def __init__(self, _path):
                self.pages = [_Page()]

        with patch('pypdf.PdfReader', _Reader):
            self.assertEqual(mzt_common.pdf_text(self.root / 'fake.pdf'), '第一页内容')

    def test_extract_json_object_and_concurrent_audit_stream(self):
        fenced = '分析说明 {非JSON} 如下：\n```json\n{"item_id":"r1","verdict":"合格","evidence":"位置≈1","reason":"ok"}\n```'
        parsed = engine._extract_json_object(fenced)
        self.assertEqual(parsed['verdict'], '合格')
        self.assertIsNone(engine._extract_json_object('plain text without json'))

        replay = scripts()
        with patch.object(engine, 'workspace_text', return_value=REPORT_TEXT), \
             patch.object(engine, 'build_provider', side_effect=lambda *a, **kw: engine.build_mock_provider(replay[engine._CURRENT_ITEM.get()])):
            events = asyncio.run(self.collect(engine.audit_stream(RULES, {'kind': 'pdf', 'name': 'synth'}, mock=False, concurrency=2)))
        items = [e for e in events if e['event'] == 'item_result']
        self.assertEqual(len(items), len(RULES))
        self.assertTrue(all(not i['blocked'] and i['match_expectation'] for i in items))


if __name__ == '__main__':
    unittest.main()
