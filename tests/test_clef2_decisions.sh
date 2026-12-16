#!/usr/bin/env bash
# Cloudflare/clef-2 on a running server. The oracle is joint_schema_model.systemone in BF16.
set -euo pipefail
cd "$(dirname "$0")"
python3 - "${CLEF_HTTP_URL:-http://127.0.0.1:8080}" <<'PY'
import base64
import json
import os
import sys
import urllib.request
from pathlib import Path

model = os.environ.get('CLEF_TEST_MODEL', 'Cloudflare/clef-2')
fixtures = Path('fixtures/clef')

def request(path, body=None):
    raw = json.dumps(dict(body, model=model)).encode() if body is not None else None
    r = urllib.request.Request(sys.argv[1].rstrip('/') + '/v1/' + path, raw, {'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=300) as response:
        return json.load(response)

def label(answer):
    if answer['type'] == 'noul':
        return answer['noul'] >= 0.5
    if answer['type'] == 'choice':
        return answer['choice']
    return max(answer['probabilities'], key=answer['probabilities'].get)

def compare(actual, expected):
    assert actual['model'] == model and actual['usage'] == expected['usage'], actual
    assert actual['answers'].keys() == expected['answers'].keys()
    for field, ref in expected['answers'].items():
        got = actual['answers'][field]
        assert got['type'] == ref['type'] and label(got) == label(ref), (field, got, ref)
        assert got.get('legend') == ref.get('legend')
        assert got.get('probabilities', {}).keys() == ref.get('probabilities', {}).keys()
        for key in ('noul', 'confidence', 'score'):
            if key in ref:
                assert abs(got[key] - ref[key]) <= 0.075, (field, got, ref)
        for option, value in ref.get('probabilities', {}).items():
            assert abs(got['probabilities'][option] - value) <= 0.075, (field, got, ref)

entry = next(i for i in request('models')['data'] if i['id'] == model)
assert 'decisions' in entry['capabilities'] and 'chat' not in entry['capabilities']
expected = json.loads((fixtures / 'expected.json').read_text())['clef-2']
loaded = entry.get('loaded', False)
if not loaded:
    request('load-model', {})
try:
    for key, file in [('text', 'request'), ('negative', 'negative-request'), ('image', 'image-request')]:
        body = json.loads((fixtures / (file + '.json')).read_text())
        if key == 'image':
            body['images'] = [base64.b64encode(Path('fixtures/robot.png').read_bytes()).decode()]
        response = request('decisions', body)
        compare(response, expected[key])
        print('PASS', key, response['usage'])
finally:
    if not loaded:
        request('unload-model', {})
PY
