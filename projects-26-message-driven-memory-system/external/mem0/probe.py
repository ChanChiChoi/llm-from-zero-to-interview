"""Run isolated Mem0 component examples from a pinned local wheel."""

import hashlib
import io
import runpy
import sys
import tempfile
import zipfile
from pathlib import Path

SHA256 = 'fe91bb91ac8926231993a4aa58df00a60c6c74c709e6a338fe399500776eef4d'


def probe(wheel):
    content = wheel.read_bytes()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise SystemExit('Expected the mem0ai 2.2.1 wheel listed in SOURCE.md')
    with zipfile.ZipFile(io.BytesIO(content)) as archive, tempfile.TemporaryDirectory() as tmp:
        rank = runpy.run_path(archive.extract('mem0/utils/scoring.py', tmp))['score_and_rank']
        storage = runpy.run_path(archive.extract('mem0/memory/storage.py', tmp))['SQLiteManager']
        candidates = [{'id': 'old', 'score': 0.8}, {'id': 'new', 'score': 0.2}]
        for label, keywords in [('base', {}), ('missing', {'absent': 1.0}), ('boost', {'new': 0.9})]:
            rows = rank(candidates, keywords, {}, threshold=0.3, top_k=3)
            print(label, [(row['id'], row['score']) for row in rows])
        db = storage(':memory:')
        try:
            db.save_messages([{'role': 'user', 'content': str(index)} for index in range(12)], 'demo')
            print('window', len(db.get_last_messages('demo', limit=100)))
            db.add_history('demo', 'old-address', None, 'DELETE', is_deleted=1)
            event = db.get_history('demo')[0]
            print('history', event['is_deleted'], event['old_memory'])
        finally:
            db.close()


if __name__ == '__main__':
    probe(Path(sys.argv[1]))
