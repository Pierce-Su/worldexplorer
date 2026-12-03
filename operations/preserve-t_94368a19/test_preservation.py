"""CPU tests for preservation safety and banner framing; no SSH/network calls."""
import base64
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import preserve
import remote_inventory


class PreservationTests(unittest.TestCase):
    def test_new_and_idempotent_original(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'nested/image.png'
            preserve.immutable(p,b'original')
            preserve.immutable(p,b'original')
            self.assertEqual(p.read_bytes(),b'original')

    def test_differing_bytes_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x'
            p.write_bytes(b'old')
            with self.assertRaises(ValueError):
                preserve.immutable(p,b'new')
            self.assertEqual(p.read_bytes(),b'old')

    def test_symlink_file_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'original').write_bytes(b'old'); (p/'link').symlink_to(p/'original')
            with self.assertRaises(ValueError):
                preserve.immutable(p/'link',b'old')

    def test_symlink_ancestor_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'dir').mkdir(); (p/'link').symlink_to(p/'dir',target_is_directory=True)
            with self.assertRaises(ValueError):
                preserve.immutable(p/'link/new',b'data')
            self.assertFalse((p/'dir/new').exists())

    def test_banner_framing(self):
        raw=b'Welcome!\nPRESERVE_JSON_BEGIN\n{"ok":true}\nPRESERVE_JSON_END\n'
        self.assertEqual(preserve.framed(raw,'JSON'),b'{"ok":true}\n')

    def test_missing_framing(self):
        with self.assertRaises(ValueError):
            preserve.framed(b'Welcome!','JSON')

    def test_duplicate_framing(self):
        with self.assertRaises(ValueError):
            preserve.framed(b'PRESERVE_JSON_BEGIN\nPRESERVE_JSON_BEGIN\nPRESERVE_JSON_END','JSON')

    def test_binary_base64_roundtrip(self):
        data=bytes(range(256))*10
        wire=b'banner\nPRESERVE_BASE64_BEGIN\n'+base64.encodebytes(data)+b'PRESERVE_BASE64_END\n'
        payload=base64.b64decode(b''.join(preserve.framed(wire,'BASE64').split()),validate=True)
        self.assertEqual(payload,data)

    def test_inventory_hidden_records_and_exclusions(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); out=p/'out'; dep=p/'deploy'; out.mkdir(); dep.mkdir()
            (out/'.records').mkdir(); (out/'.records/one.json').write_text('{}')
            (dep/'run-config.json').write_text('{}'); (dep/'first.log').write_text('ok')
            (dep/'private.token').write_text('not-collected'); (dep/'env.pid').write_text('123')
            (dep/'pytorch3d').mkdir(); (dep/'pytorch3d/weight.bin').write_bytes(b'ignored')
            prompt=p/'prompt.json'; prompt.write_text('{}')
            with patch.multiple(remote_inventory,OUT=out,DEPLOY=dep,PROMPT=prompt):
                data=remote_inventory.inventory()
            self.assertEqual(len(data['files']),4)
            self.assertTrue(any('/.records/' in x['path'] for x in data['files']))
            self.assertFalse(any('private' in x['path'] or 'pytorch3d' in x['path'] or '.pid' in x['path'] for x in data['files']))

    def test_source_symlink_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); out=p/'out'; dep=p/'deploy'; out.mkdir(); dep.mkdir()
            (out/'image').write_bytes(b'original'); (out/'link').symlink_to(out/'image')
            prompt=p/'prompt.json'; prompt.write_text('{}')
            with patch.multiple(remote_inventory,OUT=out,DEPLOY=dep,PROMPT=prompt):
                with self.assertRaises(ValueError):
                    remote_inventory.inventory()


if __name__=='__main__':
    unittest.main(verbosity=2)
