#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the replay CLI with synthetic runner outputs; no TensorRT required."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


class NetworkReplay(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.trace = self.root / 'trace'
        self.trace.mkdir()
        (self.trace / 'complete').write_text('ok\n')
        self.engine = self.root / 'runner fixtures' / 'fake.plan'
        self.engine.parent.mkdir()
        self.engine.write_bytes(b'synthetic engine placeholder')
        self.runner = self.root / 'fake runner'
        self.runner.write_text(f'''#!{sys.executable}
from pathlib import Path
import shutil
import sys
output = Path(sys.argv[4])
output.mkdir()
for value in Path(sys.argv[1]).parent.glob('*.npy'):
    shutil.copyfile(value, output / value.name)
''')
        self.runner.chmod(0o700)
        self.output = self.root / 'output'

    def run_replay(self, stage='refine_0', options=()):
        for name in ('inputA', 'inputB'):
            np.save(self.trace / f'{stage}_{name}.npy', np.zeros((2, 6, 1, 1), np.float32))
        return subprocess.run([sys.executable, str(Path(__file__).with_name('replay_network.py')),
                               '--trace', str(self.trace), '--stage', stage,
                               '--runner', str(self.runner), '--engine', str(self.engine),
                               '--output', str(self.output), *options], capture_output=True, text=True)

    def refinement_outputs(self, names=('trans', 'rot'), shape=(2, 3)):
        for name, field in zip(names, ('translation', 'rotation')):
            values = np.arange(6, dtype=np.float32).reshape(2, 3)
            np.save(self.trace / f'refine_0_delta_{field}_raw.npy', values)
            np.save(self.engine.parent / f'{name}.npy', values.reshape(shape))

    def test_default_refinement_names(self):
        self.refinement_outputs()
        result = self.run_replay()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.output / 'comparison.json').read_text())
        self.assertTrue(report['passes'])
        self.assertEqual(set(report['outputs']), {'trans', 'rot'})

    def test_custom_names_and_singleton_dimensions(self):
        self.refinement_outputs(('translation_out', 'rotation_out'), (1, 2, 3, 1))
        result = self.run_replay(options=('--refine-translation-output-name', 'translation_out',
                                          '--refine-rotation-output-name', 'rotation_out'))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.output / 'comparison.json').read_text())
        self.assertTrue(report['passes'])
        self.assertEqual(set(report['outputs']), {'translation_out', 'rotation_out'})

    def test_non_singleton_layout_mismatch_is_rejected(self):
        self.refinement_outputs(shape=(3, 2))
        result = self.run_replay()
        self.assertEqual(result.returncode, 2)
        self.assertIn('output layout mismatch', result.stderr)
        self.assertFalse((self.output / 'comparison.json').exists())

    def test_output_name_collision_is_rejected_before_running(self):
        result = self.run_replay(options=('--refine-rotation-output-name', 'trans'))
        self.assertEqual(result.returncode, 2)
        self.assertIn('output names must differ', result.stderr)
        self.assertFalse(self.output.exists())

    def test_uniquely_named_score_with_singleton_dimension(self):
        scores = np.array([.2, .8], np.float32)
        np.save(self.trace / 'scores.npy', scores)
        np.save(self.engine.parent / 'confidence.npy', scores[:, None])
        result = self.run_replay(stage='score')
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.output / 'comparison.json').read_text())
        self.assertTrue(report['passes'])
        self.assertEqual(set(report['outputs']), {'confidence'})


if __name__ == '__main__':
    unittest.main(verbosity=2)
