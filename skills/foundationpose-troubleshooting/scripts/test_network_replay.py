#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for saved-output comparison using synthetic arrays, without TensorRT."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from replay_network import main


class NetworkReplay(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.trace = self.root / 'trace'
        self.trace.mkdir()
        (self.trace / 'complete').write_text('ok\n')
        self.replayed = self.root / 'replayed arrays'
        self.replayed.mkdir()
        self.output = self.root / 'comparison.json'

    def run_replay(self, stage='refine_0', options=()):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                code = main(['--trace', str(self.trace), '--stage', stage,
                             '--replayed-output', str(self.replayed),
                             '--output', str(self.output), *options])
            except SystemExit as error:
                code = error.code
        return SimpleNamespace(returncode=code, stdout=stdout.getvalue(), stderr=stderr.getvalue())

    def refinement_outputs(self, names=('trans', 'rot'), shape=(2, 3)):
        for name, field in zip(names, ('translation', 'rotation')):
            values = np.arange(6, dtype=np.float32).reshape(2, 3)
            np.save(self.trace / f'refine_0_delta_{field}_raw.npy', values)
            np.save(self.replayed / f'{name}.npy', values.reshape(shape))

    def test_default_refinement_names(self):
        self.refinement_outputs()
        result = self.run_replay()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.output.read_text())
        self.assertTrue(report['passes'])
        self.assertEqual(set(report['outputs']), {'trans', 'rot'})

    def test_custom_names_and_singleton_dimensions(self):
        self.refinement_outputs(('translation_out', 'rotation_out'), (1, 2, 3, 1))
        result = self.run_replay(options=('--refine-translation-output-name', 'translation_out',
                                          '--refine-rotation-output-name', 'rotation_out'))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.output.read_text())
        self.assertTrue(report['passes'])
        self.assertEqual(set(report['outputs']), {'translation_out', 'rotation_out'})

    def test_non_singleton_layout_mismatch_is_rejected(self):
        self.refinement_outputs(shape=(3, 2))
        result = self.run_replay()
        self.assertEqual(result.returncode, 2)
        self.assertIn('output layout mismatch', result.stderr)
        self.assertFalse(self.output.exists())

    def test_output_name_collision_is_rejected(self):
        result = self.run_replay(options=('--refine-rotation-output-name', 'trans'))
        self.assertEqual(result.returncode, 2)
        self.assertIn('output names must differ', result.stderr)
        self.assertFalse(self.output.exists())

    def test_uniquely_named_score_with_singleton_dimension(self):
        scores = np.array([.2, .8], np.float32)
        np.save(self.trace / 'scores.npy', scores)
        np.save(self.replayed / 'confidence.npy', scores[:, None])
        result = self.run_replay(stage='score')
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.output.read_text())
        self.assertTrue(report['passes'])
        self.assertEqual(set(report['outputs']), {'confidence'})

    def test_numeric_failure_and_source_hashes(self):
        from numeric import file_identity
        self.refinement_outputs()
        path = self.replayed / 'trans.npy'
        np.save(path, np.load(path, allow_pickle=False) + 1)
        result = self.run_replay()
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(self.output.read_text())
        self.assertFalse(report['passes'])
        self.assertEqual(report['outputs']['trans']['files']['replayed'], file_identity(path))
        self.assertEqual(report['outputs']['trans']['max_abs'], 1)

    def test_pickle_rejection_and_no_clobber(self):
        self.refinement_outputs()
        np.save(self.replayed / 'trans.npy', np.array([None], dtype=object))
        result = self.run_replay()
        self.assertEqual(result.returncode, 2)
        self.assertFalse(self.output.exists())
        self.refinement_outputs()
        self.assertEqual(self.run_replay().returncode, 0)
        before = self.output.read_bytes()
        self.assertEqual(self.run_replay().returncode, 2)
        self.assertEqual(self.output.read_bytes(), before)

    def test_missing_completion_and_ambiguous_scorer_are_rejected(self):
        self.refinement_outputs()
        result = self.run_replay(stage='score')
        self.assertEqual(result.returncode, 2)
        self.assertIn('ambiguous scorer output', result.stderr)
        (self.trace / 'complete').unlink()
        result = self.run_replay()
        self.assertEqual(result.returncode, 2)
        self.assertIn('incomplete trace', result.stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
