#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare saved TensorRT replay outputs with a captured stage; no process execution."""
import argparse
from pathlib import Path
import numpy as np
from numeric import compare_arrays, file_identity, write_json


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace', type=Path, required=True)
    p.add_argument('--stage', required=True, help='refine_0, refine_1, ... or score')
    p.add_argument('--replayed-output', type=Path, required=True,
                   help='existing directory of NPY outputs produced by the native replay runner')
    p.add_argument('--output', type=Path, required=True, help='new comparison JSON file')
    p.add_argument('--refine-translation-output-name', default='trans',
                   help='RuntimeOptions.refine_translation_output_name used by the captured engine')
    p.add_argument('--refine-rotation-output-name', default='rot',
                   help='RuntimeOptions.refine_rotation_output_name used by the captured engine')
    p.add_argument('--atol', type=float, default=1e-5)
    p.add_argument('--rtol', type=float, default=1e-4)
    a = p.parse_args(argv)
    try:
        if not (a.trace/'complete').is_file(): raise ValueError('incomplete trace')
        if not a.replayed_output.is_dir(): raise ValueError('replayed-output must be an existing directory')
        if a.stage != 'score' and not (a.stage.startswith('refine_') and a.stage[7:].isdigit()):
            raise ValueError('stage must be score or refine_N')
        if a.stage != 'score':
            names = (a.refine_translation_output_name, a.refine_rotation_output_name)
            if any(not name or '/' in name or '..' in name for name in names):
                raise ValueError('refinement output names must be nonempty tensor filenames without / or ..')
            if names[0] == names[1]:
                raise ValueError('translation and rotation output names must differ')
        report = dict(trace=str(a.trace), replayed_output=str(a.replayed_output),
                      stage=a.stage, outputs={},
                      comparison_scope='Saved arrays only; execution and engine identity are not verified.')
        expected = {'score': 'scores'} if a.stage == 'score' else {
            a.refine_translation_output_name: f'{a.stage}_delta_translation_raw',
            a.refine_rotation_output_name: f'{a.stage}_delta_rotation_raw'}
        if a.stage == 'score' and not (a.replayed_output/'score.npy').exists():
            outputs = list(a.replayed_output.glob('*.npy'))
            if len(outputs) != 1: raise ValueError('ambiguous scorer output mapping')
            expected = {outputs[0].stem: 'scores'}
        for name in expected:
            value_path = a.replayed_output/f'{name}.npy'
            reference_path = a.trace/f'{expected[name]}.npy'
            value = np.load(value_path, allow_pickle=False)
            reference = np.load(reference_path, allow_pickle=False)
            if value.size != reference.size: raise ValueError('output element count mismatch')
            # TensorRT may retain singleton axes, but candidate/component order must match.
            if value.squeeze().shape != reference.squeeze().shape:
                raise ValueError(f'output layout mismatch for {name}: {value.shape} vs {reference.shape}')
            report['outputs'][name] = compare_arrays(value.reshape(reference.shape), reference, a.atol, a.rtol)
            report['outputs'][name]['files'] = dict(replayed=file_identity(value_path),
                                                   reference=file_identity(reference_path))
        report['passes'] = bool(report['outputs']) and all(r['passes'] for r in report['outputs'].values())
        write_json(a.output, report)
        print(f"{'PASS' if report['passes'] else 'FAIL'}: {a.output}")
        return 0 if report['passes'] else 1
    except Exception as e: p.exit(2, f'error: {e}\n')


if __name__ == '__main__': raise SystemExit(main())
