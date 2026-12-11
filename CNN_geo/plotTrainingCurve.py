#!/usr/bin/env python3
"""Plot the training curve that trainGeometryClassifier.py saves next to a checkpoint.

Usage: python3 plotTrainingCurve.py [models/geometry_classifier_training.json] [output.png]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'models/geometry_classifier_training.json'
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else source.with_suffix('.png')
    run = json.loads(source.read_text())
    loss = np.asarray(run['loss'])
    steps = np.arange(1, len(loss) + 1)
    window = 50
    smooth = np.convolve(loss, np.ones(window) / window, mode='valid')
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3.2))
    a.plot(steps, loss, color='#9DB7DA', lw=.6, label='per update')
    a.plot(steps[window - 1:], smooth, color='#2F6DB5', lw=1.8, label=f'mean of {window}')
    a.set_yscale('log')
    a.set_xlabel('update')
    a.set_ylabel('training loss (cross-entropy)')
    a.legend(frameon=False)
    b.plot(run['validation_step'], np.asarray(run['validation_accuracy']) * 100, color='#1F9E89', marker='o', ms=3)
    b.set_xlabel('update')
    b.set_ylabel('validation accuracy (%)')
    c.plot(steps, run['learning_rate'], color='#E0752B')
    c.set_xlabel('update')
    c.set_ylabel('learning rate')
    for ax in (a, b, c):
        ax.grid(alpha=.3)
    fig.suptitle(f"GeoCNN training, seed {run['seed']}, {run['steps']} updates of {run['batch_size']} windows", fontsize=11)
    fig.tight_layout()
    fig.savefig(target, dpi=160)
    print('wrote', target)


if __name__ == '__main__':
    main()
