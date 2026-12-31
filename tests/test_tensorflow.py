'''
Runs the files which need TensorFlow or SciPy: python tests/test_tensorflow.py
'''
import contextlib
import io
import os
import runpy
import sys

os.environ.setdefault('MPLBACKEND', 'Agg') # no windows with plots during the check

import numpy as np
import tensorflow as tf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(name):
    # runs the whole file and gives back its variables
    np.random.seed(0)
    tf.keras.utils.set_random_seed(0)
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            return runpy.run_path(os.path.join(ROOT, name), run_name='__main__')
    except BaseException:
        print(printed.getvalue()[-3000:])
        raise


def test_quadrants():
    '''The network finds the right quadrant for most of the points it has not seen.'''
    result = run('NN_vector_classification_2D_quadrants.py')
    accuracy = result['correct'] / len(result['output_testing'])
    print('quadrants, accuracy:', accuracy)
    assert accuracy >= 0.8


def test_octants():
    '''The network finds the right octant for most of the points it has not seen.'''
    result = run('NN_vector_classification_3D_octants.py')
    accuracy = result['correct'] / len(result['output_testing_better'])
    print('octants, accuracy:', accuracy)
    assert accuracy >= 0.7


def test_sin():
    '''The predicted values are close to sin(x).'''
    result = run('NN_predicting_the_behaviour_sinx_func.py')
    difference = np.max(np.abs(result['predictions'][:, 0] - result['y_output_test_points']))
    print('sin(x), largest difference:', difference)
    assert difference < 0.1


def test_minimize():
    '''The weights found by SciPy give sin(2) and sin(4).'''
    result = run('Finding_the_best_parameters_using_minimizing_function.py')
    loss = result['Loss'](result['result'], result['X_input'], result['y_output'])
    print('minimize, loss:', loss)
    assert loss < 0.01


def test_sir():
    '''The SIR file runs to the end. Here it learns only for a short time, so the accuracy is not checked.'''
    fit = tf.keras.Sequential.fit

    def short_fit(self, x, y, epochs=1, **options):
        return fit(self, x, y, epochs=2, batch_size=256, verbose=0)

    tf.keras.Sequential.fit = short_fit
    try:
        result = run('NN_SIR_model_predictions.py')
    finally:
        tf.keras.Sequential.fit = fit
    assert result['trajectories'].shape == (400, 3)
    assert np.isfinite(result['trajectories']).all()


if __name__ == '__main__':
    for test in [test_quadrants, test_octants, test_sin, test_minimize, test_sir]:
        test()
        print('passed:', test.__name__, '-', test.__doc__)
