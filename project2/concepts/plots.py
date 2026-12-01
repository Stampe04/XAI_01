"""Load saved concept analyses and provide labels shared by their figures."""

from pathlib import Path

import pandas as pd

from project2.common import ROOT


CLASS_NAMES = ['No diabetes', 'Prediabetes', 'Diabetes']
CLASS_COLORS = ['#2878B5', '#8E5AA9', '#D64B4B']
CONCEPT_DISPLAY = {'HighBP': 'High blood pressure', 'Sex': 'Recorded sex'}
CONCEPT_COLORS = {'HighBP': '#356F78', 'Sex': '#80664F'}
CONCEPT_VALUE_LABELS = {
    'HighBP': {0: 'No high blood pressure', 1: 'High blood pressure'},
    'Sex': {0: 'Female', 1: 'Male'},
}
REPRESENTATION_LABELS = {
    'inputs': 'Input features',
    'pre_relu': 'Before ReLU',
    'post_relu': 'After ReLU',
}
FEATURE_DISPLAY = {'HighBP': 'High blood pressure', 'Sex': 'Recorded sex'}


def concept_value_label(concept, value):
    """Decode known binary concepts using their documented dataset labels."""
    return CONCEPT_VALUE_LABELS.get(concept, {}).get(int(value), str(value))


def load_concept_results(path=None):
    if path is None:
        candidates = sorted((ROOT/'concepts/outputs/neural_network/runs').glob('*/*/completed.json'))
        if not candidates:
            raise FileNotFoundError('Run the concept investigation first.')
        path = candidates[-1].parent
    path = Path(path)
    names = ['probes','selected_probes','probe_nulls','cav_stability','tcav','tcav_nulls',
             'nmf_summary','nmf_feature_profiles','nmf_cav_cosines']
    return path, {name: pd.read_csv(path/f'{name}.csv') for name in names}


def load_xgboost_concepts(path=None):
    if path is None:
        markers = sorted((ROOT/'concepts/outputs/xgboost/runs').glob('*/*/completed.json'))
        if not markers:
            raise FileNotFoundError('No completed XGBoost concept investigation. Set RUN_XGB_ANALYSIS=True first.')
        path = markers[-1].parent
    path = Path(path)
    names = ['probes','selected_probes','probe_nulls','cav_stability','group_summary',
             'group_shap_differences','nmf_summary','nmf_channel_loadings',
             'nmf_feature_profiles','nmf_concept_association']
    return path, {name:pd.read_csv(path/f'{name}.csv') for name in names}
