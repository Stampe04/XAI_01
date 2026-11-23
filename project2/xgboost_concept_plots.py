"""Load and plot saved XGBoost explanation-space concept analyses."""
from pathlib import Path
import os

from project2.common import ROOT

cache = ROOT/'xgboost_concept_outputs/mpl_cache'
cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(cache))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SPACES = ['inputs','output_margins','shap_all','shap_without_own']
LABELS = ['Input reference','Output margins','All SHAP channels','SHAP without own feature']


def load_xgboost_concepts(path=None):
    if path is None:
        markers = sorted((ROOT/'xgboost_concept_outputs').glob('*/*/completed.json'))
        if not markers:
            raise FileNotFoundError('No completed XGBoost concept investigation. Set RUN_ANALYSIS=True first.')
        path = markers[-1].parent
    path = Path(path)
    names = ['probes','selected_probes','probe_nulls','cav_stability','group_summary',
             'group_shap_differences','nmf_summary','nmf_channel_loadings',
             'nmf_feature_profiles','nmf_concept_association']
    return path, {name:pd.read_csv(path/f'{name}.csv') for name in names}


def plot_xgboost_concepts(path=None):
    out, tables = load_xgboost_concepts(path)
    folder = out/'figures'
    folder.mkdir(exist_ok=True)
    def finish(fig, name):
        for suffix in ('png','svg'):
            fig.savefig(folder/f'{name}.{suffix}',dpi=160,bbox_inches='tight')
        if plt.get_backend().lower() != 'agg': plt.show()
        plt.close(fig)
    selected = tables['selected_probes'].merge(tables['probes'],on=['concept','space','method'])
    concepts = selected.concept.unique()
    fig, axes = plt.subplots(1,len(concepts),figsize=(7*len(concepts),5),layout='constrained',squeeze=False)
    for ax, concept in zip(axes[0],concepts):
        rows = selected.query('concept == @concept').set_index('space').loc[SPACES]
        null = tables['probe_nulls'].query('concept == @concept').groupby('space').test_balanced_accuracy
        bars = ax.bar(np.arange(4),rows.test_balanced_accuracy,color=['#84909c','#55976c','#3974aa','#8c69a6'])
        ax.bar_label(bars,labels=[f'{v:.1%}' for v in rows.test_balanced_accuracy],padding=3,fontsize=9)
        ax.errorbar(np.arange(4),null.mean().loc[SPACES],yerr=null.std().loc[SPACES],fmt='o',c='#bc4949',label='Shuffled logistic mean +/- SD')
        ax.axhline(.5,c='gray',ls='--')
        ax.set(xticks=range(4),xticklabels=LABELS,ylim=(0,1.08),title=f'{concept}: validation-selected probes',ylabel='Test balanced accuracy')
        plt.setp(ax.get_xticklabels(),rotation=22,ha='right');ax.legend(fontsize=8)
    finish(fig,'01_xgboost_concept_recoverability')

    fig, axes = plt.subplots(1,len(concepts),figsize=(7*len(concepts),5),layout='constrained',squeeze=False)
    for ax, concept in zip(axes[0],concepts):
        data = tables['group_shap_differences'].query('concept == @concept and `class` == 2').copy()
        data = data.loc[data.mean_shap_group1_minus_group0.abs().nlargest(12).index].sort_values('mean_shap_group1_minus_group0')
        ax.barh(data.feature,data.mean_shap_group1_minus_group0,color=['#bc4949' if own else '#3974aa' for own in data.own_feature])
        ax.axvline(0,color='gray',lw=1)
        ax.set(title=f'Class-2 contributions: {concept}=1 minus 0\nRed marks the concept feature itself',xlabel='Mean SHAP difference (class-margin units)')
    finish(fig,'02_group_shap_differences')

    loadings = tables['nmf_channel_loadings']
    largest = int(loadings.components.max())
    matrix = loadings.query('components == @largest').pivot(index='factor',columns='channel',values='loading')
    matrix = matrix.div(matrix.sum(axis=1),axis=0)
    columns = matrix.max(axis=0).nlargest(18).index
    show = matrix[columns]
    def label(channel):
        group,feature,sign = channel.split('::')
        return f"{group.replace('class','C')} {feature} {'+' if sign=='raises_margin' else '-'}"
    fig,ax=plt.subplots(figsize=(14,4.5),layout='constrained')
    image=ax.imshow(show,cmap='Blues',aspect='auto',vmin=0)
    ax.set(xticks=range(len(columns)),xticklabels=[label(c) for c in columns],yticks=range(largest),yticklabels=[f'Factor {i+1}' for i in range(largest)],
           title=f'NMF of sign-separated SHAP: {largest} factors\nTop 18 channels; + raises and - lowers the indicated class margin')
    plt.setp(ax.get_xticklabels(),rotation=60,ha='right')
    fig.colorbar(image,ax=ax,label='Loading / sum of factor loadings (all channels)')
    finish(fig,'03_nmf_shap_channels')

    profile = tables['nmf_feature_profiles'].query('components == @largest').pivot(index='factor',columns='feature',values='standardized_top_minus_test_mean')
    limit = max(abs(profile.to_numpy()).max(),.1)
    fig,ax = plt.subplots(figsize=(14,4),layout='constrained')
    image = ax.imshow(profile,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
    ax.set(xticks=range(len(profile.columns)),xticklabels=profile.columns,yticks=range(largest),yticklabels=[f'Factor {i+1}' for i in range(largest)],
           title='Input profiles of the 20 highest-scoring records per SHAP factor\nDescriptive associations, not diagnoses or interventions')
    plt.setp(ax.get_xticklabels(),rotation=60,ha='right')
    fig.colorbar(image,ax=ax,label='Mean difference in training-scaler units')
    finish(fig,'04_nmf_record_profiles')

    data = tables['group_summary']
    fig,axes = plt.subplots(1,len(concepts),figsize=(7*len(concepts),4.5),layout='constrained',squeeze=False)
    for ax, concept in zip(axes[0],concepts):
        subset=data.query('concept == @concept').sort_values('value')
        x=np.arange(2);width=.23
        for k,color in enumerate(['#3974aa','#e09135','#55976c']):
            ax.bar(x+(k-1)*width,subset[f'mean_probability_{k}'],width,color=color,label=f'Mean score, class {k}')
            ax.scatter(x+(k-1)*width,subset[f'observed_class_{k}_fraction'],c='black',marker='_',s=110)
        ax.set(xticks=x,xticklabels=[f'{concept}={v}\nn={n:,}' for v,n in zip(subset.value,subset.n)],ylim=(0,1),title='Group scores and observed fractions\nBlack ticks: observed class fractions',ylabel='Mean model probability / observed fraction')
        ax.legend(fontsize=8)
    finish(fig,'05_group_scores_and_observed_fractions')
    print('Saved figures:',folder)
    return selected,tables
