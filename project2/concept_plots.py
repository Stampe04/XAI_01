"""Plots of saved concept investigations. No training is invoked."""
import json
import os
from pathlib import Path

from project2.common import ROOT

cache = ROOT / 'concept_outputs/mpl_cache'
cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(cache))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def load_concept_results(path=None):
    if path is None:
        candidates = sorted((ROOT/'concept_outputs').glob('*/*/completed.json'))
        if not candidates:
            raise FileNotFoundError('Run the concept investigation first.')
        path = candidates[-1].parent
    path = Path(path)
    names = ['probes','selected_probes','probe_nulls','cav_stability','tcav','tcav_nulls',
             'nmf_summary','nmf_feature_profiles','nmf_cav_cosines']
    return path, {name: pd.read_csv(path/f'{name}.csv') for name in names}


def plot_concept_results(path=None):
    out, tables = load_concept_results(path)
    figs = out/'figures'
    figs.mkdir(exist_ok=True)
    def finish(fig, name):
        for suffix in ['png','svg']:
            fig.savefig(figs/f'{name}.{suffix}', dpi=160, bbox_inches='tight')
        if plt.get_backend().lower() != 'agg':
            plt.show()
        plt.close(fig)
    selected = tables['selected_probes'].merge(tables['probes'], on=['concept','space','method'])
    concepts = selected.concept.unique()
    spaces = ['inputs','pre_relu','post_relu']
    fig, axes = plt.subplots(1,len(concepts),figsize=(6*len(concepts),4.5),layout='constrained',squeeze=False)
    for ax, concept in zip(axes[0],concepts):
        data = selected[selected.concept==concept].set_index('space').loc[spaces]
        null = tables['probe_nulls'].query('concept == @concept').groupby('space').test_balanced_accuracy
        ax.bar(spaces,data.test_balanced_accuracy,color=['#7d8b99','#3974aa','#55976c'])
        ax.errorbar(spaces,null.mean().loc[spaces],yerr=null.std().loc[spaces],fmt='o',color='#bc4949',label='Shuffled logistic mean ± SD')
        ax.axhline(.5,color='gray',linestyle='--')
        ax.set(ylim=(0,1.05),title=f'{concept}: validation-selected probes',ylabel='Test balanced accuracy')
        ax.legend(fontsize=8)
    finish(fig,'01_concept_recoverability')

    tcav=tables['tcav']
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for ax,space in zip(axes,['pre_relu','post_relu']):
        matrix=tcav.query('space == @space').pivot(index='concept',columns='class',values='tcav').loc[concepts]
        image=ax.imshow(matrix,vmin=0,vmax=1,cmap='coolwarm',aspect='auto')
        for i in range(len(concepts)):
            for j in range(3): ax.text(j,i,f'{matrix.iloc[i,j]:.2f}',ha='center',va='center')
        ax.set(xticks=range(3),xticklabels=['0: No diabetes','1: Prediabetes','2: Diabetes'],yticks=range(len(concepts)),yticklabels=concepts,
               title=f'{space}: ' + ('primary sensitivity view' if space=='pre_relu' else 'constant-gradient diagnostic'))
    fig.colorbar(image,ax=axes,label='Fraction of positive logit directional derivatives',shrink=.8)
    finish(fig,'02_tcav_architecture_check')

    fig,axes=plt.subplots(len(concepts),3,figsize=(13,3.2*len(concepts)),layout='constrained',squeeze=False)
    for i,concept in enumerate(concepts):
        for k in range(3):
            row=tcav.query('concept == @concept and space == "pre_relu" and `class` == @k').iloc[0]
            null=tables['tcav_nulls'].query('concept == @concept and space == "pre_relu" and `class` == @k').score
            ax=axes[i,k];ax.hist(null,bins=np.linspace(0,1,16),color='#3974aa',alpha=.7)
            ax.axvline(row.tcav,color='#bc4949',lw=2,label=f'TCAV {row.tcav:.2f}')
            ax.set(xlim=(0,1),title=f'{concept} / class {k}\np={row.p_two_sided:.3f}, BH q={row.q_bh_primary_family:.3f}',xlabel='Random-concept TCAV',ylabel='Count')
            ax.legend(fontsize=8)
    finish(fig,'03_tcav_random_concept_comparison')

    profiles=tables['nmf_feature_profiles']
    largest=int(profiles.components.max())
    matrix=profiles.query('components == @largest').pivot(index='component',columns='feature',values='standardized_top_minus_test_mean')
    fig,ax=plt.subplots(figsize=(14,4),layout='constrained')
    limit=max(abs(matrix.to_numpy()).max(),.1)
    image=ax.imshow(matrix,vmin=-limit,vmax=limit,cmap='RdBu_r',aspect='auto')
    ax.set(xticks=range(len(matrix.columns)),xticklabels=matrix.columns,yticks=range(largest),yticklabels=[f'Factor {i+1}' for i in range(largest)],
           title=f'NMF ({largest} factors): top-20 records versus evaluation sample\nStandardized input profiles; factor names are not medical diagnoses')
    plt.setp(ax.get_xticklabels(),rotation=60,ha='right')
    fig.colorbar(image,ax=ax,label='Mean input difference in training-scaler units')
    finish(fig,'04_nmf_record_profiles')

    representations=np.load(out/'test_representations.npz')
    records=pd.read_csv(out/'evaluation_records.csv')
    pca=PCA(n_components=2).fit(representations['post_relu'])
    xy=pca.transform(representations['post_relu'])
    fig,axes=plt.subplots(1,len(concepts),figsize=(6*len(concepts),4.5),layout='constrained',squeeze=False)
    for ax,concept in zip(axes[0],concepts):
        for label,color in [(0,'#3974aa'),(1,'#e09135')]:
            mask=records[concept].to_numpy()==label
            ax.scatter(xy[mask,0],xy[mask,1],s=7,alpha=.35,c=color,label=f'{concept}={label}')
        ax.set(title=f'Same hidden PCA coordinates: {concept}',xlabel='PC1',ylabel='PC2');ax.legend()
    finish(fig,'05_concepts_in_hidden_space')
    print('Saved figures:',figs)
    return selected, tables
