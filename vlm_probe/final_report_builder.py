"""WS5 (1124.md, Chang 4): build the numbers, tables, references and figures of the final IEEE report.

    python -m vlm_probe.final_report_builder           write reports/final_report_v1/{numbers,tables,references}.tex,
                                                        figures/, references.bib and sources.json
    python -m vlm_probe.final_report_builder --check   regenerate in memory and verify everything on disk

Every number in the report text is a LaTeX macro defined in numbers.tex and read from an audited
artifact; main.tex contains no hand-typed results. References come from docs/references/final_literature.bib
(verified entries) and are printed with hyphens only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from collections import OrderedDict

from .depth.common import ROOT, read_json
from .io_utils import sha256, write_json

OUT = ROOT / 'reports/final_report_v1'
MAIN = OUT / 'main.tex'
BIB = ROOT / 'docs/references/final_literature.bib'
FIG_SRC = ROOT / 'reports/final_diagnostics_v1/figures'
FIGURES = ['fig_counting_negation.pdf', 'fig_vietnamese_hybrid.pdf']
P = {  # audited inputs
    'baseline': ROOT / 'reports/baseline/summary.csv',
    'multidomain': ROOT / 'reports/research_review_v2/multidomain_summary.csv',
    'prompt_cifar': ROOT / 'results/full_prompt_cifar100_v1/metrics.json',
    'prompt_probing': ROOT / 'results/full_prompt_probing_review_v2/metrics.json',
    'category': ROOT / 'results/full_depth_category_v1/metrics.json',
    'probing': ROOT / 'results/full_probing_clip_b32_v1/metrics.json',
    'probing_rows': ROOT / 'results/full_probing_clip_b32_v1/predictions.jsonl',
    'depth_spatial': ROOT / 'results/full_depth_spatial_v1/metrics.json',
    'mitigation': ROOT / 'results/full_spatial_mitigation_review_v2/metrics.json',
    'diagnostics': ROOT / 'results/final_diagnostics_v1/metrics.json',
    'evidence_1117': ROOT / 'results/evidence_matrix_1117_v1/metrics.json',
    't1': ROOT / 'results/full_natural_recognition_v1/metrics.json',
    't2': ROOT / 'results/full_spatial_ablation_v1/metrics.json',
    'iaa_b': ROOT / 'results/human_review_iaa_set_b_v1/metrics.json',
    'set_c': ROOT / 'results/full_natural_unseen_holdout_v1/metrics.json',
    'iaa_c': ROOT / 'reviews/natural_unseen_holdout_v1/pre_adjudication_iaa.json',
    'vietnamese': ROOT / 'results/full_vietnamese_cifar100_v1/metrics.json',
}
DATASETS = [('cifar100', 'CIFAR-100', 'Cifar', 'full_cifar100_clip_b32_v1'),
            ('flowers102', 'Flowers102', 'Flowers', 'full_flowers102_clip_b32_v2'),
            ('oxford_pet', 'Oxford-IIIT Pet', 'Pet', 'full_oxford_pet_clip_b32_v3'),
            ('dtd', 'DTD (split 1)', 'Dtd', 'full_dtd_clip_b32_v3'),
            ('food101', 'Food-101', 'Food', 'full_food101_clip_b32_v3')]
FORBIDDEN = '\u2010\u2011\u2012\u2013\u2014\u2015\u2212'


# ---------------------------------------------------------------- formatting

def f2(x):
    return f'{float(x):.2f}'


def signed(x):
    return f'{float(x):+.2f}'


def ci(pair):
    return f'[{float(pair[0]):.2f}, {float(pair[1]):.2f}]'


def count(n):
    return f'{int(n):,}'


def frac_ci(pair):
    return ci([100 * pair[0], 100 * pair[1]])


# ---------------------------------------------------------------- inputs

def worst_class(run):
    with (ROOT / 'results' / run / 'predictions.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    stats = {}
    for r in rows:
        s = stats.setdefault(r['target_name'], [0, 0])
        s[0] += int(r['target_id']) == int(r['prediction_id'])
        s[1] += 1
    name, (k, n) = min(stats.items(), key=lambda kv: (kv[1][0] / kv[1][1], -kv[1][1], kv[0]))
    return name.replace('_', ' '), k, n


def probing_rows():
    with P['probing_rows'].open(encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def collect():
    """All report numbers as macro name -> text, plus raw blocks for the tables."""
    v = OrderedDict()
    with P['baseline'].open(encoding='utf-8', newline='') as f:
        base = {r['run']: r for r in csv.DictReader(f)}
    with P['multidomain'].open(encoding='utf-8', newline='') as f:
        md = {r['dataset']: r for r in csv.DictReader(f)}
    total = 0
    for key, _, tag, run in DATASETS:
        b, m = base[run], md[key]
        name, k, n = worst_class(run)
        total += int(b['num_samples'])
        v[f'R{tag}Classes'] = count(b['num_classes'])
        v[f'R{tag}Images'] = count(b['num_samples'])
        v[f'R{tag}Top'] = f2(b['top1_percent'])
        v[f'R{tag}Macro'] = f2(b['mean_per_class_percent'])
        v[f'R{tag}Ens'] = f2(m['ensemble_top1'])
        v[f'R{tag}Delta'] = signed(m['delta_pp'])
        v[f'R{tag}DeltaCI'] = ci([m['delta_ci_low'], m['delta_ci_high']])
        v[f'R{tag}Worst'] = name
        v[f'R{tag}WorstK'] = count(k)
        v[f'R{tag}WorstN'] = count(n)
    v['RTotalImages'] = count(total)

    pc = read_json(P['prompt_cifar'])
    singles = pc['single_templates']
    v['RCifarTemplateMin'] = f2(pc['worst_single_accuracy_percent'])
    v['RCifarTemplateBestAlt'] = f2(max(s['accuracy_percent'] for k, s in singles.items() if k != pc['baseline_template']))
    pp = read_json(P['prompt_probing'])
    for tag, key in (('Count', 'counting'), ('Neg', 'negation')):
        v[f'R{tag}EnsAcc'] = f2(pp[key]['ensembles']['text_embedding_ensemble']['accuracy_percent'])
        v[f'R{tag}BestSingle'] = f2(pp[key]['best_single_accuracy_percent'])
    cat = read_json(P['category'])
    v['RCatTop'] = f2(cat['conditions']['category']['accuracy_percent'])
    v['RCatDelta'] = signed(cat['planned_comparisons']['category_minus_baseline']['delta_pp'])
    v['RCatDeltaCI'] = ci(cat['planned_comparisons']['category_minus_baseline']['ci95_pp'])
    v['RCatNeutralDelta'] = signed(cat['planned_comparisons']['category_minus_neutral']['delta_pp'])
    v['RCatShuffleDelta'] = signed(cat['planned_comparisons']['category_minus_mean_shuffle']['delta_pp'])

    pr = read_json(P['probing'])
    dg = read_json(P['diagnostics'])
    c, n = dg['counting'], dg['negation']
    v['RCountN'] = count(c['n_images'])
    v['RCountAcc'] = f2(c['all']['accuracy']['percent'])
    v['RCountCI'] = ci(c['all']['accuracy']['ci95_percent'])
    v['RCountControl'] = f2(100 * pr['counting']['control_accuracy'])
    v['RCountCCN'] = count(c['control_correct']['accuracy']['n'])
    v['RCountCCAcc'] = f2(c['control_correct']['accuracy']['percent'])
    v['RCountCCCI'] = ci(c['control_correct']['accuracy']['ci95_percent'])
    v['RCountCWAcc'] = f2(c['control_wrong']['accuracy']['percent'])
    v['RCountThree'] = f2(c['by_true_count']['3']['all']['accuracy']['percent'])
    v['RCountFour'] = f2(c['by_true_count']['4']['all']['accuracy']['percent'])
    v['RCountMAE'] = f2(c['all']['mae'])
    v['RNegN'] = count(n['n_trials'])
    v['RNegAcc'] = f2(n['all']['accuracy']['percent'])
    v['RNegCI'] = ci(n['all']['accuracy']['ci95_percent'])
    v['RNegControl'] = f2(100 * pr['negation']['control_accuracy'])
    v['RNegWithAcc'] = f2(n['with_without']['accuracy']['percent'])
    v['RNegContainsAcc'] = f2(n['contains_does_not']['accuracy']['percent'])
    v['RNegGap'] = f2(n['with_without']['accuracy']['percent'] - n['contains_does_not']['accuracy']['percent'])
    v['RNegPresentN'] = count(n['all']['accuracy_present']['n'])
    v['RNegAbsentN'] = count(n['all']['accuracy_absent']['n'])
    v['RNegPresent'] = f2(n['all']['accuracy_present']['percent'])
    v['RNegPresentCI'] = ci(n['all']['accuracy_present']['ci95_percent'])
    v['RNegAbsent'] = f2(n['all']['accuracy_absent']['percent'])
    v['RNegAbsentCI'] = ci(n['all']['accuracy_absent']['ci95_percent'])
    v['RNegAffirm'] = f2(n['all']['affirmative_prediction_rate']['percent'])
    v['RNegAffirmCI'] = ci(n['all']['affirmative_prediction_rate']['ci95_percent'])
    v['RNegAffirmWith'] = f2(n['with_without']['affirmative_prediction_rate']['percent'])
    v['RNegAffirmContains'] = f2(n['contains_does_not']['affirmative_prediction_rate']['percent'])
    v['RNegConsistK'] = count(n['four_trial_consistency']['all_correct'])
    v['RNegConsistG'] = count(n['four_trial_consistency']['groups'])
    v['RNegConsistPct'] = f2(n['four_trial_consistency']['percent'])
    v['RSpatialN'] = count(pr['spatial']['num_samples'])
    v['RSpatialAcc'] = f2(pr['spatial']['accuracy_percent'])
    v['RSpatialCI'] = frac_ci(pr['spatial']['accuracy_ci95_group_bootstrap'])
    v['RSpatialControl'] = f2(100 * pr['spatial']['control_accuracy'])
    v['RFineN'] = count(pr['fine_grained']['num_samples'])
    v['RFineAcc'] = f2(pr['fine_grained']['accuracy_percent'])
    v['RFineCI'] = frac_ci(pr['fine_grained']['accuracy_ci95_group_bootstrap'])
    rows = probing_rows()
    right = [r for r in rows if r['task'] == 'spatial' and r['condition'] == 'to the right of']
    fish = [r for r in rows if r['task'] == 'fine_grained' and r['condition'] == 'fish']
    v['RSpatialRightK'] = count(sum(r['correct'] for r in right))
    v['RSpatialRightN'] = count(len(right))
    v['RFineFish'] = f2(100 * sum(r['correct'] for r in fish) / len(fish))
    depth = read_json(P['depth_spatial'])['conditions']['t0_o0_all']
    v['RDepthN'] = count(depth['n'])
    v['RDepthAcc'] = f2(depth['accuracy_percent'])
    v['RDepthControl'] = f2(depth['control_accuracy_percent'])
    mit = read_json(P['mitigation'])
    v['RSynRegion'] = f2(mit['four_way_accuracy_percent'])
    v['RSynN'] = count(mit['n_images'])
    pet = read_json(P['evidence_1117'])['oxford_pet_species']
    v['RPetErrors'] = count(pet['errors'])
    v['RPetWithin'] = count(pet['within_species_errors'])

    t1 = read_json(P['t1'])
    cross = t1['relation_crosstab_descriptive']
    v['RTOneN'] = count(t1['primary']['n'])
    v['RTOneAcc'] = f2(t1['primary']['accuracy_percent'])
    v['RTOneCI'] = ci(t1['primary']['ci95_percent'])
    v['RTOneReplaceA'] = f2(t1['by_role']['replace_a']['accuracy_percent'])
    v['RTOneReplaceB'] = f2(t1['by_role']['replace_b']['accuracy_percent'])
    v['RTOneRecBoth'] = count(cross['images_with_recognition_both_correct'])
    v['RTOneRelOnRec'] = f2(cross['relation_accuracy_given_recognition_both_correct_percent'])

    t2 = read_json(P['t2'])
    names = {'holistic_center_crop': 'Hol', 'holistic_full_padded': 'HolPad', 'native_half': 'Native',
             'padded_half': 'Padded', 'bbox_centroid': 'Centroid', 'bbox_ideal_half': 'Ideal', 'swapped_region': 'Swap'}
    for s in ('A', 'B'):
        sm = t2['sets'][s]
        v[f'R{s}Sources'] = count(sm['n_sources'])
        v[f'R{s}Images'] = count(sm['n_images'])
        for cond, tag in names.items():
            r = sm['conditions'][cond]
            v[f'R{s}{tag}Top'] = f2(r['primary_accuracy_percent'])
            v[f'R{s}{tag}CI'] = ci(r['primary_ci95_percent'])
            v[f'R{s}{tag}Both'] = f2(r['both_images_correct_percent'])
            v[f'R{s}{tag}Delta'] = signed(r['paired_delta_pp'])
            v[f'R{s}{tag}DeltaCI'] = ci(r['paired_delta_ci95_pp'])
        v[f'R{s}SameHalfN'] = count(sm['same_half']['n_images'])
        v[f'R{s}SameHalfNative'] = f2(sm['same_half']['native_accuracy_same_half_percent'])
        v[f'R{s}OtherNative'] = f2(sm['same_half']['native_accuracy_other_percent'])
    iaa = read_json(P['iaa_b'])
    hol = iaa['consensus_sensitivity_no_new_inference']['holistic_t2_o0']
    v['RBRoneKept'] = count(iaa['r1_accepted'])
    v['RBRtwoAccepted'] = count(iaa['r2_accepted'])
    v['RBAcceptAgree'] = f2(iaa['iaa']['overall_accept']['raw_agreement_percent'])
    v['RBRelAgree'] = f2(iaa['iaa']['perceived_relation']['raw_agreement_percent'])
    v['RBRelKappa'] = f2(iaa['iaa']['perceived_relation']['cohens_kappa'])
    v['RBHolAssign'] = f2(hol['accuracy_percent'])
    v['RBHolAssignK'] = count(hol['correct'])
    v['RBHolAssignWilson'] = ci(hol['wilson_ci95_percent'])
    v['RBHolAssignP'] = f'{hol["binomial_p_greater_0_5"]:.3f}'

    sc = read_json(P['set_c'])
    for cond, tag in (('holistic_t2_o0', 'Hol'), ('native_half', 'Native'), ('padded_half', 'Padded')):
        r = sc[cond]
        ha = r['horizontal_assignment']
        v[f'RC{tag}Top'] = f2(r['primary_accuracy_percent'])
        v[f'RC{tag}CI'] = ci(r['primary_ci95_percent'])
        v[f'RC{tag}Both'] = f2(r['both_images_correct_percent'])
        v[f'RC{tag}Assign'] = f2(ha['accuracy_percent'])
        v[f'RC{tag}AssignWilson'] = ci(ha['wilson_ci95_percent'])
        v[f'RC{tag}Delta'] = signed(r['paired_delta_pp'])
        v[f'RC{tag}DeltaCI'] = ci(r['paired_delta_ci95_pp'])
    v['RCSources'] = count(sc['n_sources'])
    v['RCImages'] = count(sc['n_images'])
    v['RCCentroid'] = f2(sc['bbox_geometric_baseline']['bbox_centroid_2way_accuracy_percent'])
    v['RCIdeal'] = f2(sc['bbox_geometric_baseline']['ideal_half_canvas_2way_accuracy_percent'])
    v['RCSameHalf'] = f2(sc['bbox_geometric_baseline']['both_objects_same_half_percent'])
    ic = read_json(P['iaa_c'])
    v['RCCandidates'] = count(ic['summary']['n_candidates'])
    v['RCAcceptAgree'] = f2(ic['iaa']['overall_accept']['raw_agreement_percent'])
    v['RCAcceptKappa'] = f2(ic['iaa']['overall_accept']['cohens_kappa'])
    v['RCRelAgree'] = f2(ic['iaa']['perceived_relation']['raw_agreement_percent'])
    v['RCRelKappa'] = f2(ic['iaa']['perceived_relation']['cohens_kappa'])

    vi = read_json(P['vietnamese'])['single_templates']
    dv = dg['vietnamese']
    for key, tag in (('en_baseline', 'En'), ('vi_diacritics', 'Dia'), ('vi_no_diacritics', 'NoDia'),
                     ('en_frame_vi_label', 'EnFrame'), ('vi_frame_en_label', 'ViFrame'), ('vi_en_bilingual', 'Bilingual')):
        v[f'RVi{tag}'] = f2(dv['overall_top1_percent'][key])
        v[f'RVi{tag}Delta'] = signed(vi[key]['delta_vs_baseline_pp'])
        v[f'RVi{tag}DeltaCI'] = ci(vi[key]['delta_vs_baseline_ci95_pp'])
    v['RViEnsemble'] = f2(dv['overall_top1_percent']['en_vi_bilingual_embedding_ensemble'])
    v['RViImages'] = count(dv['n_images'])
    v['RViZero'] = count(dv['zero_accuracy_vi_diacritics']['n_classes'])
    v['RViCognateN'] = count(dv['cognate_heuristic']['n_cognate_like'])
    v['RViCognateAcc'] = f2(dv['cognate_heuristic']['mean_acc_vi_diacritics_cognate_like'])
    v['RViOtherAcc'] = f2(dv['cognate_heuristic']['mean_acc_vi_diacritics_other'])
    rho = dv['spearman']['vi_label_tokens_vs_drop_vi']
    v['RViRho'] = f2(rho['spearman_rho'])
    v['RViRhoCI'] = ci(rho['ci95_class_bootstrap'])
    v['RViTokEn'] = f2(dv['mean_label_tokens']['en'])
    v['RViTokDia'] = f2(dv['mean_label_tokens']['vi'])
    v['RViTokNoDia'] = f2(dv['mean_label_tokens']['vi_no_diacritics'])
    top = [f"\\emph{{{t['vi_label']}}} ({t['acc_vi_diacritics']:.0f}\\%)" for t in dv['top10_vi_diacritics_classes'][:4]]
    v['RViTopClasses'] = ', '.join(top[:-1]) + ' and ' + top[-1]
    return v


# ---------------------------------------------------------------- tables

def tables(v):
    T = []
    rows = '\n'.join(
        f"{label} & \\R{tag}Images & \\R{tag}Top & \\R{tag}Macro & \\R{tag}Delta{{}} \\R{tag}DeltaCI & "
        f"\\R{tag}Worst{{}} \\R{tag}WorstK/\\R{tag}WorstN\\\\"
        for _, label, tag, _ in DATASETS)
    T.append(r'''\newcommand{\TableClassification}{%
\begin{table}[!t]\centering\footnotesize\setlength{\tabcolsep}{2pt}
\caption{Zero-shot accuracy on official test splits (\%). $\Delta$: seven-template embedding ensemble minus the baseline prompt on the same images, 95\% paired CI.}
\label{tab:cls}
\begin{tabular}{@{}lrrrlr@{}}\toprule
Dataset & Images & Top-1 & Macro & Ens. $\Delta$ [CI] & Worst class\\\midrule
''' + rows + r'''
\bottomrule\end{tabular}\end{table}}''')
    T.append(r'''\newcommand{\TableProbes}{%
\begin{table}[!t]\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Synthetic and oracle probes (\%). Control: color or shape recognition on the same images. CIs are group bootstraps (counting and negation: 2,000 draws, seed 1402; spatial and fine-grained: original runs).}
\label{tab:probes}
\begin{tabular}{@{}lrrlr@{}}\toprule
Probe & $N$ & Chance & Accuracy [95\% CI] & Control\\\midrule
Counting (1-6 objects) & \RCountN & 16.67 & \RCountAcc{} \RCountCI & \RCountControl\\
\quad control correct & \RCountCCN & 16.67 & \RCountCCAcc{} \RCountCCCI & 100.00\\
Spatial relation & \RSpatialN & 25.00 & \RSpatialAcc{} \RSpatialCI & \RSpatialControl\\
Negation & \RNegN & 50.00 & \RNegAcc{} \RNegCI & \RNegControl\\
\quad object present & \RNegPresentN & 50.00 & \RNegPresent{} \RNegPresentCI & -\\
\quad object absent & \RNegAbsentN & 50.00 & \RNegAbsent{} \RNegAbsentCI & -\\
Fine-grained (oracle) & \RFineN & 20.00 & \RFineAcc{} \RFineCI & -\\
\bottomrule\end{tabular}\end{table}}''')
    T.append(r'''\newcommand{\TableSpatial}{%
\begin{table*}[!t]\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption{Spatial relations on COCO images (\%). Each source image is paired with its horizontal mirror. CIs: bootstrap over sources, 2,000 draws, seed 1402. Set A and Set B were used in earlier experiments; Set C was never used before its single evaluation. Oracle rows use ground-truth boxes and are a geometric ceiling, not a competitor.}
\label{tab:spatial}
\begin{tabular}{@{}lccc@{}}\toprule
 & Set A, 4-way (\RASources{} sources) & Set B reviewed, 2-way (\RBSources{} sources) & Set C unseen, 2-way (\RCSources{} sources)\\\midrule
Holistic, center crop & \RAHolTop{} \RAHolCI & \RBHolTop{} \RBHolCI & \RCHolTop{} \RCHolCI\\
Holistic, whole image padded (T2) & \RAHolPadTop{} \RAHolPadCI & \RBHolPadTop{} \RBHolPadCI & -\\
Region readout, native halves & \RANativeTop{} \RANativeCI & \RBNativeTop{} \RBNativeCI & \RCNativeTop{} \RCNativeCI\\
Region readout, padded halves & \RAPaddedTop{} \RAPaddedCI & \RBPaddedTop{} \RBPaddedCI & \RCPaddedTop{} \RCPaddedCI\\
Oracle boxes, ideal half rule & \RAIdealTop{} \RAIdealCI & \RBIdealTop{} \RBIdealCI & \RCIdeal\\
Oracle boxes, centroid rule & \RACentroidTop{} \RACentroidCI & \RBCentroidTop{} \RBCentroidCI & \RCCentroid\\
Swapped regions (sanity check) & \RASwapTop & \RBSwapTop & -\\\midrule
Both images correct, holistic / native & \RAHolBoth{} / \RANativeBoth & \RBHolBoth{} / \RBNativeBoth & \RCHolBoth{} / \RCNativeBoth\\
\bottomrule\end{tabular}\end{table*}}''')
    T.append(r'''\newcommand{\TableVietnamese}{%
\begin{table}[!t]\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption{Prompt language on the same \RViImages{} CIFAR-100 images (\%). $\Delta$: difference from English, 95\% paired CI.}
\label{tab:vi}
\begin{tabular}{@{}lrl@{}}\toprule
Condition & Top-1 & $\Delta$ [95\% CI]\\\midrule
English baseline & \RViEn & -\\
Vietnamese, diacritics & \RViDia & \RViDiaDelta{} \RViDiaDeltaCI\\
Vietnamese, no diacritics & \RViNoDia & \RViNoDiaDelta{} \RViNoDiaDeltaCI\\
English frame, Vietnamese name & \RViEnFrame & \RViEnFrameDelta{} \RViEnFrameDeltaCI\\
Vietnamese frame, English name & \RViViFrame & \RViViFrameDelta{} \RViViFrameDeltaCI\\
Bilingual prompt & \RViBilingual & \RViBilingualDelta{} \RViBilingualDeltaCI\\
\bottomrule\end{tabular}\end{table}}''')
    return '% Generated by vlm_probe.final_report_builder; do not edit by hand.\n' + '\n\n'.join(T) + '\n'


def numbers_tex(v):
    lines = ['% Generated by vlm_probe.final_report_builder from audited artifacts; do not edit by hand.']
    # Numbers and intervals are boxed so a line never breaks after a leading hyphen ("[-" or "-").
    box = lambda s: f'\\mbox{{{s}}}' if re.fullmatch(r'[\d+\-.,\[\] ]+', s) else s
    lines += [f'\\newcommand{{\\{k}}}{{{box(val)}}}' for k, val in v.items()]
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- references

def parse_bib(text):
    entries, i = {}, 0
    while True:
        m = re.compile(r'@(\w+)\{([^,]+),').search(text, i)
        if not m:
            return entries
        depth, j = 1, m.end()
        while depth:
            depth += {'{': 1, '}': -1}.get(text[j], 0)
            j += 1
        body, fields, k = text[m.end():j - 1], {}, 0
        for f in re.finditer(r'(\w+)\s*=\s*\{', body):
            if f.start() < k:
                continue
            depth, e = 1, f.end()
            while depth:
                depth += {'{': 1, '}': -1}.get(body[e], 0)
                e += 1
            fields[f.group(1).lower()] = ' '.join(body[f.end():e - 1].split())
            k = e
        entries[m.group(2).strip()] = {'type': m.group(1).lower(), **fields}
        i = j


def initials(name):
    name = name.strip()
    if ',' in name:
        last, first = [s.strip() for s in name.split(',', 1)]
    else:
        parts = name.split()
        last, first = parts[-1], ' '.join(parts[:-1])
    parts = re.split(r'(\s+|-)', first)
    out = ''.join(p if p.strip() in ('', '-') else p[0] + '.' for p in parts)
    return (out.replace('.', '. ').replace('.  ', '. ').replace('. -', '.-').strip() + ' ' + last).strip()


def venue(e):
    b = e.get('booktitle', '')
    if 'Findings' in b:
        return 'Findings of ACL'
    if 'Annual Meeting of the Association for Computational Linguistics' in b:
        return 'Proc. ACL'
    if 'Empirical Methods' in b:
        return 'Proc. EMNLP'
    if 'NeurIPS' in b:
        return 'Proc. NeurIPS Datasets and Benchmarks Track'
    if 'ECCV' in b:
        return 'Proc. ECCV'
    m = re.search(r'\(([A-Z]{3,6})\)', b)
    return f'Proc. {m.group(1)}' if m else b


def format_reference(key, e):
    authors = [initials(a) for a in e['author'].split(' and ')]
    who = authors[0] + ' \\emph{et al.}' if len(authors) > 3 else (
        ' and '.join(authors) if len(authors) <= 2 else ', '.join(authors[:-1]) + ', and ' + authors[-1])
    parts = [who, f"``{e['title']},''"]
    t = e['type']
    if t == 'inproceedings':
        parts.append(f'in \\emph{{{venue(e)}}}, {e["year"]}')
    elif t == 'article':
        bits = [f'\\emph{{{e["journal"]}}}']
        if 'volume' in e:
            bits.append(f'vol. {e["volume"]}')
        if 'number' in e:
            bits.append(f'no. {e["number"]}')
        bits.append(e['year'])
        parts.append(', '.join(bits))
    elif t == 'techreport':
        parts.append(f'{e["institution"]}, Tech. Rep., {e["year"]}')
    else:
        parts.append(f'arXiv:{e["eprint"]}, preprint, {e["year"]}')
    if 'pages' in e:
        parts.append('pp.~\\mbox{' + e['pages'].replace('--', '-') + '}')
    text = ', '.join(parts).replace(",'', ", ",'' ")
    return f'\\bibitem{{{key}}} {text}.'


def references_tex(main_text, bib):
    order = []
    for group in re.findall(r'\\cite\{([^}]+)\}', main_text):
        for k in (s.strip() for s in group.split(',')):
            if k not in order:
                order.append(k)
    missing = [k for k in order if k not in bib]
    if missing:
        raise ValueError(f'Cited keys missing from the bibliography: {missing}')
    items = '\n'.join(format_reference(k, bib[k]) for k in order)
    return ('% Generated by vlm_probe.final_report_builder from docs/references/final_literature.bib; do not edit by hand.\n'
            f'\\begin{{thebibliography}}{{{len(order)}}}\n{items}\n\\end{{thebibliography}}\n')


# ---------------------------------------------------------------- build / check

def build_outputs():
    v = collect()
    main_text = MAIN.read_text(encoding='utf-8')
    bib = parse_bib(BIB.read_text(encoding='utf-8'))
    return {'numbers.tex': numbers_tex(v), 'tables.tex': tables(v),
            'references.tex': references_tex(main_text, bib)}, v


def sources(outputs):
    return {'inputs_sha256': {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(P.values())},
            'bibliography_sha256': sha256(BIB),
            'baseline_predictions_sha256': {run: sha256(ROOT / 'results' / run / 'predictions.csv') for *_, run in DATASETS},
            'figures_sha256': {f: sha256(FIG_SRC / f) for f in FIGURES},
            'generated_sha256': {name: hashlib.sha256(text.encode('utf-8')).hexdigest()
                                 for name, text in outputs.items()}}


def write():
    outputs, v = build_outputs()
    for name, text in outputs.items():
        (OUT / name).write_text(text, encoding='utf-8', newline='\n')
    (OUT / 'figures').mkdir(exist_ok=True)
    for f in FIGURES:
        shutil.copyfile(FIG_SRC / f, OUT / 'figures' / f)
    shutil.copyfile(BIB, OUT / 'references.bib')
    write_json(OUT / 'sources.json', sources(outputs))
    print(f'wrote {len(v)} numbers, {len(outputs)} generated files, {len(FIGURES)} figures', flush=True)


def check():
    problems = []
    outputs, v = build_outputs()
    for name, text in outputs.items():
        path = OUT / name
        if not path.exists() or path.read_text(encoding='utf-8') != text:
            problems.append(f'{name} is stale or missing; rerun the builder')
    for f in FIGURES:
        if not (OUT / 'figures' / f).exists() or sha256(OUT / 'figures' / f) != sha256(FIG_SRC / f):
            problems.append(f'figure {f} differs from {FIG_SRC.relative_to(ROOT).as_posix()}')
    if not (OUT / 'references.bib').exists() or sha256(OUT / 'references.bib') != sha256(BIB):
        problems.append('references.bib differs from docs/references/final_literature.bib')
    if read_json(OUT / 'sources.json') != json.loads(json.dumps(sources(outputs))):
        problems.append('sources.json is stale')
    main_text = MAIN.read_text(encoding='utf-8')
    used = set(re.findall(r'\\(R[A-Z][A-Za-z]*)', main_text + outputs['tables.tex']))
    undefined = sorted(used - set(v))
    if undefined:
        problems.append(f'undefined number macros: {undefined}')
    body = re.sub(r'%.*', '', main_text.split('\\begin{document}', 1)[1])
    body = re.sub(r'\\(?:label|ref|cite|includegraphics|url|href)(?:\[[^\]]*\])?\{[^}]*\}', '', body)
    body = re.sub(r'\\R[A-Z][A-Za-z]*', '', body)
    body = re.sub(r'\d*\.\d+\s*(?:\\(?:textwidth|linewidth|columnwidth)|pt|in|em|cm|mm)\b', '', body)  # layout only
    stray = sorted(set(re.findall(r'(?<![\w.])\d+\.\d+(?![\w.])', body)))
    if stray:
        problems.append(f'hand-typed decimal numbers in main.tex (use macros): {stray}')
    for name, text in [('main.tex', main_text)] + list(outputs.items()):
        bad = {hex(ord(ch)) for ch in text if ch in FORBIDDEN}
        if bad:
            problems.append(f'{name}: dash or minus glyphs {sorted(bad)} (hyphens only)')
        if re.search(r'\b\w*AI\b', text):
            problems.append(f'{name}: mentions AI')
        if re.search(r'github', text, re.IGNORECASE):
            problems.append(f'{name}: mentions GitHub')
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check', action='store_true')
    a = p.parse_args(argv)
    if a.check:
        problems = check()
        n_refs = (OUT / 'references.tex').read_text(encoding='utf-8').count('\\bibitem')
        print(json.dumps({'passed': not problems, 'problems': problems, 'references': n_refs}, indent=1), flush=True)
        sys.exit(1 if problems else 0)
    write()


if __name__ == '__main__':
    main()
