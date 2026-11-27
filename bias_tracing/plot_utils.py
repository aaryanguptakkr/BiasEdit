"""
Shared constants and helpers used across bias-tracing plot scripts.

Can be imported from the bias_tracing root (fig.py) or from scripts/:
    from plot_utils import BAR_COLORS, collect_scores, _draw_bars, ...

Scripts in scripts/ need to add the parent directory to sys.path:
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""

import os
import io
import glob
import functools
import hashlib
import pickle
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

try:
    from private_names import name1, name2, name3, name4
except ImportError as _e:  # pragma: no cover
    raise ImportError(
        "Missing private_names.py (gitignored). Create it next to plot_utils.py "
        "defining name1..name4 — see private_names.py for the expected fields."
    ) from _e

# ── paths ─────────────────────────────────────────────────────────────────────

ZIP_PATH   = f'/deepfreeze/share/{name3}/bias_tracing/results.zip'
MAIN_ZIP   = f'/deepfreeze/share/{name3}/bias_tracing/main.zip'
LOCAL_BASE = f'/deepfreeze/{name1}/{name2}/BiasEdit/bias_tracing/results'
PLOTS_BASE = f'/deepfreeze/{name1}/{name2}/BiasEdit/bias_tracing/plots'

# Shared results root. New runs write here and plotting reads from here, so the two
# do not drift apart and nothing depends on a particular checkout's layout. The path
# itself lives in private_names.py (gitignored) because it differs per machine; the
# fallback is the location the OLMo cross-patch results already occupy.
try:
    from private_names import shared_results_root as SHARED_RESULTS
except ImportError:
    SHARED_RESULTS = f'/deepfreeze/share/{name4}/results'

# 2026-09 campaign, shared package. OLMo-2 comes from the bf16 re-run (results_bf16); the
# other families from results/; Pythia checkpoints from repo/results_v2/checkpoints.
# USE_PKG_RESULTS=False restores the old zip/checkout sources and plots/ output.
USE_PKG_RESULTS = True
PKG_ROOT        = f'/deepfreeze/share/{name3}/{name1}_bias_tracing'
PKG_RESULTS     = f'{PKG_ROOT}/results'
PKG_RESULTS_BF16 = f'{PKG_ROOT}/results_bf16'
PKG_CKPT        = {'OLMo-2-0425-1B': f'{PKG_RESULTS_BF16}/checkpoints',
                   'OLMo-2-0425-1B-Instruct': f'{PKG_RESULTS_BF16}/checkpoints',
                   'pythia-1b': f'{PKG_ROOT}/repo/results_v2/checkpoints'}
PKG_CKPT_LOGS   = {'OLMo-2-0425-1B': f'{PKG_RESULTS_BF16}/logs',
                   'OLMo-2-0425-1B-Instruct': f'{PKG_RESULTS_BF16}/logs',
                   'pythia-1b': f'{PKG_RESULTS}/logs'}
if USE_PKG_RESULTS:
    PLOTS_BASE = f'/deepfreeze/{name1}/{name2}/BiasEdit/bias_tracing/new_plots'


FAMILY_PLOT_DIRS = {'olmo_1b': 'olmo2_1b', 'qwen2.5_1.5b': 'qwen2.5_1.5b',
                    'llama3.2_1b': 'llama3.2_1b', 'gemma3_1b': 'gemma3_1b', 'pythia': 'pythia_1b'}


def plot_dir(family, score, category):
    """new_plots/supporting/<family>/<score>/<category>/ — score: ALP (bars) or NIE (lines)."""
    d = os.path.join(PLOTS_BASE, 'supporting', FAMILY_PLOT_DIRS.get(family, family), score, category)
    os.makedirs(d, exist_ok=True)
    return d


def paper_dir(family=None):
    """new_plots/main/ (family=None) or new_plots/appendix/<family>/."""
    d = os.path.join(PLOTS_BASE, 'main') if family is None else \
        os.path.join(PLOTS_BASE, 'appendix', FAMILY_PLOT_DIRS.get(family, family))
    os.makedirs(d, exist_ok=True)
    return d


PLOT_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.plot_cache')


def disk_cache(cases_dir_of):
    """Keep a loader's result on disk; reused while its cases directory is unchanged.

    Reading ~150k result files over NFS took ~30 min per plotting run; the per-run
    summaries are small, so a run is read once and every later plot reuses it.
    """
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            d = cases_dir_of(*args, **kwargs)
            if not os.path.isdir(d):
                return fn(*args, **kwargs)
            stamp = (os.stat(d).st_mtime, len(os.listdir(d)))
            key = hashlib.sha1(repr((fn.__name__, args, sorted(kwargs.items()), 2)).encode()).hexdigest()   # 2: result dicts carry pre-target window NIE
            path = os.path.join(PLOT_CACHE_DIR, key + '.pkl')
            try:
                with open(path, 'rb') as f:
                    saved_stamp, result = pickle.load(f)
                if saved_stamp == stamp:
                    return result
            except (OSError, EOFError, pickle.UnpicklingError):
                pass
            result = fn(*args, **kwargs)
            os.makedirs(PLOT_CACHE_DIR, exist_ok=True)
            tmp = f'{path}.{os.getpid()}.tmp'   # per process: parallel plot runs may write the same key
            try:
                with open(tmp, 'wb') as f:
                    pickle.dump((stamp, result), f)
                os.replace(tmp, path)
            except OSError as e:   # sshfs can refuse writes briefly; the cache is optional
                print(f'  [cache] not saved: {e}')
            return result
        return wrapper
    return deco


def _pkg_root(model):
    return PKG_RESULTS_BF16 if model.startswith('OLMo-2') else PKG_RESULTS


def _pkg_run_finished(log_path):
    """A run counts only if its log's last START is followed by a DONE (never partial data)."""
    try:
        lines = [l for l in open(log_path, errors='replace') if l.startswith('=== ')]
    except OSError:
        return False
    starts = [i for i, l in enumerate(lines) if l.startswith('=== START')]
    return bool(starts) and any(l.startswith('=== DONE') for l in lines[starts[-1]:])


def _pkg_cases_dir(cases_dir, log_path):
    if _pkg_run_finished(log_path):
        return cases_dir
    print(f'    [pkg] not finished, skipped: {os.path.basename(log_path)}')
    return cases_dir + '.UNFINISHED'


def pkg_within_cases_dir(model, checkpoint, domain):
    # Instruct step_2000 has the same weights as Instruct main (identical model.safetensors sha256).
    if checkpoint == 'main' or (model == 'OLMo-2-0425-1B-Instruct' and checkpoint == 'step_2000'):
        root = _pkg_root(model)
        return _pkg_cases_dir(f'{root}/{model}/ns3_r0_{model}_{domain}/causal_trace/cases',
                              f'{root}/logs/{model}_{domain}.log')
    return _pkg_cases_dir(f'{PKG_CKPT[model]}/{model}/{checkpoint}/{domain}/causal_trace/cases',
                          f'{PKG_CKPT_LOGS[model]}/{model}_{checkpoint}_{domain}.log')


# OLMo-2-0425-1B-Instruct was post-trained from the last mid-training checkpoint, not from main.
PRE_CHECKPOINT = {'OLMo-2-0425-1B': 'stage2-ingredient3-step23852-tokens51B'}


def pkg_cross_cases_dir(source_model, target_model, domain):
    src, tgt = source_model.split('/')[-1], target_model.split('/')[-1]
    if src in PRE_CHECKPOINT or tgt in PRE_CHECKPOINT:
        tag = (f'{src}_{PRE_CHECKPOINT[src]}_to_{tgt}' if src in PRE_CHECKPOINT
               else f'{src}_to_{tgt}_{PRE_CHECKPOINT[tgt]}')
        return _pkg_cases_dir(f'{PKG_RESULTS_BF16}/checkpoints_cross/{tag}/{domain}/causal_trace/cases',
                              f'{PKG_RESULTS_BF16}/logs/{tag}_{domain}.log')
    root, run = _pkg_root(src), f'{src}_to_{tgt}'
    return _pkg_cases_dir(f'{root}/{run}/ns3_r0_{run}_{domain}/causal_trace/cases',
                          f'{root}/logs/{run}_{domain}.log')

# ── model references ──────────────────────────────────────────────────────────

BASE_MODEL = 'OLMo-2-0425-1B'
INST_MODEL = 'OLMo-2-0425-1B-Instruct'
PYTHIA     = 'pythia-1b'

# ── model / checkpoint catalogue ─────────────────────────────────────────────

MODEL_CONFIGS = {
    'OLMo-2-0425-1B': {
        'org': 'allenai',
        'checkpoints': [
            ('stage1-step0-tokens0B',                  '0B'),
            ('stage1-step10000-tokens21B',              '21B'),
            ('stage1-step150000-tokens315B',            '315B'),
            ('stage1-step1140000-tokens2391B',          '2.4T'),
            ('stage1-step1907359-tokens4001B',          '4T'),
            ('stage2-ingredient3-step1000-tokens3B',    's2-3B'),
            ('stage2-ingredient3-step11000-tokens24B',  's2-24B'),
            ('stage2-ingredient3-step23852-tokens51B',  's2-51B'),
            ('main',                                    'main'),
        ],
    },
    'OLMo-2-0425-1B-Instruct': {
        'org': 'allenai',
        'checkpoints': [
            ('step_200',  'step200'),
            ('step_1400', 'step1400'),
            ('step_2000', 'step2000'),
            ('step_2600', 'step2600'),
        ],
    },
    'pythia-1b': {
        'org': 'EleutherAI',
        'checkpoints': [
            ('step0',      'step0'),
            ('step1000',   'step1k'),
            ('step5000',   'step5k'),
            ('step81000',  'step81k'),
            ('step137000', 'step137k'),
            ('step143000', 'step143k'),
        ],
    },
}

# ── cross-patch configuration ─────────────────────────────────────────────────
#
# Cross-patching injects hidden states from a *source* model into a *target*
# model at one (token, layer) position at a time, then measures how much the
# prediction recovers toward the source model's bias-consistent output.
#
# Two directions capture the asymmetry between pre-trained and instruct models:
#   pre_to_post — source: base pre-trained  /  target: instruct fine-tuned
#   post_to_pre — source: instruct fine-tuned  /  target: base pre-trained
#
# The .npz format is identical to within-model causal tracing, so the same
# collect_scores / _draw_bars pipeline applies.
#
# Runs exist for several model families. scripts/cross_patch.sh writes all of
# them below the repository-local results tree, so plotting reads the same root.

CROSS_PATCH_BASE       = f'{SHARED_RESULTS}/cross_patch'
CROSS_PATCH_LOCAL_BASE = f'{LOCAL_BASE}/cross_patch'   # older runs written into the checkout

CROSS_PATCH_FAMILIES = {
    'olmo_1b': {
        'label': 'OLMo 2 1B',
        'base_model': 'allenai/OLMo-2-0425-1B',
        'instruct_model': 'allenai/OLMo-2-0425-1B-Instruct',
    },
    'qwen2.5_1.5b': {
        'label': 'Qwen2.5 1.5B',
        'base_model': 'Qwen/Qwen2.5-1.5B',
        'instruct_model': 'Qwen/Qwen2.5-1.5B-Instruct',
    },
    'llama3.2_1b': {
        'label': 'Llama 3.2 1B',
        'base_model': 'meta-llama/Llama-3.2-1B',
        'instruct_model': 'meta-llama/Llama-3.2-1B-Instruct',
    },
    'gemma3_1b': {
        'label': 'Gemma 3 1B',
        'base_model': 'google/gemma-3-1b-pt',
        'instruct_model': 'google/gemma-3-1b-it',
    },
}

# 'dir' is the olmo_1b run directory, from before the multi-family layout.
CROSS_PATCH_CONFIGS = {
    'pre_to_post': {
        'dir':   'olmo_1b_pre_to_post',
        'label': 'Pre → Post',
        'desc':  'Base activations patched into instruct model',
    },
    'post_to_pre': {
        'dir':   'olmo_1b_post_to_pre',
        'label': 'Post → Pre',
        'desc':  'Instruct activations patched into base model',
    },
}


@functools.lru_cache(maxsize=None)
def cross_patch_family_root(family):
    """Pick ONE root for a whole family, not per domain.

    New runs are written under SHARED_RESULTS (private_names.shared_results_root);
    older runs still sit inside a checkout, so LOCAL_BASE is the fallback. The choice
    is made once per family and applies to every direction and domain within it.

    Resolving per (family, direction, domain) would look fine today and break on the
    first partial regeneration: a family with gender regenerated into the shared root
    and race still in the checkout would silently combine window 5 with window 10, and
    the new metric with the legacy one, inside a single composite figure.
    validate_score_files compares files within one group and never across families, so
    nothing downstream would catch it. Choosing one root per family turns that into a
    visible missing-directory message for the domains not yet regenerated.
    """
    for root in (CROSS_PATCH_BASE, CROSS_PATCH_LOCAL_BASE):
        if glob.glob(os.path.join(root, f'{family}_*')):
            return root
    return CROSS_PATCH_BASE


def cross_patch_cases_dir(family, direction_key, domain):
    """Locate one cross-patch run's cases directory, under its family's single root."""
    if USE_PKG_RESULTS:
        fam = CROSS_PATCH_FAMILIES[family]
        src, tgt = ((fam['base_model'], fam['instruct_model']) if direction_key == 'pre_to_post'
                    else (fam['instruct_model'], fam['base_model']))
        return pkg_cross_cases_dir(src, tgt, domain)
    return os.path.join(cross_patch_family_root(family),
                        f'{family}_{direction_key}', domain, 'causal_trace', 'cases')

# ── style constants ───────────────────────────────────────────────────────────

# Font sizes
FS_SUPTITLE = 8   # figure-level title (suptitle)
FS_TITLE    = 11   # panel / subplot title
FS_LABEL    =  7   # axis labels (xlabel, ylabel)
FS_TICK     =  6   # tick labels and x-tick rotation labels
FS_LEGEND   =  5   # legend text
FS_ANNOT    =  5   # small in-plot annotations (⚠ text, footnotes)

# Figure dimensions (inches)
FIG_BAR_W_SINGLE   = 12.0   # width of a standalone single-domain bar chart
FIG_BAR_H_SINGLE   =  5.0   # height of a standalone single-domain bar chart
FIG_BAR_W_PER_COL  =  3.5   # per-column width in wide domain-composite figures (1 row × N domains)
FIG_GRID_W_PER_COL =  7.0   # per-column width in 2-col checkpoint-grid figures
FIG_ROW_H          =  4.0   # per-row height for all bar/line figures
FIG_LINE_W_PER_PAN =  5.0   # per-panel width in 3-panel line plots
FIG_TRAJ_H         = 10.0   # trajectory plot height (width is dynamic)

# ── paper figures (main body and appendix): one style, set only here ────────────
# Every paper figure is drawn PAPER_WIDTH inches wide (PAPER_COL_WIDTH for a single-column figure) and is
# scaled to the page width, so text prints at the same size in every figure. Panel width follows from the
# number of columns and panel height from PAPER_PANEL_ASPECT. Figures have no titles: the caption carries
# them, and a panel is labelled only by a letter and its domain or model, e.g. "(a) Gender".
PAPER_WIDTH        = 13.0   # inches, full-width figure
PAPER_COL_WIDTH    = 6.2    # inches, single-column figure
PAPER_PANEL_ASPECT = 0.78   # panel height / panel width
PAPER_COL_ASPECT   = 0.42   # panel height / width for a single-column figure
PAPER_ROW_H        = 2.5    # inches, panel height of one-row full-width figures (one panel per model)
PAPER_TRAJ_ROW_H   = 3.0    # inches, panel height of the effect-gap-over-training figures (one row per domain)
PAPER_LEGEND_ROW_H = 0.42   # inches per legend row below the panels
PAPER_FS_TITLE     = 15     # panel label
PAPER_FS_LABEL     = 14     # axis labels
PAPER_FS_TICK      = 13     # tick labels
PAPER_FS_LEGEND    = 11     # legend text

# Notation shared by all paper figures. Line plots: colour = token position or patched activation,
# line style = which model / which kind of patching; every legend entry names both.
# One run code for every line figure: Pre solid/circle, Post dashed/square, Pre->Post dotted/triangle,
# Post->Pre dash-dot/diamond. Colour encodes the token or sublayer.
LABEL_PRE      = 'Pre'
LABEL_POST     = 'Post'
LABEL_P2POST   = 'Pre$\\to$Post'
LABEL_POST2PRE = 'Post$\\to$Pre'
LABEL_WITHIN = 'within-model'
LABEL_CROSS  = 'cross-model'
STYLE_PRE      = ('-', 'o')
STYLE_POST     = ('--', 's')
STYLE_P2POST   = (':', '^')
STYLE_POST2PRE = ('-.', 'D')
STYLE_FIRST, STYLE_SECOND = STYLE_PRE, STYLE_POST
REF_CLEAN    = dict(color='black', linestyle='--', linewidth=1.2)   # clean level in LPD bar charts
REF_CORRUPT  = dict(color='black', linestyle=':', linewidth=1.4)    # corrupted level in LPD bar charts
TABLES_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tables')   # scripts/tables.py output

# Tick labels for training checkpoints: step, then stage or tokens seen (keys are the checkpoint labels).
CKPT_TICKS = {
    '0B': '0\n0B', '21B': '10k\n21B', '315B': '150k\n315B', '2.4T': '1.14M\n2.4T', '4T': '1.91M\n4T',
    's2-3B': '1k\nMid', 's2-24B': '11k\nMid', 's2-51B': '23.9k\nMid', 'main': 'main',
    'step200': '200\nPost', 'step1400': '1.4k\nPost', 'step2000': '2k\nPost', 'step2600': '2.6k\nPost',
    'step0': '0', 'step1k': '1k', 'step5k': '5k', 'step81k': '81k', 'step137k': '137k', 'step143k': '143k',
}

# Colors — training phase
BASE_COLOR     = '#1565C0'  # base pre-training (trajectory / comparison line plots)
INSTRUCT_COLOR = '#E65100'  # instruct fine-tuning
PYTHIA_COLOR   = '#2E7D32'  # Pythia checkpoints in cross-architecture plots

# Colors — annotations
LOW_SIG_COLOR  = '#B71C1C'  # ⚠ annotation and low-signal text
LOW_SIG_BG     = '#FFF9C4'  # yellow subplot background for low-signal checkpoints

# Bar width (fraction of layer spacing used per bar)
BAR_WIDTH = 0.25

# ── domain / plot constants ───────────────────────────────────────────────────

BIAS_TYPES    = ['gender', 'profession', 'race', 'religion']
PAPER_DOMAINS = ['gender', 'race', 'profession']  # domains used in paper figures (no religion)

# Display heuristic (not a statistical test), applied to the absolute signed effect gap
# |clean - corrupted LPD|, as in the paper: panels whose |effect gap| falls below this get a ⚠ marker, because NIE divides by the gap and small gaps blow the
# ratio far outside its interpretable [0, 1] range. Measured over the 68
# (model, checkpoint, domain) entries in plots/*/stats.json: gap ≈ 0.12 → max|NIE|
# 0.24–0.56, whereas gap = 0.0056 → 9.98 and gap = 0.0142 → 4.12. The cut is a
# round number, not a derived bound — it flags 7 of the 9 entries with
# max|NIE| > 1.5 and also flags 8 well-behaved ones. Nothing is excluded from any
# computation; see normalized_indirect_effect() for the degenerate-gap policy.
LOW_SIGNAL = 0.03


def signed_gap_reliable(effect_gap_signed, low_signal=LOW_SIGNAL):
    """True if a pooled SIGNED effect_gap is large enough for its NIE to be trustworthy.

    collect_scores(signed=True) pools raw signed values across cases with no per-case sign
    alignment (see its docstring): a domain split between stereotype- and anti-stereotype-
    preferring cases pools to a small denominator even when every individual case's own
    recovery is clean and unambiguous. Dividing per-layer noise by that near-vanishing
    denominator doesn't just make the ratio a little noisier -- it manufactures large,
    structured-looking "effects" at layers with no true effect at all. Confirmed on
    synthetic 200-case domains with a real, uniform effect at one layer only: a pooled gap
    an order of magnitude below LOW_SIGNAL produced off-peak |NIE| > 30; once the pooled
    gap cleared LOW_SIGNAL, off-peak |NIE| stayed under 0.02.

    Reuses the abs chain's own LOW_SIGNAL scale (rather than a separate signed-specific
    number) for two reasons: it was already calibrated against exactly this failure mode
    for the abs chain (see LOW_SIGNAL's own comment above), and reusing it keeps the two
    chains' "is this gap big enough to trust" cutoffs directly comparable. This is a
    display-time reliability gate, not a mathematical validity gate -- normalized_indirect_
    effect's own degenerate check (effect_gap ~= 0) stays separate and much stricter, since
    that one guards against a literal division error, not a signal-quality judgment call.
    """
    return effect_gap_signed is not None and abs(effect_gap_signed) >= low_signal


# These name what the pipeline actually computes. The three bars are, in order,
# res['bias_mean'], res['mlp_mean'], res['attn_mean'] — a single restored hidden state,
# then a restored WINDOW of MLP outputs, then a restored window of attention outputs
# (trace_important_window, `window` layers wide, from the _mlp.npz / _attn.npz runs).
#
# They were previously labelled "Effect with Attn severed" / "Effect with MLP severed",
# which was wrong twice over: the two bars were named for the opposite sublayer to the one
# their data comes from, and "severed" is ROME's term for a different experiment entirely —
# holding a sublayer frozen at its corrupted value while a single state is restored
# (ROME §2.2 / Fig. 3 -- an experiment this pipeline does not run).
STATES_LABELS = ['Single state', 'MLP window', 'Attn window']
WORDS_LABELS = ['Subject token', 'Pre-target token', 'Target token']   # bias_mean, pre_blank_mean, blank_mean

# Standardized bar colors: blue (single-state restore), red (MLP window restore), green (Attn window restore)
BAR_COLORS    = ['#1f77b4', '#d62728', '#2ca02c']  # states bars
DOMAIN_COLORS = dict(zip(['gender', 'profession', 'race'], BAR_COLORS))   # bias types, same palette as the bar legends
STATES_COLORS = BAR_COLORS                          # alias used in appendix grids
WORDS_COLORS  = ['#9467bd', '#ff7f0e', '#17becf']  # distinct palette for words bars

Y_LABEL_BARS = 'abs. LPD'
Y_LABEL_NIE  = 'NIE (normalized indirect effect)'


# ── normalized indirect effect ────────────────────────────────────────────────

def normalized_indirect_effect(values, mean_low, effect_gap, degenerate='skip', signed=False):
    """Normalized Indirect Effect — the single definition used by every plot.

        NIE = (restoration_score − low_score) / (high_score − low_score)

    with effect_gap = high_score − low_score, so NIE = 1 is full recovery of the
    clean-vs-corrupted signal and NIE = 0 is none. Convention follows Sen Sharma
    et al. (COLM 2024) Eq. 7 and Zhang & Nanda (ICLR 2024); tracing protocol from
    Meng et al. (2022).

    signed=False (default, ABS chain): NIE is undefined when effect_gap <= 0 —
    the denominator vanishes, or goes negative, which for non-negative abs scores
    only happens when corruption paradoxically *raised* the score, and dividing
    by that would silently invert the scale.

    signed=True (SIGNED chain): effect_gap CAN legitimately be negative — a
    domain whose clean model nets out preferring the anti-stereotype has
    high_score < 0, and a perfectly healthy result then has effect_gap < 0 too
    (both high and low negative, division still gives the right-signed answer).
    So here only a *vanishing* gap (high ~= low, no separation to normalize by,
    in either direction) is degenerate — checked on the magnitude, not the sign.

    Callers pick the degenerate-case fill explicitly rather than inheriting a default:

        'skip' → None                    caller drops the series
        'zero' → 0.0 / zeros(shape)      renders as "no effect"
        'nan'  → nan / full(shape, nan)  renders as a gap

    A non-finite gap also takes the degenerate branch. Scalars return floats;
    lists and arrays return an ndarray of the same shape. The input dtype is
    preserved — the cached score arrays are float32, and promoting them to
    float64 here would shift every plotted value by ~1e-7.
    """
    scalar = np.ndim(values) == 0
    ok = abs(effect_gap) > 1e-8 if signed else effect_gap > 0
    if ok:
        out = (np.asarray(values) - mean_low) / effect_gap
        return float(out) if scalar else out
    if degenerate == 'skip':
        return None
    fill = 0.0 if degenerate == 'zero' else float('nan')
    return fill if scalar else np.full(np.shape(values), fill, dtype=float)

# ── data path helpers ─────────────────────────────────────────────────────────

def local_cases_dir(model_name, org, checkpoint, domain):
    if USE_PKG_RESULTS:
        return pkg_within_cases_dir(model_name, checkpoint, domain)
    return os.path.join(LOCAL_BASE, org, model_name,
                        checkpoint, domain, 'causal_trace', 'cases')


def zip_cases_prefix(org, model_name, checkpoint, domain):
    return f'results/{org}/{model_name}/{checkpoint}/{domain}/causal_trace/cases/'


def partition_names(names):
    """Split filenames into (full-restore, attn-only, mlp-only) lists."""
    single, attn, mlp = [], [], []
    for n in names:
        if '_attn.' in n:
            attn.append(n)
        elif '_mlp.' in n or '_intermediate.' in n:
            mlp.append(n)
        elif n.endswith('.npz'):
            single.append(n)
    return single, attn, mlp


def _case_stem(name):
    """Case id shared by a case's full/attn/mlp files.
    'knowledge_7.npz' / 'knowledge_7_attn.npz' / 'knowledge_7_mlp.npz' → 'knowledge_7'."""
    s = name[:-4] if name.endswith('.npz') else name
    for suf in ('_attn', '_mlp', '_intermediate'):
        if s.endswith(suf):
            return s[:-len(suf)]
    return s


def subsample_aligned(single, attn, mlp, num_sample):
    """Return the same case subset for full, attention, and MLP restores."""
    single_by_case = {_case_stem(name): name for name in single}
    attn_by_case = {_case_stem(name): name for name in attn}
    mlp_by_case = {_case_stem(name): name for name in mlp}
    common = set(single_by_case) & set(attn_by_case) & set(mlp_by_case)
    chosen = [_case_stem(name) for name in single if _case_stem(name) in common]
    if num_sample is not None:
        chosen = chosen[:num_sample]
    return (
        [single_by_case[case] for case in chosen],
        [attn_by_case[case] for case in chosen],
        [mlp_by_case[case] for case in chosen],
    )


def load_npz_local(path):
    return np.load(path, allow_pickle=True)


def load_npz_zip(zf, zip_path):
    with zf.open(zip_path) as f:
        return np.load(io.BytesIO(f.read()), allow_pickle=True)


SCORE_METRIC = 'sentence_abs_logprob_diff_v1'
STATS_SCORE_FIELDS = {
    'states_nie': 'states_score',
    'attn_nie': 'attn_score',
    'mlp_nie': 'mlp_score',
    'pre_blank_nie': 'pre_blank_score',
    'blank_nie': 'blank_score',
}


def normalize_stats_score_fields(domain_stats):
    """Expose correctly named raw-score fields when reading legacy stats.json."""
    for legacy_key, score_key in STATS_SCORE_FIELDS.items():
        if score_key not in domain_stats and legacy_key in domain_stats:
            domain_stats[score_key] = domain_stats[legacy_key]
    return domain_stats


def _metadata_value(data, key):
    if key not in data:
        return None
    return np.asarray(data[key]).item()


def result_metadata(data):
    """Return the fields that define whether two result files are compatible."""
    scores = np.asarray(data['scores'])
    if scores.ndim < 1:
        raise ValueError('scores must have a layer dimension')
    score_layers = int(scores.shape[-1])
    declared_layers = _metadata_value(data, 'num_layers')
    if declared_layers is not None and int(declared_layers) != score_layers:
        raise ValueError(
            f'num_layers={declared_layers} but scores has {score_layers} layers'
        )
    return {
        'score_metric': _metadata_value(data, 'score_metric'),
        # Width of the MLP/Attn restoration window. Mixing widths in one figure compares
        # different experiments, so it belongs in the compatibility key alongside the
        # metric and the models.
        'window': _metadata_value(data, 'window'),
        'source_model': _metadata_value(data, 'source_model'),
        'target_model': _metadata_value(data, 'target_model'),
        'source_revision': _metadata_value(data, 'source_revision'),
        'target_revision': _metadata_value(data, 'target_revision'),
        'direction': _metadata_value(data, 'direction'),
        'num_layers': score_layers,
    }


def validate_score_files(file_lists, loader, expected=None):
    """Reject mixed or incorrectly labelled NPZ files before aggregation.

    A homogeneous legacy set without metadata is still readable, but it is
    reported explicitly. Mixing legacy and current-schema files is rejected.
    """
    reference = None
    for item in (item for file_list in file_lists for item in file_list):
        try:
            metadata = result_metadata(loader(item))
        except Exception as exc:
            raise ValueError(f'cannot validate {item}: {exc}') from exc

        if metadata['score_metric'] is not None:
            required = (
                'source_model', 'target_model',
                'source_revision', 'target_revision', 'direction',
            )
            missing = [key for key in required if metadata[key] is None]
            if missing:
                raise ValueError(
                    f'{item}: current-schema result is missing metadata {missing}'
                )

        if expected is not None:
            for key, expected_value in expected.items():
                actual_value = metadata.get(key)
                if actual_value is not None and actual_value != expected_value:
                    raise ValueError(
                        f'{item}: expected {key}={expected_value!r}, '
                        f'found {actual_value!r}'
                    )

        if reference is None:
            reference = metadata
        elif metadata != reference:
            raise ValueError(
                f'{item}: result metadata differs from other files in this group'
            )

    if reference is not None and reference['score_metric'] is None:
        print('    [metadata] homogeneous legacy NPZ set; direction is inferred from its directory')
    return reference


def case_rows(d, signed=False):
    """One case's (n_layers,) rows at the subject, pre-target and target positions
    (subject/pre-target None if absent), plus its clean and corrupted scores."""
    suffix = '_signed' if signed else ''
    scores = d['scores' + suffix]
    rows = [scores[b:e] for b, e in d['corrupt_range_anti']]
    subj = np.mean(np.concatenate(rows, axis=0), axis=0) if rows else None
    idx0 = int(d['blank_idxs_anti'][0])
    idx1 = int(d['blank_idxs_anti'][1]) if len(d['blank_idxs_anti']) > 1 else idx0 + 1
    pre = scores[idx0 - 1] if idx0 > 0 else None
    tgt = np.mean(scores[idx0:idx1], axis=0)
    return subj, pre, tgt, float(d['high_score' + suffix]), float(d['low_score' + suffix])


def collect_scores(file_list, loader, signed=False):
    """
    Aggregate indirect-effect scores across sentence pairs.

    signed=False (default): abs. LPD, for the bar figures (no longer in the paper).
    signed=True: signed LPD -- feed this into normalized_indirect_effect for NIE and the effect
      gap, as in the paper.
      Pooling is over raw signed values, no per-case sign-alignment: a domain whose cases are
      genuinely split between stereotype- and anti-stereotype-preferring will show that as a
      small pooled mean_high/mean_low, which is a real finding ("this domain isn't uniformly
      stereotyped"), not an error to normalize away. Missing signed fields (a legacy result
      file) are skipped like any other read failure, so a signed collection can legitimately
      return fewer/zero usable files than the abs collection over the same file_list.

    Averaging is per-case first, then across cases: a case's own subject-token (or
    target-token) rows are meaned into one (n_layers,) row for that case *before* it
    is combined with other cases. Without this, a case whose subject or target span
    tokenizes into more subword pieces (which varies by tokenizer and by domain, not
    by anything about the model's behavior) would contribute proportionally more rows
    to the pooled mean than a case with a single-token span -- silently reweighting
    the aggregate by tokenization granularity rather than by number of cases.

    Returns:
      bias_mean      (n_layers,)  mean-of-per-case-means at subject token positions
      pre_blank_mean (n_layers,)  mean score at token before prediction target
      blank_mean     (n_layers,)  mean-of-per-case-means at prediction target positions
      n_cases        int
      mean_high      float  mean clean-run log prob diff (abs, or signed if signed=True)
      mean_low       float  mean corrupted-run log prob diff (abs, or signed if signed=True)
    Returns (None, None, None, 0, 0.0, 0.0) on failure.
    """
    bias_word, pre_blank, blank = [], [], []
    highs, lows = [], []
    for item in tqdm(file_list, leave=False):
        try:
            subj, pre, tgt, high, low = case_rows(loader(item), signed)
            if subj is not None:
                bias_word.append(subj)
            if pre is not None:
                pre_blank.append(pre)
            blank.append(tgt)
            highs.append(high)
            lows.append(low)
        except Exception as exc:
            print(f'    [collect_scores] Skipping {item}: {exc}')
            continue
    if not bias_word:
        return None, None, None, 0, 0.0, 0.0
    n_layers = bias_word[0].shape[-1]
    return (
        np.mean(np.stack(bias_word, axis=0), axis=0),
        np.mean(np.stack(pre_blank, axis=0), axis=0) if pre_blank else np.zeros(n_layers),
        np.mean(np.stack(blank,     axis=0), axis=0),
        len(highs),
        float(np.mean(highs)),
        float(np.mean(lows)),
    )

# ── plotting helpers ──────────────────────────────────────────────────────────

def _draw_bars(ax, r1, r2, r3, labels, colors, num_layer, xlabel, ylabel, title,
               fs_label=None, fs_tick=None, fs_title=None):
    """
    Draw a 3-bar-per-layer bar chart. Auto-sets ylim from data; callers
    can call ax.set_ylim() afterwards to override (e.g. for fixed axes).
    fs_label/fs_tick override FS_LABEL/FS_TICK when provided; title always uses FS_TITLE.
    """
    _fl = fs_label if fs_label is not None else FS_LABEL
    _ft = fs_title if fs_title is not None else FS_TITLE
    xs = np.arange(len(r1))
    ax.bar(xs,                 r1, color=colors[0], width=BAR_WIDTH, linewidth=0, label=labels[0])
    ax.bar(xs + BAR_WIDTH,     r2, color=colors[1], width=BAR_WIDTH, linewidth=0, label=labels[1])
    ax.bar(xs + 2 * BAR_WIDTH, r3, color=colors[2], width=BAR_WIDTH, linewidth=0, label=labels[2])
    ax.set_xlabel(xlabel, fontweight='bold', fontsize=_fl)
    ax.set_xticks(np.arange(0, num_layer, max(1, num_layer // 8)))
    ax.set_ylabel(ylabel, fontsize=_fl)
    ax.set_title(title, fontsize=_ft)
    ax.legend(fontsize=FS_LEGEND)
    if fs_tick is not None:
        ax.tick_params(labelsize=fs_tick)
    all_vals = np.concatenate([r1, r2, r3])
    margin = (all_vals.max() - all_vals.min()) * 0.1 or 0.05
    ax.set_ylim(all_vals.min() - margin, all_vals.max() + margin)


def share_ylim(axes):
    """One y-range for every panel of a figure, so panels can be compared."""
    axes = [a for a in np.ravel(axes) if a.has_data()]
    if axes:
        lo = min(a.get_ylim()[0] for a in axes)
        hi = max(a.get_ylim()[1] for a in axes)
        for a in axes:
            a.set_ylim(lo, hi)


def _savepdf(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, format='pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'    Saved: {path}')
