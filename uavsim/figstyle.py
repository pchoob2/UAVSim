"""Matplotlib style matched to an elsarticle manuscript (serif text, CM math, 9-pt labels)."""
import matplotlib as mpl
PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
TEXT, MUTED, GRID = '#191919', '#666666', '#e5e5e5'
TEXTWIDTH_IN = 6.3   # elsarticle preprint, 12pt; adjust to \the\textwidth / 72.27

def apply():
    mpl.rcParams.update({
        'font.family': 'serif', 'font.serif': ['DejaVu Serif', 'Times New Roman', 'Times'],
        'mathtext.fontset': 'cm', 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
        'axes.edgecolor': MUTED, 'axes.labelcolor': TEXT, 'xtick.color': MUTED, 'ytick.color': MUTED,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'axes.axisbelow': True,
        'grid.color': GRID, 'grid.linewidth': 0.6, 'lines.linewidth': 1.5, 'lines.markersize': 5,
        'legend.frameon': False, 'savefig.bbox': 'tight', 'savefig.dpi': 300, 'pdf.fonttype': 42,
    })
