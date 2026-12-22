"""Figures de l'etape 4, uniquement a partir des CSV de resultats/."""
import csv, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLEU, ORANGE = '#257de0', '#f47230'
os.chdir(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'axes.axisbelow': True})

def lire(nom):
    with open('resultats/' + nom) as f:
        return list(csv.DictReader(f))

def colonne(lignes, nom):
    return [float(l[nom]) for l in lignes]

# Figure 1 : pertes selon l'epoque
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, eta, graines in [(axes[0], '0.01', [42]), (axes[1], '0.3', [42, 43, 44])]:
    for g in graines:
        h = lire(f'historique_eta{eta}_graine{g}.csv')
        for nom, couleur in [('train', BLEU), ('val', ORANGE)]:
            ax.plot(colonne(h, 'epoque'), colonne(h, nom + '_loss'), 'o-', color=couleur,
                    lw=2, ms=5, label={'train': 'train', 'val': 'validation'}[nom] if g == 42 else None)
    ax.set(title=f'η = {eta} · graine(s) {", ".join(map(str, graines))}', xlabel='Époque',
           xticks=range(1, 6), ylim=(0, None))
    ax.legend(frameon=False)
axes[0].set_ylabel('Perte L')
fig.tight_layout()
fig.savefig('resultats/pertes.png', dpi=150)

# Figure 2 : reconnaissance selon le nombre de bits (apres "make recherche")
if os.path.exists('resultats/quantification.csv'):
    lignes = lire('quantification.csv')
    bits = [32, 8, 4, 2]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, col, titre in [(axes[0], 'acc_clean', 'Images propres'), (axes[1], 'acc_noisy', 'Images bruitées (78 pixels)')]:
        for mode, nom, couleur in [('global', 'échelle globale', BLEU), ('layer', 'échelle par couche', ORANGE)]:
            for g, marque in [('42', 'o'), ('43', 's'), ('44', '^')]:
                y = [float(l[col]) for b in bits for l in lignes
                     if l['seed'] == g and int(l['bits']) == b and l['scale_mode'] in (mode, 'none')]
                ax.plot(range(4), y, marque + '-', color=couleur, lw=1.5, ms=6, label=f'{nom}, graine {g}')
        ax.set(title=titre, xlabel='Bits par poids', xticks=range(4), xticklabels=bits, ylim=(0, 100))
    axes[0].set_ylabel('Reconnaissance (%)')
    axes[0].legend(frameon=False, fontsize=8, loc='lower left')
    fig.tight_layout()
    fig.savefig('resultats/quantification.png', dpi=150)
