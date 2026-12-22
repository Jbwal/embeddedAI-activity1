"""Verifie NOS fonctions C (etape4/reseau.c et quantification.c) avec les outils du sujet."""
from pathlib import Path
from ctypes import CDLL, c_float, c_ubyte, create_string_buffer
import json, subprocess, sys, tempfile, unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import read_weights, mnist_noisy_pixels
from gradient_check import check_gradient, gradients_from_step

ETAPE4 = ROOT / 'etape4'
subprocess.run(['make', '-s', 'libreseau.so', 'libquantification.so'], cwd=ETAPE4, check=True)
C = CDLL(str(ETAPE4 / 'libreseau.so'))
Q = CDLL(str(ETAPE4 / 'libquantification.so'))


def tableau(valeurs):
    return (c_float * len(valeurs))(*valeurs)

def decouper(theta, n, h, s):
    """Liste plate -> W1, b1, W2, b2 (ordre du sujet)."""
    a, b, c = h * n, h * n + h, h * n + h + s * h
    return [tableau(theta[:a]), tableau(theta[a:b]), tableau(theta[b:c]), tableau(theta[c:])]

def calculer(theta, entree, n, h, s):
    """Appelle notre forward C. Renvoie parametres, entree, cachee, sortie."""
    p, x, z, y = decouper(theta, n, h, s), tableau(entree), tableau([0] * h), tableau([0] * s)
    C.forward(*p, n, h, s, x, z, y)
    return p, x, z, y


class TestReseau(unittest.TestCase):

    def test_gradient(self):
        """La retropropagation doit donner la meme pente qu'une mesure numerique."""
        cas = json.loads((ROOT / 'toy_case.json').read_text())
        cible = cas['target']

        def perte(theta):
            y = calculer(theta, cas['inputs'], 2, 2, 2)[3]
            return sum(0.5 * (s - d) ** 2 for s, d in zip(y, cible))

        def un_pas(theta, eta):
            p, x, z, y = calculer(theta, cas['inputs'], 2, 2, 2)
            C.backward(*p, 2, 2, 2, x, z, y, tableau(cible), c_float(eta))
            return [v for bloc in p for v in bloc]

        # h=0.01 et non 1e-5 : nos calculs sont en float32 (7 chiffres seulement)
        lignes = check_gradient(cas['parameters'], perte,
                                lambda t: gradients_from_step(t, un_pas, 1.0), h=1e-2)
        self.assertEqual(len(lignes), 12)
        for ligne in lignes:
            self.assertTrue(ligne['passed'], ligne)

    def test_golden(self):
        """Avec les poids du sujet, notre forward doit retrouver les sorties de reference."""
        for cas in json.loads((ROOT / 'golden.json').read_text()):
            theta = read_weights(ROOT / 'weights' / f"seed{cas['seed']}.bin")
            y = calculer(theta, [p / 255 for p in cas['pixels']], 784, 100, 10)[3]
            for obtenu, attendu in zip(y, cas['outputs']):
                self.assertLessEqual(abs(obtenu - attendu), 1e-5 + 1e-4 * abs(attendu))

    def test_export_relecture(self):
        """Lire puis reecrire un fichier de poids doit redonner exactement les memes octets."""
        source = ROOT / 'weights' / 'seed42.bin'
        with tempfile.TemporaryDirectory() as dossier:
            copie = Path(dossier) / 'copie.bin'
            reseau = create_string_buffer(79510 * 4)
            C.load_network(str(source).encode(), reseau)
            C.save_network(str(copie).encode(), reseau)
            self.assertEqual(copie.read_bytes(), source.read_bytes())

    def test_quantification(self):
        """2 bits : Q=1, donc trois niveaux seulement. 0.5 est arrondi en s'eloignant de zero."""
        w = tableau([1.0, -1.0, 0.5, -0.5, 0.4, 0.0])
        Q.quantize(w, 6, c_float(1.0), 2)
        self.assertEqual(list(w), [1, -1, 1, -1, 0, 0])

    def test_bruit(self):
        """Notre bruit C doit etre identique, pixel par pixel, a celui de tools.py."""
        images = ETAPE4 / 'data' / 't10k-images-idx3-ubyte'
        pixels = (c_ubyte * 7840000).from_buffer_copy(images.read_bytes()[16:])
        Q.add_noise(pixels, 10000)
        self.assertEqual(bytes(pixels), mnist_noisy_pixels(images))


if __name__ == '__main__':
    unittest.main()
