# Classification de signaux radio (spectrogrammes)

Classification de spectrogrammes de signaux radio en 4 classes
(Squiggle, Narrowband, Narrowbanddrd, Noises) avec un EfficientNet-B0
pre-entraine (timm) et de l'augmentation SpecAugment (masquage temps/frequence).

## Structure

```
data/        train.csv, valid.csv (non versionnes)
docs/        illustrations
models/      poids entraines (.pt, non versionnes)
notebooks/   exploration et visualisation des resultats
scripts/     scripts de lancement (cluster)
src/         config, dataset, model, train, utils, spec_augment
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Entrainement

Depuis la racine du projet :

```bash
python -m src.train
```

Les meilleurs poids (plus faible loss de validation) sont enregistres dans
`models/efficientnet_b0-best-weights.pt`. Les hyperparametres sont dans `src/config.py`.

## Utiliser le modele entraine

```python
from src.model import SpecModel
model = SpecModel()
model.load_state_dict(torch.load("models/efficientnet_b0-best-weights.pt"))
model.eval()
```
