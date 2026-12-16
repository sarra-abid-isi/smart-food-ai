# SmartFood AI

Application web qui aide à gérer l'inventaire alimentaire d'un foyer : reconnaissance d'aliments
par photo (vision par ordinateur), lecture de la date imprimée sur l'étiquette (OCR), suivi des dates,
rappels et idées de recettes. Projet universitaire. **Aucune webcam n'est nécessaire** : tout se fait
par upload de photos depuis un téléphone ou un ordinateur.

> SmartFood AI est un assistant d'inventaire pédagogique, pas une autorité de sécurité alimentaire.
> L'application ne dit jamais qu'un aliment est sûr à consommer.

---

## 1. Ce que contient le projet

```
smartfood-ai/
├── app/                      Application Flask
│   ├── __init__.py           create_app(), sécurité, planificateur des rappels, commandes CLI
│   ├── config.py             Configuration (lit les variables d'environnement)
│   ├── models/               Tables SQLAlchemy (users, food_items, reminders, recipes, logs)
│   ├── routes/               Pages HTML + API JSON (/api/...)
│   ├── services/             Logique métier (classifieur, OCR, parseur de dates, expiration,
│   │                         rappels, recettes, uploads sécurisés)
│   ├── templates/            Pages Jinja2 + Bootstrap 5 (responsive)
│   ├── static/               CSS et JavaScript
│   └── seed.py               Données de démonstration et 12 recettes
├── ml/
│   ├── notebooks/smartfood_training.ipynb   Notebook Colab : dataset → entraînement → évaluation → export
│   ├── notebooks/build_notebook.py          Source Python qui génère le notebook
│   └── artifacts/            Mettre ici model.pth, class_names.json, model_config.json
├── tests/                    86 tests pytest
├── docs/                     Plan du rapport (diagrammes Mermaid), script de démo, suivi
├── requirements.txt          Dépendances de l'appli web
├── requirements-ml.txt       Dépendances IA (PyTorch, EasyOCR) — optionnelles
├── .env.example              Modèle de configuration
└── run.py                    Point d'entrée
```

## 2. Installation (ordinateur, une seule fois)

Prérequis : **Python 3.10 à 3.13** et Git.

**Windows (PowerShell)**
```powershell
cd smartfood-ai
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

**Linux / macOS**
```bash
cd smartfood-ai
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Ouvrez ensuite `.env` et remplacez `SECRET_KEY` par une valeur aléatoire :
```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

**Fonctions IA (recommandé)** — reconnaissance et OCR :
```bash
pip install -r requirements-ml.txt
```
Sans ces paquets, l'appli fonctionne quand même : l'utilisateur saisit l'aliment et la date à la main.
Au premier scan d'étiquette, EasyOCR télécharge ses modèles (~100 Mo), puis fonctionne hors ligne.

## 3. Base de données et données de démo

```bash
flask --app run.py init-db
flask --app run.py seed-demo
```
Résultat attendu : `Recipes added: 12. Demo items: 11. Login: demo@smartfood.local / demo12345`

Les dates des articles de démo sont calculées par rapport à aujourd'hui (un produit expiré, un dû
aujourd'hui, plusieurs bientôt, d'autres plus tard), donc le tableau de bord est toujours parlant.
Pour repartir de zéro : `flask --app run.py seed-demo --reset`.

## 4. Lancer l'application

```bash
python run.py
```
Ouvrez <http://127.0.0.1:5000>, connectez-vous avec le compte de démo.

Vérification rapide :
- [ ] Le tableau de bord affiche des cartes (articles, à surveiller, à venir, sans date)
- [ ] *My inventory* liste les articles, triés par date la plus proche
- [ ] *Reminders* → *Run check now* crée des notifications (badge rouge dans le menu)
- [ ] *Recipes* propose des recettes avec ingrédients disponibles / manquants

### Ouvrir l'appli sur un iPhone (même Wi-Fi)

```bash
python run.py --lan
```
La console affiche l'adresse à ouvrir (par ex. `http://192.168.1.23:5000/`) et un QR code.
La page **Open on phone** (menu du haut sur PC, ou *Settings* sur le téléphone) affiche le même QR code.

1. iPhone et PC sur le **même Wi-Fi**.
2. Scannez le QR code avec l'appareil photo de l'iPhone (ou tapez l'adresse dans Safari, en `http://`).
3. **Windows** : au premier lancement, le pare-feu demande l'autorisation → cochez *Réseaux privés* →
   *Autoriser*. Votre Wi-Fi doit être réglé en réseau « Privé ».
4. Pour l'utiliser comme une appli : Safari → bouton *Partager* → **Sur l'écran d'accueil**.
   L'appli s'ouvre alors en plein écran avec son icône.

Wi-Fi d'école ou de café : les appareils sont souvent isolés entre eux. Activez alors le **partage de
connexion** de l'iPhone, connectez le PC dessus et relancez `python run.py --lan` (nouvelle adresse).

En mode `--lan`, le mode debug est désactivé (sécurité) : après une modification du code, relancez
le serveur. Bootstrap est fourni en local, donc l'appli fonctionne même sur un Wi-Fi sans Internet.
Les photos de l'iPhone sont réduites à ~1600 px et converties en JPEG **sur le téléphone** avant
l'envoi (upload rapide, et les photos HEIC fonctionnent).

## 5. Entraîner le modèle (Google Colab)

1. Ouvrez <https://colab.research.google.com> → *Fichier → Importer un notebook* →
   `ml/notebooks/smartfood_training.ipynb`.
2. *Exécution → Modifier le type d'exécution → GPU T4*.
3. *Exécution → Tout exécuter*. Au début (section 2), une fenêtre d'envoi demande un zip (voir
   « Photos réelles » ci-dessous) : envoyez-le ou cliquez sur *Cancel*. Ensuite tout s'exécute
   sans intervention. Le notebook :
   - clone Fruits-360 depuis GitHub, enregistre le commit (version) et **affiche le fichier LICENSE** ;
   - inspecte les vrais dossiers et regroupe les variétés par aliment (règle documentée) ;
   - fait un découpage **sans fuite** (test officiel + bloc de frames contigu pour la validation +
     suppression des doublons par hash perceptuel) ;
   - détoure chaque fruit (fond blanc) et le replace, plus petit, sur des **fonds variés** (scènes
     aléatoires, assiette, vos photos de fond) pour ressembler à des photos de téléphone ;
   - entraîne un CNN de base, **EfficientNet-B0** (principal) et MobileNetV3-Small ;
   - choisit le modèle **sur la validation** (images replacées sur de nouveaux fonds), fixe les seuils
     d'incertitude, puis évalue **une seule fois** sur le test (accuracy, précision/rappel/F1 macro,
     par classe, matrice de confusion, latence ; images d'origine et sur nouveaux fonds) ;
   - teste sur **vos photos de téléphone** (section 9) ;
   - exporte `smartfood_model_artifacts.zip`.
4. Décompressez le zip dans `ml/artifacts/` puis relancez `python run.py`.
   La page *Add food* affiche maintenant les prédictions.

**Durée.** Le notebook est optimisé pour le T4. Les images sont décodées une seule fois et gardées
en mémoire, les augmentations sont calculées sur le GPU, et l'entraînement utilise la précision
mixte (float16). Avant, les 2 cœurs CPU de Colab refaisaient toutes les augmentations PIL à chaque
époque (~25 ms par image) et le GPU attendait, si bien qu'un entraînement complet prenait plusieurs
heures. Le notebook affiche la durée de chaque étape et enregistre la durée totale dans
`training_report.json` (`total_runtime_minutes`). Pour aller encore plus vite, réduisez
`MAX_TRAIN_PER_CLASS` ou les époques. Pour un essai rapide de bout en bout, mettez
`QUICK_TEST = True` dans la cellule de configuration, puis remettez `False` pour le vrai
entraînement : un modèle QUICK_TEST (4 classes, 60 images par classe) n'est pas utilisable.

**Photos réelles (le plus important pour la précision dans l'appli).** Fruits-360 ne contient que
des fruits seuls, cadrés en gros plan sur fond blanc studio. Sur une vraie photo (aliment plus petit,
assiette, lumière faible), un modèle entraîné seulement sur ces images se trompe facilement : une
pomme de terre a par exemple été reconnue comme *kiwi*. Le notebook replace donc les fruits sur de
nouveaux fonds, mais de **vraies photos** aident beaucoup plus. Le zip envoyé en section 2 peut
contenir ces dossiers (tous facultatifs) :

| Dossier du zip | Contenu | Utilisation |
|---|---|---|
| `smartfood_extra/<classe>/` | vos photos d'un aliment, ex. `smartfood_extra/potato/` (≥ 5 par classe, idéalement 30+) | **entraînement** (section 4b) |
| `backgrounds/` | 10–40 photos de lieux **vides** : table, plan de travail, assiettes, frigo (sans aliment) | fonds derrière les fruits (section 6) |
| `real_world_test/<classe>/` | **d'autres** photos d'aliments | **test** seulement (section 9) |

Ajoutez des photos pour **le plus de classes possible** : si une seule classe a des photos réelles, le
modèle risque d'apprendre « photo réelle = cette classe ». Les noms de classes sont ceux de
`TARGET_CLASSES` (section 3). Formats acceptés : JPG, PNG, WebP et HEIC (iPhone). Les dossiers
peuvent être à la racine du zip ou dans un dossier parent ; la section 2 affiche combien de photos
ont été trouvées dans chacun. Pas de personnes ni d'informations privées sur les photos.

**Ajouter des produits emballés** (lait, pain, yaourt…) : ils ne sont pas dans Fruits-360. Mettez vos
photos dans `smartfood_extra/<nouvelle_classe>/` (≥ 20 photos, idéalement ~60) dans le même zip (ou
dans Google Drive sous `MyDrive/smartfood_extra/`). Ajoutez la catégorie correspondante dans
`CLASS_TO_CATEGORY` (`app/labels.py`).

## 6. Tests

```bash
python -m pytest -q
```
Résultat attendu : `86 passed`. Les tests couvrent le parseur de dates (formats, ambiguïtés,
29 février, année manquante, plusieurs dates), les états d'expiration (limites), les rappels
(pas de doublons, fuseau horaire, rappel ignoré, redémarrage), l'authentification, l'intégration du modèle exporté (si PyTorch est installé), l'accès croisé
entre utilisateurs et la validation des uploads.

## 7. API

Toutes les routes privées exigent une session (connexion) et vérifient que l'élément appartient à
l'utilisateur (sinon 404). Réponses : `{"ok": true, "data": ...}` ou `{"ok": false, "error": ..., "errors": {...}}`.

| Méthode + route | Rôle |
|---|---|
| `POST /api/auth/register` · `login` · `logout` | Compte et session |
| `POST /api/recognition/predict` | Image → top-3 classes, drapeau `uncertain`, `upload_token` |
| `GET /api/recognition/status` | Le modèle est-il chargé ? version, classes |
| `POST /api/ocr/scan-date` | Image d'étiquette → texte brut + dates candidates (rien n'est enregistré) |
| `POST /api/ocr/parse-text` | Parseur seul sur un texte (démo) |
| `GET/POST /api/items` | Lister (filtres `q`, `category`, `state`, `location`, `item_status`, `sort`) / créer |
| `GET/PUT/DELETE /api/items/<id>` | Lire / modifier / supprimer |
| `POST /api/items/<id>/status` | `available`, `consumed`, `discarded` |
| `GET /api/reminders` | Rappels (`?status=sent`) |
| `PUT /api/reminders/preferences` | Délais, heure, fuseau horaire |
| `POST /api/reminders/test-run` | Lancer la vérification (option `simulate_date`) — démo |
| `POST /api/reminders/<id>/dismiss` | Ignorer une notification |
| `GET /api/recipes/suggestions` | Recettes (`?ingredients=<id>&exclude=lait`) |

Avec du JavaScript, envoyez l'en-tête `X-CSRFToken` (balise `<meta name="csrf-token">`).

## 8. Choix techniques importants

- **OCR séparé de la classification.** Le classifieur dit « c'est une brique de lait » ; l'OCR lit
  « EXP 12/03/2027 ».
- **Dates jamais devinées.** `03/04/2027` est ambigu → les deux interprétations sont proposées et
  l'utilisateur choisit. Année manquante, mois/année seuls ou date invalide → saisie manuelle.
  Une date venant de l'OCR n'est enregistrée qu'après la case « J'ai vérifié cette date ».
- **Type de date stocké** : `use_by` (sécurité) ≠ `best_before` (qualité). Les dates de production
  (`PROD`, `MFG`, `Fabriqué le`) sont reconnues et signalées.
- **Scores non calibrés.** L'interface parle de « score du modèle », pas de probabilité. Si le score
  est faible ou proche du 2e, l'appli demande un choix manuel.
- **Rappels sans doublon** : une ligne par (article, délai, date) avec contrainte `UNIQUE`.
- **Limite du planificateur** : APScheduler tourne dans le processus Flask. Appli arrêtée = aucune
  vérification ; les rappels manqués partent à la première vérification après redémarrage. En
  production : tâche planifiée du système (`flask --app run.py check-reminders` via cron) ou file de tâches.
- **Sécurité** : mots de passe hachés (scrypt, Werkzeug), CSRF, cookies `HttpOnly`/`SameSite`,
  propriété vérifiée à chaque requête, uploads validés (extension, format réel, taille, dimensions,
  intégrité), renommés aléatoirement, ré-encodés en JPEG (supprime l'EXIF et la position GPS),
  stockés hors de `static/`, servis seulement au propriétaire. Suppression du compte et des photos possible.

## 9. Localisation (français / arabe)

Tous les textes passent par Flask-Babel. L'interface est en anglais ; pour ajouter le français :
```bash
pybabel extract -F babel.cfg -o messages.pot .
pybabel init -i messages.pot -d app/translations -l fr
# traduire app/translations/fr/LC_MESSAGES/messages.po
pybabel compile -d app/translations
```
L'arabe (`-l ar`) bascule automatiquement la mise en page en droite-à-gauche (`dir="rtl"`).

## 10. Problèmes fréquents

| Symptôme | Solution |
|---|---|
| *Food recognition is not available yet* | Fichiers absents de `ml/artifacts/` ou PyTorch non installé |
| *No OCR engine available* | `pip install easyocr` (ou Tesseract + pytesseract) |
| `ZoneInfoNotFoundError` sous Windows | `pip install tzdata` |
| *Your session expired* | Recharger la page (jeton CSRF) |
| Les rappels n'apparaissent pas | L'appli doit tourner ; sinon bouton *Run check now* |

## 11. Données et licences

- Fruits-360 : <https://github.com/fruits-360>. Le notebook affiche le texte de la licence et le commit
  utilisé : citez-les dans le rapport tels qu'imprimés.
- Bootstrap 5.3.3 et Bootstrap Icons 1.11.3 : licence MIT, copiés dans `app/static/vendor/` (fichiers LICENSE inclus).
- Les 12 recettes de `app/seed.py` sont des textes courts écrits pour ce projet.
