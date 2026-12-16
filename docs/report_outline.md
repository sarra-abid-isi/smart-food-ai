# SmartFood AI — Plan du rapport

> Règle : chaque chiffre des chapitres 5–6 vient de `ml/artifacts/training_report.json` ou des sorties
> du notebook. Les cases `…` sont à remplir avec **vos** résultats mesurés. Ne rien inventer.

## 1. Introduction
- Problème : oublis, achats en double, gaspillage alimentaire à la maison.
- Objectifs (reprendre §1 du cahier des charges).
- Périmètre : outil d'aide à la décision pédagogique ; pas de certification de sécurité alimentaire ;
  pas de webcam ; classes alimentaires limitées.

## 2. État de l'art / notions
- Vision par ordinateur, CNN, transfert d'apprentissage (EfficientNet-B0, MobileNetV3).
- OCR : EasyOCR (détection CRAFT + reconnaissance CRNN) vs Tesseract (LSTM) — justifier le choix.
- Dates sur les emballages : « à consommer jusqu'au » (DLC, sécurité) vs « à consommer de préférence
  avant » (DDM, qualité). Citer une source officielle de votre pays.
- Applications existantes de gestion d'inventaire et de rappels.

## 3. Analyse des besoins
- Acteurs : utilisateur ; (système de rappel).
- Exigences fonctionnelles (tableau §2 du cahier des charges) et non fonctionnelles (sécurité,
  confidentialité, responsive, temps de réponse).

```mermaid
flowchart LR
  U((Utilisateur))
  U --> A[S'inscrire / se connecter]
  U --> B[Ajouter un aliment]
  B --> B1[Reconnaître l'aliment par photo]
  B --> B2[Lire la date sur l'étiquette]
  B --> B3[Confirmer ou corriger]
  U --> C[Consulter / filtrer l'inventaire]
  U --> D[Marquer consommé / jeté]
  U --> E[Voir et ignorer les rappels]
  U --> F[Obtenir des idées de recettes]
  U --> G[Régler délais, fuseau, langue]
  S((Planificateur)) --> H[Vérifier les rappels dus]
```

## 4. Conception
### 4.1 Architecture
```mermaid
flowchart LR
  Browser[Navigateur<br/>HTML · Bootstrap · JS] -->|HTTP + CSRF| Flask
  subgraph Flask[Flask]
    R[Routes<br/>pages + /api] --> V[Validation<br/>uploads, formulaires]
    V --> CLS[food_classifier<br/>PyTorch]
    V --> OCR[ocr_service<br/>EasyOCR / Tesseract]
    OCR --> DP[date_parser]
    R --> INV[inventory_service]
    INV --> EXP[expiry_service]
    INV --> REM[reminder_service]
    R --> REC[recipe_service]
  end
  Flask --> DB[(SQLite<br/>SQLAlchemy)]
  Flask --> FS[(instance/uploads)]
  SCH[APScheduler] --> REM
  Colab[Google Colab<br/>notebook] -->|model.pth, class_names.json,<br/>model_config.json| CLS
```

### 4.2 Séquence « ajouter un aliment »
```mermaid
sequenceDiagram
  actor U as Utilisateur
  participant B as Navigateur
  participant F as Flask
  participant M as Classifieur
  participant O as OCR + parseur
  participant D as Base
  U->>B: choisit la photo de l'aliment
  B->>F: POST /api/recognition/predict
  F->>F: valide l'image, ré-encode, upload_token
  F->>M: prédiction (même prétraitement que Colab)
  M-->>F: top-3 + incertain ?
  F-->>B: suggestions
  U->>B: photo de l'étiquette
  B->>F: POST /api/ocr/scan-date
  F->>O: texte brut → dates candidates
  O-->>F: candidats, statut (ambigu, année manquante…)
  F-->>B: texte + candidats (rien n'est enregistré)
  U->>B: choisit/corrige, coche « j'ai vérifié »
  B->>F: POST /items/new
  F->>D: article + liens vers les logs + rappels
```

### 4.3 Modèle de données
```mermaid
erDiagram
  USERS ||--o{ FOOD_ITEMS : possede
  USERS ||--o{ REMINDERS : recoit
  USERS ||--o{ RECOGNITION_LOGS : produit
  USERS ||--o{ OCR_LOGS : produit
  USERS ||--o{ ACTIVITY_LOGS : produit
  FOOD_ITEMS ||--o{ REMINDERS : declenche
  FOOD_ITEMS |o--o{ RECOGNITION_LOGS : "issu de"
  FOOD_ITEMS |o--o{ OCR_LOGS : "issu de"
  RECIPES ||--|{ RECIPE_INGREDIENTS : contient
  USERS { int id PK; string email UK; string password_hash; string timezone; string reminder_offsets; int reminder_hour }
  FOOD_ITEMS { int id PK; int user_id FK; string name; string category; float quantity; string unit; string storage_location; date purchase_date; date date_value; string date_type; string status; string image_path }
  REMINDERS { int id PK; int user_id FK; int food_item_id FK; datetime remind_at; int offset_days; string status; datetime sent_at; string unique_key UK }
  RECOGNITION_LOGS { int id PK; string predicted_label; float score; bool uncertain; string model_version }
  OCR_LOGS { int id PK; text raw_text; string parsed_date_candidate; string parser_status; bool confirmed_by_user }
  RECIPES { int id PK; string title; int preparation_minutes; string tags }
  RECIPE_INGREDIENTS { int id PK; int recipe_id FK; string ingredient_name; bool optional }
  ACTIVITY_LOGS { int id PK; string action; string item_name; datetime created_at }
```

### 4.4 Cycle de vie d'un rappel
```mermaid
stateDiagram-v2
  [*] --> pending: article enregistré avec une date
  pending --> sent: remind_at <= maintenant (vérification)
  pending --> cancelled: date modifiée / consommé / jeté
  cancelled --> pending: date remise / article remis en stock
  sent --> dismissed: l'utilisateur ignore
  sent --> [*]
  dismissed --> [*]
```

### 4.5 API (tableau du README §7)

## 5. Données et modèle
- Dataset : Fruits-360 100×100, commit `…`, date `…`, licence (texte imprimé par le notebook) `…`.
- Regroupement des variétés : tableau `class_mapping` du rapport JSON.
- Découpage : test officiel ; validation = 15 % de frames contiguës ; doublons supprimés `…`.

| Classe | Train | Val | Test |
|---|---|---|---|
| … | … | … | … |

- Prétraitement / augmentations (cellule 6 du notebook) : fruits détourés (fond blanc relié au bord)
  et replacés sur de nouveaux fonds, zoom arrière, assiette, lumière, flou, bruit
  (`augmentations.png`). Justification : écart de domaine studio → photo de téléphone (exemple
  observé : pomme de terre sur assiette reconnue comme *kiwi* par le premier modèle).
- Photos personnelles : `own_photos_per_class` et `background_photos` du rapport JSON.
- Modèles : CNN de base, EfficientNet-B0 (2 étapes : tête puis derniers blocs), MobileNetV3-Small.
- Hyperparamètres : AdamW, cosinus, early stopping (patience 3, 4 en étape 2) sur le F1 macro de la
  validation « nouveaux fonds », seed 42.

## 6. Résultats expérimentaux
### 6.1 Comparaison (validation)
| Modèle | Acc val | F1 val | Acc val nouveaux fonds | F1 val nouveaux fonds | Params (M) | Taille (Mo) | Latence CPU (ms) |
|---|---|---|---|---|---|---|---|
| CNN de base | … | … | … | … | … | … | … |
| EfficientNet-B0 | … | … | … | … | … | … | … |
| MobileNetV3-Small | … | … | … | … | … | … | … |

Modèle retenu : `…` (règle : meilleur F1 macro sur la validation « nouveaux fonds » ; à 0,5 point
près, le plus rapide). Seuils d'incertitude choisis sur cette même validation (`threshold_stats_val`).

### 6.2 Test (une seule évaluation)
| Images de test | Accuracy | Précision macro | Rappel macro | F1 macro | Taux « incertain » | Accuracy si non marquées |
|---|---|---|---|---|---|---|
| d'origine (fond blanc) | … | … | … | … | … | … |
| sur nouveaux fonds | … | … | … | … | … | … |

- Tableaux par classe, matrices de confusion (`confusion_matrix.png`,
  `confusion_matrix_backgrounds.png`), courbes (`training_curves.png`).
- Exemples corrects / erreurs (`examples_*.png`) et analyse des confusions.
- Limite : les « nouveaux fonds » sont synthétiques ; seule la section 6.3 mesure le vrai usage.

### 6.3 Photos réelles (téléphone)
| Images | Accuracy | Marquées incertaines | Accuracy si non marquées | Inconnues marquées |
|---|---|---|---|---|
| … | … | … | … | … |

Discuter l'écart avec le test : fonds blancs vs vraies cuisines (décalage de domaine).

## 7. OCR et analyse des dates
- Pipeline : niveaux de gris, agrandissement, contraste, netteté → OCR → parseur.
- Formats pris en charge et règles (docstring de `app/services/date_parser.py`).
- Gestion des cas difficiles : ambiguïté jour/mois, année manquante, mois+année, date invalide,
  plusieurs dates, date de production, confusions OCR (O→0).
- Évaluation : préparer ~20 photos d'étiquettes ; noter pour chacune texte lu correct ? date
  correcte ? statut. Tableau des résultats mesurés.

## 8. Réalisation
- Captures d'écran : accueil, tableau de bord, ajout (prédiction + OCR), inventaire, détail,
  rappels, recettes, historique, réglages, version mobile.

## 9. Tests, sécurité, limites, éthique
- Tests automatisés : `python -m pytest -q` → `86 passed` (capture).
- Sécurité (README §8).
- Limites : classes limitées ; dataset sur fond blanc ; scores non calibrés ; OCR sensible au flou,
  aux reflets et aux étiquettes courbes ; formats compacts (`120327`) non gérés ; planificateur
  dans le processus ; traductions FR/AR à compléter.
- Éthique : pas d'affirmation de sécurité alimentaire ; confidentialité des photos (EXIF supprimé,
  traitement local, suppression possible).

## 10. Conclusion et perspectives
- Détection multi-objets (YOLO) pour plusieurs aliments par photo ; codes-barres (Open Food Facts) ;
  notifications e-mail / push ; application mobile ; traduction complète ; calibration (temperature scaling).
