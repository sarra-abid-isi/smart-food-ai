# Suivi du projet

## Fait (dans ce dépôt)
- [x] Phase 0 — structure du projet, configuration par `.env`, README
- [x] Phase 1 — notebook : téléchargement, inspection des vrais dossiers, licence, regroupement des classes,
      découpage sans fuite + contrôle des doublons
- [x] Phase 2 — notebook : CNN de base, EfficientNet-B0, MobileNetV3-Small, sélection en validation,
      seuils, test unique, test photos réelles, export + vérification du rechargement
- [x] Phase 3 — OCR (EasyOCR / Tesseract) + parseur de dates + confirmation obligatoire
- [x] Phase 4 — authentification, inventaire CRUD, recherche/filtres/tri, propriété des données
- [x] Phase 5 — états d'expiration, rappels sans doublon, planificateur, bouton de test + simulation
- [x] Phase 6 — interface responsive (Bootstrap 5), prête pour FR/AR (Flask-Babel, RTL)
- [x] Phase 7 — intégration modèle/OCR dans Flask, logs reliés aux articles
- [x] Phase 8 — 12 recettes, classement par disponibilité + urgence
- [x] Phase 9 — 86 tests, plan du rapport avec diagrammes Mermaid, script de démo

## À faire par vous (nécessite Colab / votre téléphone)
- [ ] Exécuter le notebook sur Colab (GPU T4) et récupérer `smartfood_model_artifacts.zip`
- [ ] Noter le commit et le texte de licence de Fruits-360 imprimés par le notebook
- [ ] Prendre 30–60 photos réelles pour la section 9 du notebook (test)
- [ ] Prendre des photos réelles pour l'entraînement (`smartfood_extra/<classe>/`, ≥ 5 par classe)
      et 10–40 photos de fonds vides (`backgrounds/`) — voir README section 5
- [ ] (Option) Photos de produits emballés pour la section 4b
- [ ] Installer `requirements-ml.txt` et tester l'OCR sur ~20 étiquettes réelles ; noter les résultats
- [ ] Remplir les tableaux du rapport avec les chiffres mesurés
- [ ] (Option) Traductions FR/AR avec pybabel

## Décisions
- Dataset : Fruits-360 (fruits et légumes). Produits emballés : photos personnelles ou saisie manuelle.
- Validation = bloc de frames contiguës (pas de split aléatoire) à cause des vidéos.
- Entraînement accéléré pour Colab (2 cœurs CPU seulement) : images décodées une fois et gardées en
  mémoire, augmentations sur GPU, précision mixte float16. Les chiffres finaux (sections 7–8) restent
  calculés en float32 avec exactement le prétraitement de l'appli.
- Interface en anglais d'abord ; tous les textes via Flask-Babel.
- Uploads ré-encodés en JPEG, stockés hors `static/`.
- Rappels in-app seulement (e-mail / push = extension).

## Problèmes connus / limites
- Le planificateur APScheduler s'arrête avec l'appli (rattrapage au redémarrage).
- Formats de date compacts sans séparateur (`120327`) non reconnus → saisie manuelle.
- Le notebook n'a été exécuté de bout en bout qu'en mode test rapide sur des images factices
  (pas de GPU ni d'accès aux poids ImageNet dans l'environnement de préparation) :
  la première exécution complète sur Colab reste à faire.
- Premier entraînement complet sur Colab (28/11/2026, 12,4 min sur T4) : accuracy test 0,982 sur les
  images Fruits-360, mais sur une vraie photo une pomme de terre sur une assiette a été reconnue
  comme *kiwi* (score 61 %, non signalée comme incertaine : seuil `min_top_score` = 0,3 choisi sur
  des images studio). Corrigé dans le notebook : fruits détourés et replacés sur de nouveaux fonds
  (zoom arrière, assiette, lumière), sélection du modèle et des seuils sur une validation « nouveaux
  fonds », photos personnelles possibles via le zip de la section 2. À ré-entraîner, puis à mesurer
  avec de vraies photos (section 9).
- L'OCR (EasyOCR) a été vérifié sur des étiquettes synthétiques nettes seulement ; les vraies photos
  (flou, reflets, emballages courbes) donneront de moins bons résultats : à mesurer.
