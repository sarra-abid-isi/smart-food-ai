# Script de démonstration (≈ 8 minutes)

## Avant la soutenance (la veille)
- [ ] `flask --app run.py seed-demo --reset` (les dates de démo se recalculent par rapport au jour J)
- [ ] `ml/artifacts/` contient le modèle ; `/api/recognition/status` → `"available": true`
- [ ] EasyOCR a déjà fait un premier scan (modèles téléchargés, pas besoin d'Internet)
- [ ] Préparer sur le bureau : 2 photos d'aliments (dont 1 photo « difficile »), 2 photos de dates
      (une claire `EXP 25/12/2027`, une ambiguë `03/04/2027`)
- [ ] `python -m pytest -q` passe ; capture d'écran prête
- [ ] Navigateur en zoom 125 %, onglet privé, notifications système coupées

## Déroulé
1. **Connexion** avec `demo@smartfood.local` — montrer le tableau de bord : compteurs, « Use first »
   (un article expiré, un dû aujourd'hui, d'autres bientôt). *Message : priorité visuelle.*
2. **Ajouter un aliment** → photo d'une banane → *Recognise food* : top-3 + score + mention
   « score ≠ probabilité ». Montrer la photo difficile → « The model is not sure » → choix manuel.
3. **Lire la date** → étiquette claire → texte brut + candidat pré-rempli, type `Use-by`.
   Essayer d'enregistrer sans cocher la case → refus. Cocher → enregistré.
4. **Cas ambigu** → `03/04/2027` → deux boutons (3 avril / 4 mars) : *l'appli ne devine jamais*.
5. **Inventaire** → tri par date la plus proche, filtres « Needs attention », recherche.
6. **Rappels** → *Run check now* → notifications + badge. Relancer → 0 nouveau (pas de doublon).
   Option : *Simulate date* dans 3 jours.
7. **Marquer consommé** → disparaît de l'inventaire, apparaît dans *History*.
8. **Recettes** → une recette qui utilise un article bientôt dû, ingrédients manquants affichés.
9. **Qualité** → terminal : `python -m pytest -q`. Ouvrir `training_report.json` / matrice de confusion.

## Questions probables du jury
- *Pourquoi ne pas faire un split aléatoire ?* Frames vidéo quasi identiques → fuite → score gonflé.
- *Votre accuracy de test est très haute, est-ce réaliste ?* Même environnement de prise de vue ;
  le vrai indicateur est le test sur photos réelles (chiffres §6.3).
- *Pourquoi EfficientNet-B0 ?* Comparaison mesurée en validation (tableau §6.1), pas la popularité.
- *Comment évitez-vous les rappels en double ?* Clé unique (article, délai, date) + contrainte UNIQUE.
- *Que se passe-t-il si le serveur est arrêté ?* Pas de vérification ; rattrapage au redémarrage.
- *Pourquoi OCR séparé ?* Deux tâches différentes : « quoi » vs « quelle date ».
- *Et la vie privée ?* Traitement local, EXIF supprimé, photos servies au seul propriétaire, suppression du compte.
