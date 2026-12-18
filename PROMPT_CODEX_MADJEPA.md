# Première implémentation du projet de deep learning

Travaille directement dans le dépôt courant. Lis ses consignes, examine l’arborescence, les dépendances, les éventuels notebooks et les modifications locales. Préserve le travail existant. Commence par rédiger ou mettre à jour le README, puis implémente les trois modules ci-dessous et exécute les tests. Termine en ajustant le README à ce qui fonctionne réellement.

## 1. README.md et objectif scientifique

Rédige un README en anglais, destiné à des étudiants en deep learning et à leur jury. Utilise le titre proposé **Brain MRI Anomaly Localization with Frozen DINOv3 and Masked Latent Prediction**.

La question de recherche est la suivante. Sur des coupes 2D d’IRM cérébrales, un petit prédicteur entraîné sur des coupes sans lésion visible peut-il localiser des tumeurs en prédisant les représentations DINOv3 de régions cachées à partir de leur contexte ?

Présente clairement les points suivants.

- Le projet s’inspire de la première phase de MADJEPA et du principe I-JEPA. Le backbone DINOv3 ViT-S/16 préentraîné reste gelé dans notre expérience. Les deux appels partagent les mêmes poids. MADJEPA entraîne son encodeur de contexte et met à jour son encodeur cible par moyenne exponentielle. Nous n’utilisons pas cette mise à jour.
- À terme, seul un prédicteur léger, initialement envisagé avec deux blocs Transformer, apprendra à prédire les embeddings cibles. La piste prévue utilise Smooth L1 à l’entraînement puis une erreur L2 par patch, agrégée sur plusieurs masquages, pour former une carte d’anomalie. Une erreur élevée reste une hypothèse de localisation, sans garantie qu’elle corresponde à une tumeur.
- Les données envisagées sont les coupes BraTS2021 de MedIAnomaly, à confirmer sur les fichiers disponibles. MADJEPA utilise la préparation BMAD. Les scores ne seront directement comparables que si les protocoles concordent. Distingue coupe sans lésion visible et patient sain. Vérifie la séparation par patient si les identifiants le permettent. Réserve les annotations tumorales à l’évaluation de la méthode non supervisée. Le test ne sert jamais à choisir un seuil.
- Pour cette étape, le résultat attendu est un batch de représentations de contexte et de cibles alignées. Marque explicitement le prédicteur, l’entraînement et l’évaluation comme travaux futurs. N’invente aucun score.
- Ajoute un schéma Mermaid montrant les deux passages du même encodeur, les formes des tenseurs, l’installation, les commandes de test et un exemple Colab minimal. Les données et checkpoints restent hors Git. N’inscris aucun secret dans le code ou les sorties. Ne lance aucune publication.

## 2. Sources à examiner avant de coder

Consulte les sources primaires directement, via GitHub ou une copie locale. Context7 est facultatif. Pour MADJEPA, la révision examinée est [61fa996](https://github.com/Sabina085/madjepa/tree/61fa996e87d9029cde242ae0835c52ce7446498f). Lis en particulier les fichiers suivants dans cette révision.

- `configs/train_ijepa/BraTS2021_slice.yaml`, `src/transforms.py` et `src/utils/preprocessing.py`
- `src/masks/multiblock.py`, `src/masks/utils.py` et `src/train.py`
- `src/helper.py`, fonctions `encoder_forward_dinov3` et `target_encoder_forward_dinov3`

Consulte aussi [MedIAnomaly](https://github.com/caiyu6666/MedIAnomaly/blob/main/reconstruction/dataloaders/dataload.py), [les données Zenodo](https://zenodo.org/records/12677223), [le modèle Meta](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) et [l’implémentation Transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/dinov3_vit/modeling_dinov3_vit.py). Vérifie le code de la version effectivement installée et note cette version. Réutilise les composants disponibles, respecte les licences et cite les sources. Si une permission de copie est incertaine, réimplémente le comportement à partir des spécifications. Évite de dupliquer le dépôt MADJEPA.

## 3. Périmètre du code

Limite cette étape à trois modules métier. Adapte les chemins à la structure existante si nécessaire. Les tests, fichiers d’import et dépendances minimales sont permis. Évite d’ajouter une infrastructure générale de configuration. Le notebook doit pouvoir importer les modules sans déclencher un téléchargement ni un entraînement. Pas de prédicteur, de boucle d’entraînement, de distillation, de classifieur ou de pipeline complet d’évaluation à ce stade.

### A. src/data/transforms.py

Expose `make_transforms(train: bool = True, crop_size: int = 224, crop_scale=(0.8, 1.0), count_border_pixels: int = 2)`. Cette fonction retourne une transformation appelable sur une coupe PIL.

1. Accepte les coupes 8 bits en niveaux de gris ou RGB. Repère le rectangle des pixels non nuls, conserve une marge de deux pixels dans les limites de l’image, puis assure trois canaux RGB. Gère explicitement l’image entièrement noire et les bornes exclusives de PIL. Signale les formats à grande profondeur de bits pour éviter une conversion silencieuse avec perte.
2. En entraînement, applique RandomResizedCrop avec une sortie de 224 × 224, une surface de 80 à 100 % et une interpolation bicubique. Garde le ratio par défaut de torchvision. Aucune rotation ni augmentation photométrique.
3. En mode déterministe, remplace le crop aléatoire par un redimensionnement à 224 × 224 après suppression des bordures. Explique comment retrouver la géométrie du recadrage pour la future évaluation. Documente ce choix par rapport à la validation de MADJEPA.
4. Applique ToTensor puis Normalize avec moyenne (0.485, 0.456, 0.406) et écart-type (0.229, 0.224, 0.225). Retourne un tenseur float32 [3, 224, 224]. Aucun masque JEPA ici. Évite une seconde normalisation via AutoImageProcessor.

### B. src/data/multiblock.py

Expose `MaskCollator`, compatible avec `DataLoader(collate_fn=...)`. Accepte des tenseurs image issus du module A. Si un Dataset existe déjà, préserve ses métadonnées et explique la convention retenue. Sinon utilise un exemple minimal avec des images PIL en mémoire. Ne suppose pas une arborescence Drive non vérifiée.

Valeurs de référence à exposer comme paramètres avec des noms explicites.

| Paramètre | Valeur |
|---|---|
| input_size, patch_size | 224, 16 |
| num_enc_masks, num_pred_masks | 1, 4 |
| enc_mask_scale, enc_mask_aspect_ratio | (0.85, 1.0), (1.0, 1.0) |
| pred_mask_scale, pred_mask_aspect_ratio | (0.15, 0.20), (0.75, 1.5) |
| allow_overlap, enc_min_keep | False, 10 |

- Grille de 14 × 14, indices en ordre ligne par ligne. Reprends le tirage de MADJEPA. Pour chaque type de bloc, un même tirage uniforme détermine surface et ratio. Tire séparément la taille du contexte et celle des cibles, une fois par batch. Positionne les quatre cibles indépendamment pour chaque image. Aucune gaussienne.
- Conserve pour cette première comparaison la convention de bornes de MADJEPA. La taille est plafonnée à une unité sous la taille de grille, puis le coin supérieur gauche est tiré avec la borne haute exclusive H−h et W−w. Documente la conséquence. Sur cette configuration, le contexte initial fait 13 × 13 en haut à gauche et la dernière ligne et colonne ne sont jamais ciblées à l’entraînement. Couvre ce comportement par un test. Ne le corrige pas silencieusement.
- Les cibles peuvent se chevaucher entre elles. Retire leur union du contexte quand allow_overlap vaut False. Comme dans le code original, exige strictement plus de 10 patchs visibles. En cas de configuration impossible, limite les essais puis lève une erreur claire au lieu de réintroduire des cibles dans le contexte. Documente cet écart de sécurité.
- Comme dans MADJEPA, tronque les contextes au minimum commun du batch en conservant l’ordre des indices. Rends le tirage reproductible par seed, sans répéter les mêmes masques à chaque batch. Tiens compte des workers du DataLoader.
- Retourne `(images, masks_enc, masks_pred)` pour un batch d’images seules. Les images restent complètes [B, 3, 224, 224]. Les indices torch.long sont regroupés en une liste de 1 tenseur [B, K] et une liste de 4 tenseurs [B, M]. K et M varient. Ne fixe jamais 75 ou 36 dans le code.
- Fournis une fonction `apply_masks(tokens, masks)` équivalente à celle de MADJEPA. Pour P masques [B, M] et des tokens [B, N, D], renvoie [P × B, M, D], dans l’ordre masque puis image.

### C. src/models/dinov3_encoder.py

Expose `DINOv3Encoder(backbone)` comme module PyTorch. Privilégie le modèle Hugging Face déjà utilisé sur Colab, chargé en dehors de la classe avec `AutoModel.from_pretrained("facebook/dinov3-vits16-pretrain-lvd1689m")`. Confirme le backend dans le notebook s’il est disponible. Un seul backend suffit. Explique la différence avec les méthodes natives torch.hub utilisées par MADJEPA.

- Une seule instance, tous les poids gelés et en mode évaluation, même si le module parent passe en train(). Aucun élagage des couches. Utilise torch.no_grad() pour produire des tenseurs utilisables par un futur prédicteur entraînable.
- `encoder(images)` effectue le forward complet, après normalisation finale et retrait du CLS et des registres, et renvoie [B, 196, 384]. Les cibles sont extraites ensuite avec `apply_masks(full_tokens, masks_pred)`.
- `encoder(images, masks_enc[0])` reçoit les indices [B, K] à conserver. Calcule les patch embeddings locaux et les positions RoPE de la grille complète. Sélectionne les patchs visibles avant le premier bloc d’attention. Garde le CLS et les quatre registres pendant tous les blocs. Après la normalisation finale, retire les tokens spéciaux et renvoie [B, K, 384]. Lis les dimensions et le nombre de registres dans la configuration du modèle.
- Pour RoPE, sélectionne les positions originales indépendamment pour chaque image. Dans la version de Transformers où Q et K sont [B, heads, K, head_dim] hors préfixe, les cosinus et sinus sélectionnés doivent être diffusables sous forme [B, 1, K, head_dim]. Vérifie l’ordre cos/sin dans le backend installé. Ne reprends pas le [0] après apply_masks de helper.py qui sélectionnerait la première image du batch. Ne recalcule pas les positions comme si les K patchs formaient une nouvelle grille.
- Ne te contente pas de bool_masked_pos, qui remplace les patchs par un token. Ne lance jamais un forward complet suivi d’une sélection pour produire le contexte. Réutilise les couches du modèle existant sans réécrire l’attention. Contrôle les indices, les formes, le device et le dtype.

## 4. Tests de réception et exemple Colab

Ajoute des tests PyTorch/pytest légers, exécutables hors ligne sur CPU. Pour l’encodeur, utilise une petite instance aléatoire réelle de DINOv3ViTModel avec une configuration compatible, sans téléchargement. Ajoute séparément un test facultatif avec les poids Meta si accessibles. Ne fais pas dépendre les tests CPU de l’accès au modèle privé.

| ID | Critère vérifiable |
|---|---|
| T01 | Une image grise, une RGB et une noire donnent des tenseurs finis de la bonne taille. Deux appels au mode déterministe sont identiques. |
| T02 | Le collator respecte les formes, bornes, dtype, absence de chevauchement contexte-cibles et reproductibilité. Vérifie la correspondance masque/image avec des tokens numérotés. |
| T03 | Avec tous les indices en ordre, le forward personnalisé et le forward complet donnent les mêmes embeddings à la tolérance numérique près, en mode eval. |
| T04 | Deux images ayant des indices différents mais autant de tokens visibles donnent les mêmes sorties, traitées en batch ou séparément avec leurs indices respectifs. Ce test doit détecter un partage accidentel des positions RoPE. |
| T05 | Sur des entrées déjà transformées, modifie uniquement les pixels d’un patch caché. À masque fixé, la sortie du contexte reste inchangée. Vérifie que la branche complète est sensible à cette modification. |
| T06 | Un hook sur le premier bloc confirme qu’il reçoit K + 5 tokens pour le ViT-S/16 masqué. Aucun paramètre du backbone ne requiert de gradient. |
| T07 | Un exemple complet relie deux images, les transformations, le DataLoader, les deux forwards et l’extraction des quatre cibles. Affiche les formes réellement obtenues et vérifie leur alignement. |

Dans le README, inclus l’exemple Colab minimal de T07 et une cellule permettant de superposer sur une image les patchs du contexte, les cibles et les positions inutilisées. Utilise des données synthétiques si les IRM sont absentes. Aucune donnée patient ne doit être publiée.

À la fin, donne une synthèse courte en français avec les fichiers modifiés, les commandes exécutées, les résultats des tests, les différences intentionnelles avec MADJEPA et les vérifications restant à faire sur Colab. Distingue les tests réalisés avec un modèle aléatoire de ceux réalisés avec les poids préentraînés. Arrête-toi aux embeddings alignés.
