# TP7 · Extraction de factures en JSON
**Mohamed Taha Boutahar** · Qwen2.5-VL-3B-Instruct · Google Colab, Tesla T4

J’ai cherché à savoir si une adaptation LoRA pouvait produire un JSON directement exploitable à partir d’une facture. Sur les 30 images réservées au test, le modèle adapté a généré **30 objets JSON valides et 28 factures entièrement correctes**.

J’ai repris le protocole du TP de Mohamed Youssfi avec un contrôle supplémentaire. Je vérifie la réponse complète avant d’examiner séparément le contenu entre accolades. Les sorties présentées ici viennent de mon exécution sur GPU. J’ai retiré les messages techniques de téléchargement et ajouté l’analyse après le calcul.

[Notebook exécuté](TP7.ipynb) · [Compte rendu PDF](Compte_rendu.pdf) · [Comparaison](comparaison.csv) · [Détail par facture](par_facture.csv) · [Prédictions](predictions.json) · [Erreurs](erreurs.csv)

## Pourquoi le score initial est-il nul ?

Les trente réponses initiales sont entourées de balises Markdown. Le parseur rejette donc la réponse entière et le programme compare un objet vide à la référence. Ce zéro ne mesure pas à lui seul la capacité de lecture du modèle.

J’ai refait la comparaison sur les objets entre accolades, sans renommer leurs clés. J’ai normalisé les dates, puis comparé chaque valeur à son emplacement dans le JSON. Les clés absentes ou supplémentaires sont pénalisées. La moyenne donne le même poids à chaque facture.

| Indicateur | Avant, réponse brute | Avant, sans balises | Après, réponse brute |
|---|---:|---:|---:|
| Objets JSON lisibles | 0/30 | 30/30 | 30/30 |
| Champs corrects | 0 % | 79,65 % | 99,75 % |
| Factures exactes | 0/30 | 3/30 | 28/30 |
| Lignes exactes | 0/30 | 4/30 | 28/30 |
| Numéros et TTC corrects | 0/30 | 30/30 | 30/30 |

Avant adaptation, j’ai relevé 109 occurrences de la clé `prix_unitaire_HT` au lieu de `prix_unitaire_ht`. Même avec une valeur correcte, cette différence empêche le programme de retrouver le prix sous le nom attendu. Après retrait des balises, le gain atteint **20,10 points sur les champs et 83,33 points sur les factures**. Les numéros et les TTC étaient déjà exacts.

## Ce que montrent les courbes

La perte d’entraînement diminue surtout pendant les 40 premières étapes. La perte de validation passe de 0,003936 à 0,002094, soit une baisse de 46,8 %. J’ai donc conservé l’étape 120. Je n’observe pas de remontée de la perte de validation, mais deux mesures ne suffisent pas à exclure un surapprentissage ultérieur. Le taux d’apprentissage monte jusqu’à environ 0,0001 puis décroît. La norme du gradient diminue malgré quelques pics, sans hausse durable.

## Trois erreurs sur deux factures

Sur la facture 00142, le modèle écrit « Cédres » au lieu de « Cèdres » et lit 489,80 MAD au lieu de 469,80 MAD pour le toner. Sur la 00281, il omet le premier chiffre du prix de la station d’accueil. Les neuf unités à 138,50 MAD donneraient 1 246,50 MAD, alors que la ligne indique 10 246,50 MAD. Je contrôlerais donc chaque produit quantité × prix avant d’accepter une facture.

Les exemples proviennent du test tenu à l’écart de l’apprentissage. Je n’ai pas mesuré la généralisation à des fournisseurs externes ou à des photos de téléphone. Une seule facture représente 3,33 points de réussite sur cet échantillon.

![Courbes de l’expérience](courbes.png)

## Du modèle généraliste à l’application métier

Le pré-entraînement continu expose le modèle à un corpus spécialisé. Ici le SFT associe chaque image à une réponse annotée. Le RLHF exploite des préférences humaines, par exemple avec un modèle de récompense et PPO qui limite l’amplitude des mises à jour. DPO apprend directement à privilégier une réponse par rapport à une autre.

La quantification réduit la précision numérique des poids. QLoRA combine une base gelée en 4 bits NF4 et des adaptateurs entraînables. Dans cette expérience, j’ai utilisé LoRA en FP16. La distillation vise un autre objectif. Un professeur de 72 milliards de paramètres pourrait guider un élève de 3 milliards à partir de ses réponses vérifiées, de ses distributions de probabilités ou de ses représentations intermédiaires. Seule la première méthode est accessible quand le professeur renvoie uniquement du texte.

Dans une application de gestion, un agent pourrait contrôler le schéma et les calculs, puis rechercher le bon de commande correspondant grâce à un système de recherche multimodale. Une incohérence déclencherait une vérification humaine. Le même principe permettrait de rapprocher une capture d’écran de panne et la documentation de l’équipement.

## Reproduire l’expérience

Ouvrir le notebook dans Colab avec un GPU, choisir un nouveau nom d’expérience, laisser le mode rapide désactivé et fournir le fichier `factures.zip` du TP. Les fichiers de calcul et les adaptateurs restent dans le dossier TP7 de Drive. Les tableaux publiés peuvent être lus sans GPU. Le fichier par facture reprend les scores initiaux recalculés depuis les réponses brutes et les scores finaux reconstitués à partir des trois champs erronés. Les résultats du cours ne sont pas utilisés dans ces tableaux.
