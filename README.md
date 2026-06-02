# VBC Analytics

Rapport Streamlit interactif construit à partir des données des tournois Videau Backgammon Championship du VBC.

Ce projet est conçu comme un cas portfolio Data Analyst. Il montre le nettoyage de données, la normalisation d’un format large vers un format analytique, les contrôles qualité, l’analyse exploratoire, la visualisation et la préparation au déploiement.

## Ce que le rapport montre

- Page de titre et introduction : contexte des tournois VBC, objectif BMAB et questions analytiques.
- Insights clés : synthèse narrative sur PR, victoire, fatigue, température, longueur des matchs, niveau adverse et progression du plateau.
- KPIs par tournoi : joueurs, matchs, PR moyen, décisions, taux de victoire du joueur avec le meilleur PR.
- Classements joueurs : PR moyen, taux de victoire, activité, fréquence de meilleur PR.
- Profil joueur : historique de tournois, taux de victoire, tendance PR, adversaires fréquents.
- Analyse des matchs : camembert des matchs gagnés par le joueur avec le meilleur PR, distribution des écarts de PR.
- Rivalités : face-à-face les plus fréquents, rivalités équilibrées, répartition des victoires et PR au fil des confrontations.
- Analyse avancée : catégories PR, effet du PR sur la victoire, corrélations avec la durée des matchs, météo de Paris, catégorie adverse, seuils PR < 6.5 et taux de victoire > 60 %.
- Audit qualité : matchs reconstruits à revoir, anomalies numériques, noms non matchés, alias appliqués.
- Méthodologie : modèle de données, choix de nettoyage, limites et idées d’amélioration.

## Modèle de données

Les CSV d’origine étaient en format large, avec des colonnes comme `Adv1`, `PR1`, `Victory1`, etc. Ils ont été transformés en tables prêtes pour l’analyse.

| Fichier | Grain | Description |
|---|---|---|
| `data/processed/matches.csv` | Un joueur par ronde de tournoi | Table principale joueur-ronde |
| `data/processed/match_pairs.csv` | Un match reconstruit | Table des matchs réels reconstruits |
| `data/processed/tournament_summary.csv` | Une ligne par tournoi | KPIs tournoi |
| `data/processed/player_overall.csv` | Une ligne par joueur | KPIs globaux joueur |
| `data/processed/player_tournament.csv` | Un joueur par tournoi | Résumés joueur-tournoi |
| `data/processed/pair_quality_checks.csv` | Un problème qualité | Contrôles de reconstruction des matchs |
| `data/processed/numeric_issues.csv` | Une anomalie numérique | Valeurs PR à vérifier |
| `data/processed/unmatched_names.csv` | Un nom non matché | Noms absents du fichier de référence |
| `data/processed/player_aliases.csv` | Une règle d’alias | Corrections d’identité appliquées |

## Décisions de nettoyage incluses

- Les dates de tournoi viennent des noms de fichiers source.
- Les lignes joueurs ont été converties du format large vers un format long.
- Corrections d’identité appliquées : `Sami Tamim El Jarkas` → `Sami Tamim`, `Gildas Bouiilland` / `Gildas Bouiillland` → `Gildas Bouilland`, `Antoine Cantaloup` → `Antoine Canteloup`, `Eric Benichou` → `Eric Bénichou`, `Francois Tissot` → `François Tissot`.
- La valeur PR brute `7016` a été conservée pour audit mais corrigée en `7.016` pour l’analyse.
- Les matchs incomplets sont signalés comme `À revoir` (`Review`) et exclus par défaut des graphiques de matchs reconstruits.

## Lancer localement

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python -m streamlit run app.py
```

## Déployer sur Streamlit Community Cloud

1. Créer un dépôt GitHub public.
2. Ajouter le contenu de ce dossier à la racine du dépôt.
3. Vérifier que `app.py` et `requirements.txt` sont à la racine.
4. Ouvrir Streamlit Community Cloud.
5. Choisir le dépôt GitHub et définir le fichier principal sur `app.py`.
6. Déployer.

## Limites statistiques

- **Taille d’échantillon encore modeste** : les 18 premiers tournois donnent une base exploitable, mais certaines sous-analyses deviennent rapidement fragiles lorsqu’on filtre par joueur, ronde, catégorie PR, température ou rivalité.
- **Matchs relativement courts** : beaucoup de matchs sont joués sur des longueurs de 7 à 9 points. À cette échelle, un joueur peut mieux jouer techniquement mais perdre le match à cause de la variance naturelle du backgammon.
- **Variance naturelle élevée** : le backgammon combine compétence, décisions de cube, volatilité des dés et dynamique de match. Le PR mesure la qualité technique, mais le résultat d’un match reste bruité.
- **Biais de sélection des participants** : les joueurs qui participent aux VBC sont souvent déjà motivés par la compétition et le profil BMAB. L’amélioration observée du plateau peut donc venir d’une attraction de bons joueurs plutôt que d’un effet direct du tournoi sur le niveau.
- **Effet des joueurs très réguliers** : certains joueurs participent beaucoup plus souvent que d’autres. Ils pèsent donc davantage dans les moyennes globales et peuvent masquer les tendances des joueurs occasionnels.
- **Corrélation ≠ causalité** : les graphiques sur la fatigue, la température, la durée de match ou le niveau adverse signalent des associations exploratoires. Ils ne prouvent pas à eux seuls une relation causale.
- **Proxy imparfaits** : le nombre de décisions est utilisé comme approximation de la durée ou complexité du match, et la météo extérieure de Paris ne représente pas nécessairement la température réelle dans la salle.

## Améliorations possibles

- Automatiser l’ingestion des nouveaux tournois : dépôt CSV, validation du format, correction d’alias, contrôles qualité et régénération des tables propres.
- Distinguer les joueurs réguliers des joueurs ponctuels afin de mieux mesurer l’effet réel de la participation aux VBC sur la progression PR.
- Ajouter un modèle de rating type Elo ou Glicko pour suivre la force relative des joueurs dans le temps.
- Améliorer l’analyse fatigue avec les horaires réels des rondes, la durée des pauses et la longueur cible des matchs.
- Enrichir la météo avec température intérieure, humidité, pression ou saisonnalité.
- Ajouter les données BMAB historiques pour comparer la performance VBC avec le profil BMAB global de chaque joueur.
- Comparer joueurs réguliers et occasionnels pour séparer effet d’apprentissage, effet d’attraction et effet de composition du plateau.
- Publier deux formats : une version complète pour le club et une version courte “recruteur” orientée portfolio, avec lien vers GitHub et les graphiques clés.

## Données météo

L’onglet Analyse avancée récupère les températures historiques de Paris via l’API Open-Meteo. Une connexion internet est donc nécessaire pour ce graphique lors de l’exécution locale ou sur Streamlit Cloud.


## Statistiques avancées

La version v8 ajoute un onglet **Statistiques avancées** avec corrélations Pearson, p-valeurs, régression linéaire OLS pour le PR et régression logistique pour la probabilité que le meilleur PR gagne. Les modèles sont exploratoires : corrélation et significativité statistique ne prouvent pas la causalité.
