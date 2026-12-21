<h1 align="center">
  <img src="docs/artwork/mariachii.webp" width="100%" alt="Mariachii">
</h1>

<p align="center">
  Créé par <a href="https://github.com/mihawk-99">mihawk-99</a> &nbsp;·&nbsp;
  <a href="https://x.com/Mihawk9_9">@Mihawk9_9 sur X</a>
</p>

<p align="center">
  <a href="README.md" lang="en">English</a> &nbsp;·&nbsp;
  <a href="docs/releases/alpha-1.1.md#français">Notes de la version Alpha 1.1</a> &nbsp;·&nbsp;
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="DOWNLOADS.md#français">Téléchargements et données</a> &nbsp;·&nbsp;
  <a href="#licences-et-crédits">Licences et crédits</a>
</p>

> [!CAUTION]
> **Mariachii est un projet indépendant de développement amateur. Le piratage n’y a pas sa place.**
>
> Utilisez seulement les logiciels, mises à jour et contenus supplémentaires que vous avez le droit d’exécuter et de copier. L’absence de chiffrement ne prouve pas que vous détenez ces droits. Ne demandez et ne partagez aucun jeu propriétaire, micrologiciel, clé ou moyen de contourner une mesure de protection sur les espaces du projet.

Mariachii est un émulateur NX2 pour **PS5 et PS5 Pro**. Il exécute les logiciels Switch 2 non chiffrés compatibles. Il prend en charge les manettes DualSense, le son et les sauvegardes par logiciel.

L’**émulation de haut niveau** (HLE) reproduit les services système dont les logiciels ont besoin. Aucun jeu commercial, micrologiciel de la console émulée, BIOS ou clé de déchiffrement n’est fourni. Ces fichiers ne sont pas nécessaires. Mariachii n’importe pas de clés de jeu et ne déchiffre pas les jeux.

## Architecture et compatibilité

L’équipe a conçu le cœur de Mariachii pour la PS5 dès le départ. Il comprend son propre traducteur de code ARM64, son noyau, son gestionnaire de mémoire et son moteur de rendu parallèle Vulkan. Le projet intègre aussi des contributions de PS5_Lichii, d’Eden et du projet yuzu, notamment pour les programmes graphiques et les textures. Consultez les [crédits détaillés](NOTICE.md) et les [mentions par fichier](LICENSES/Lichii-history.txt).

Le moteur répartit les commandes graphiques entre quatre tâches parallèles et conserve leur ordre d’exécution. Le processeur peut préparer l’image suivante une fois que les données de l’image en cours sont protégées. Le [schéma de l’architecture](docs/artwork/architecture.svg) et le [guide technique](docs/architecture.md) détaillent ce fonctionnement.

**Mariachii est encore expérimental.** Les essais ont surtout porté sur la PS5 Pro. La fluidité varie selon le logiciel, la scène et la console. Des erreurs d’affichage, des ralentissements, des blocages ou un échec au démarrage restent possibles. Une cadence constante de 60 images par seconde demeure un objectif.

## Installation

Il vous faut une PS5 ou une PS5 Pro déjà configurée pour les applications maison. Vérifiez les conditions applicables à votre console et à vos logiciels. Mariachii ne modifie pas la configuration du logiciel système et ne vous accorde aucune autorisation de la part du fabricant.

**Au premier accès de chaque profil à l’accueil**, appuyez sur **Croix** pour continuer avec les téléchargements automatiques ou sur **Cercle** pour rester hors ligne pour tous les profils. Utilisez **L1/R1** pour lire l’avis dans une autre langue avant toute connexion. Consultez le [guide sur les téléchargements et les données locales](DOWNLOADS.md#français).

1. Extrayez `PPSA99021.zip` et copiez tout le dossier `PPSA99021` dans `/data/homebrew/`.
2. Placez vos applications maison `.nro` ou vos paquets `.nup` non chiffrés et compatibles dans `/data/mariachii/roms/` sur la console ou dans `mariachii/roms/` à la racine d’une clé USB. Un paquet peut combiner automatiquement des fichiers de base, des mises à jour et du contenu supplémentaire. Mariachii ne vérifie pas les achats et ne confère aucun droit d’accès.
3. Ouvrez Mariachii depuis le lanceur. Si la bibliothèque est vide, choisissez **Actualiser la bibliothèque**. Appuyez sur **Croix** pour démarrer un logiciel. Le raccourci par défaut pour revenir à l’accueil est **pavé tactile + L1**.

Les sauvegardes restent sur la console, même avec une clé USB. Le premier profil utilise `/data/mariachii/save/` et les suivants utilisent `/data/mariachii/profiles/<numéro>/save/`. Gardez une copie de vos sauvegardes avant d’essayer une nouvelle version.

## Bibliothèque et réglages

- **Paramètres → Langue** offre 20 langues. Les menus et les titres disponibles suivent votre choix. La langue du logiciel en cours reste indépendante. Pour jouer dans une autre langue, appuyez sur **Carré** sur le jeu et choisissez **Langue du jeu**. Sur un écran d’accueil vide, **Triangle** ouvre le choix de langue.
- **Paramètres → Manettes** permet d’examiner la manette en 3D, de tester les commandes et de réattribuer les touches du jeu. Les commandes des menus restent les mêmes.
- **Graphismes et affichage** permet de régler la synchronisation verticale. **Suivi des performances** affiche la cadence et la préparation des programmes graphiques en mode **Complet**.
- **Paramètres → Graphismes et affichage → Mode hors ligne** suspend les téléchargements pour tous les profils. Les options **Télécharger titres et images** et **Télécharger les événements** sont propres à chaque profil.
- **Vider le cache des images** dans le même menu efface les titres et les images téléchargés pour tout le monde. Activez le mode hors ligne avant de le vider pour éviter de nouveaux téléchargements.

La bibliothèque lit les renseignements intégrés au logiciel et complète les noms à partir du catalogue local. Les téléchargements peuvent faire appel à Switchbrew, à LaunchBox et à GitHub Pages. Ces services peuvent voir votre adresse IP et les fichiers demandés. Une image peut révéler un titre de votre bibliothèque. Les sauvegardes et chemins locaux ne sont pas envoyés par le client de téléchargement.

## Contributions

Les contributions se font par [demandes de fusion](https://github.com/mihawk-99/PS5_Mariachii/pulls). Les tickets GitHub sont désactivés. Décrivez les modifications et vos essais. Excluez les fichiers de jeux, les sauvegardes privées et les captures de contenu protégé. Les [guides de développement](docs/README.md) sont disponibles en anglais.

Pour du code ou des illustrations provenant d’un autre projet, indiquez la version d’origine, précisez vos modifications et joignez la licence et les crédits. Partagez uniquement ce que vous avez le droit de contribuer et de redistribuer.

## Licences et crédits

Mariachii est distribué sous la [licence publique générale GNU, version 3](LICENSE), sans garantie dans la mesure permise par la loi. Vous pouvez le modifier et le redistribuer selon cette licence. Les composants et les éléments visuels de tiers conservent leurs [propres conditions](NOTICE.md). Consultez la [provenance des composants](docs/component-origins.md) pour connaître les sources et les modifications.

Mariachii utilise [FFmpeg](https://ffmpeg.org/), © 2000–2026 les développeurs de FFmpeg, sous [licence GNU LGPL 2.1 ou ultérieure](LICENSES/LGPL-2.1.txt). Téléchargez `Mariachii-Source.tar.gz` et `SHA256SUMS` sur la même [page de version](https://github.com/mihawk-99/PS5_Mariachii/releases) que le fichier ZIP. L’archive contient les sources et le [guide de compilation et de réédition des liens](docs/releasing.md). Dans **À propos de Mariachii**, appuyez sur **Carré** pour voir les licences.

Consultez les [crédits des manettes](ui/assets/Controllers.txt), des [polices et fournisseurs](ui/assets/LICENSE-GameDB.txt) et du [catalogue local](ui/assets/GameDB.txt). Télécharger une image ne confère aucun droit de republication. Pour une question d’attribution ou de droits, contactez [Mihawk](https://x.com/Mihawk9_9).

Les marques appartiennent à leurs titulaires respectifs. Mariachii est indépendant de Sony Interactive Entertainment et de Nintendo. Ces sociétés ne le commanditent pas et ne l’approuvent pas.

Mentions des auteurs dans leur version originale en anglais

This product includes software developed by the University of California, Berkeley and its contributors. This product includes software developed by the NetBSD Foundation, Inc. and its contributors. This product includes software developed by Chris Provenzano. This product includes software developed by HD Associates, Inc and Jukka Antero Ukkonen.

<p align="center"><img src="docs/artwork/tram-line.svg" width="100%" alt=""></p>
