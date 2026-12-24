# Mariachii • Downloads and local data

[Français](#français)

**Alpha 1.1 waits for your choice before Home makes a request.** Downloads are enabled by default for each new player. Home and local play work offline.

## Start offline

When a profile first opens Home with downloads enabled, use **L1/R1** to read the notice in another language. **Cross** continues with that player’s existing settings. Enabled services can start immediately. **Circle** chooses **Offline mode** for the console. This notice also appears when an older profile first uses online features in Alpha 1.1.

To keep Home offline before anyone opens it, create an empty file named `/data/mariachii/offline.mode` on the console. You can change the setting later under **Settings → Graphics & Display**. On older builds, set the file before launch or start disconnected.

- **Offline mode** pauses Home downloads for everyone on the console. It keeps the saved preferences for each player. Turning it off can resume downloads immediately.
- **Download names & artwork** and **Download events** are separate switches for each player in the same menu. A new player starts with both enabled.
- A switch cannot recall a request already sent. Turning it off leaves saved files on the console. Other players may see the same cached names and pictures.

## What Home requests

| Service | Purpose | What the service can see |
| --- | --- | --- |
| Switchbrew (`switchbrew.org`) | Fill in missing names from one public list | The list request. Mariachii looks up individual IDs locally. |
| LaunchBox Games Database (`gamesdb.launchbox-app.com`) | Match names, descriptions of the release and artwork using a shared catalog | The catalog request. Matching happens on the console. |
| LaunchBox images (`images.launchbox-app.com`) | Fill missing logos and backgrounds for eligible library entries and fetch artwork you preview | Image filenames can identify individual titles, including titles you have never opened. |
| GitHub Pages (`mihawk-99.github.io`) | Check for event updates and fetch portraits and seasonal decorations | Requests for the event list and individual assets. |

Each provider can receive the connecting IP address, time, requested path and an app identifier. The download client does not send a library file, local paths, player names, saves or account credentials. Providers may log requests and process them outside your province or country. Their own terms and retention policies apply. The bundled Wikidata catalog works locally.

## What stays on the console

These paths are under `/data/mariachii/`. Keep your own data private. Only use software and material you have permission to run, copy and store.

| Location | Contents and retention |
| --- | --- |
| `artwork/` | Shared names, catalog indexes and images. Indexes normally refresh after 30 days. Failed updates can leave older data in use. Images have no automatic 30-day deletion. |
| `events/` | The last saved event list and downloaded images can remain available offline. |
| `nup_cache/` and `romfs_cache_*.idx` | Expanded package data and file indexes can persist between launches. |
| `spirv_cache/` and `mesa_cache_v2/` | Translated graphics programs and driver data can persist between launches. |
| `cold_swap.bin` | Parts of a running program’s memory can be written to disk. The file is reused and can retain data after the app closes. |
| `sdmc/` | Files written by software that uses the virtual SD card. |
| `patches/` | Optional patches you add yourself, one `.pchtxt` per program module. The name is the module’s build ID, which the log shows at launch. Delete the file to stop using it. |
| `config.ini` and `play-diary.txt` | Player names, preferences, collections, playtime and favorite activity. Other players’ files are under `profiles/<number>/`. |
| `save/` and `backups/` | Saves and recovery copies for each player. Exported saves and Play Diary reports can also remain on USB drives. |

Treat the data folder and your USB exports as private. Avoid uploading the whole folder with a support request. Offline mode stops new downloads and leaves local data in place.

### Clear shared artwork

1. Open **Settings → Graphics & Display**. To prevent future downloads, first turn on **Offline mode** for everyone.
2. Select **Clear artwork cache** and press **Cross**. Press **Triangle** to confirm or **Circle** to cancel.
3. Home stops the artwork worker and removes its downloaded names, catalog indexes and images for **all profiles**. Saves, backups, event files and embedded artwork stay in place. This cannot erase a provider’s logs.

Clearing the cache pauses automatic artwork fetching for this Home visit. With downloads enabled, reopening Home, switching players, re-enabling artwork or explicitly retrying can refill the cache. Avoid deleting the whole data folder. Back up your saves before managing local data. Publishing images, logs or recordings may require separate permission.

For questions about Mariachii’s requests or attribution, contact [Mihawk](https://x.com/Mihawk9_9). Identify the service, file and app version. Please omit private files and personal details.

## Français

**Dans Alpha 1.1, l’accueil attend votre choix avant toute demande.** Les téléchargements sont activés par défaut pour chaque nouveau profil. Vous pouvez consulter votre bibliothèque locale et jouer hors ligne.

### Démarrer hors ligne

À la première ouverture de l’accueil avec les téléchargements activés, utilisez **L1/R1** pour lire l’avis dans une autre langue. **Croix** conserve les choix du profil. Les services activés peuvent se connecter immédiatement. **Cercle** active le **mode hors ligne** pour toute la console. L’avis s’affiche aussi pour les profils existants lors de leur première utilisation en ligne avec Alpha 1.1.

Pour rester hors ligne dès le démarrage, créez un fichier vide nommé `/data/mariachii/offline.mode` sur la console. Vous pourrez changer ce réglage dans **Paramètres → Graphismes et affichage → Mode hors ligne**. Avec une version antérieure, créez le fichier avant le lancement ou déconnectez la console.

- Le **mode hors ligne** suspend les téléchargements de l’accueil pour tout le monde sans modifier les préférences de chaque profil. Si vous le désactivez, les téléchargements peuvent reprendre immédiatement.
- **Télécharger titres et images** et **Télécharger les événements** sont deux options distinctes dans ce menu. Elles sont activées par défaut pour chaque nouveau profil.
- Désactiver une option ne rappelle pas les demandes déjà envoyées et n’efface pas les fichiers enregistrés. Les autres profils peuvent voir les mêmes titres et images en cache.

### Connexions de l’accueil

| Service | Utilisation | Ce que le service peut voir |
| --- | --- | --- |
| Switchbrew (`switchbrew.org`) | Compléter les titres manquants à partir d’une liste publique | La demande de la liste. La console cherche les identifiants localement. |
| LaunchBox Games Database (`gamesdb.launchbox-app.com`) | Associer les titres, les renseignements sur les éditions et les images à partir d’un catalogue commun | La demande du catalogue. La console fait les correspondances. |
| Images LaunchBox (`images.launchbox-app.com`) | Obtenir les logos et arrière-plans manquants et les images demandées en aperçu | Un nom de fichier peut révéler un titre de votre bibliothèque, même si vous ne l’avez jamais lancé. |
| GitHub Pages (`mihawk-99.github.io`) | Vérifier les mises à jour des événements et obtenir les portraits et les décorations | Les demandes de la liste et des images. |

Chaque fournisseur peut recevoir l’adresse IP de connexion, l’heure, le chemin demandé et un identifiant de l’application. Le client de téléchargement n’envoie ni fichier de bibliothèque, ni chemins locaux, ni noms de profils, ni sauvegardes, ni données de connexion à un compte. Les fournisseurs peuvent consigner les demandes et les traiter à l’extérieur de votre province ou de votre pays. Leurs propres conditions et règles de conservation s’appliquent. Le catalogue Wikidata intégré fonctionne localement.

### Données conservées sur la console

Les chemins suivants se trouvent dans `/data/mariachii/`. Gardez vos données privées et utilisez uniquement les logiciels et contenus que vous avez le droit d’exécuter, de copier et de conserver.

| Emplacement | Contenu et durée de conservation |
| --- | --- |
| `artwork/` | Titres, index du catalogue et images partagés. Les index sont généralement actualisés après 30 jours. Une ancienne version peut rester en service si la mise à jour échoue. Les images ne sont pas automatiquement effacées après 30 jours. |
| `events/` | La dernière liste d’événements et les images téléchargées peuvent rester disponibles hors ligne. |
| `nup_cache/` et `romfs_cache_*.idx` | Données décompressées et index de fichiers pouvant être conservés entre les sessions. |
| `spirv_cache/` et `mesa_cache_v2/` | Programmes graphiques traduits et données du pilote pouvant être conservés entre les sessions. |
| `cold_swap.bin` | Une partie de la mémoire d’un logiciel en cours d’exécution peut être écrite sur le disque. Le fichier est réutilisé et peut conserver des données après la fermeture de l’application. |
| `sdmc/` | Fichiers écrits par les logiciels qui utilisent la carte SD virtuelle. |
| `patches/` | Correctifs facultatifs que vous ajoutez vous-même, un fichier `.pchtxt` par module du logiciel. Son nom est l’identifiant de version (build ID) du module, affiché dans le journal au lancement. Supprimez le fichier pour ne plus l’utiliser. |
| `config.ini` et `play-diary.txt` | Noms des joueurs, préférences, collections, temps de jeu et historique des favoris. Les fichiers des autres joueurs se trouvent dans `profiles/<numéro>/`. |
| `save/` et `backups/` | Sauvegardes et copies de récupération de chaque joueur. Les sauvegardes et les bilans du journal de jeu exportés peuvent aussi rester sur la clé USB. |

Gardez le dossier des données et vos fichiers exportés sur clé USB privés. Si vous demandez de l’aide, évitez de transmettre le dossier au complet. Le mode hors ligne arrête les nouveaux téléchargements et conserve les données locales.

### Vider le cache des images

1. Ouvrez **Paramètres → Graphismes et affichage**. Pour empêcher de nouveaux téléchargements, activez d’abord le **mode hors ligne** pour tous les profils.
2. Sélectionnez **Vider le cache des images** et appuyez sur **Croix**. Confirmez avec **Triangle** ou annulez avec **Cercle**.
3. L’accueil arrête les transferts d’illustrations et efface les titres, les index et les images téléchargés pour **tous les profils**. Les sauvegardes, les copies de récupération, les événements et les images intégrées restent en place. Cette action ne peut pas effacer les journaux des fournisseurs.

Les téléchargements automatiques d’images sont suspendus pour cette visite. S’ils restent activés, ils peuvent reprendre au retour à l’accueil, au changement de profil, à la réactivation des images ou à la demande de l’utilisateur. Conservez le dossier de données et faites une copie de vos sauvegardes avant toute autre intervention. La publication d’images, de journaux ou d’enregistrements peut nécessiter une autorisation distincte.

Pour toute question sur les connexions ou les crédits de Mariachii, contactez [Mihawk](https://x.com/Mihawk9_9). Indiquez le service, le fichier et la version de l’application. N’envoyez aucun fichier privé ni renseignement personnel.
