# Dallo ZIP alla release citabile

[Panoramica](../README.it.md) · [Procedura completa](release.md) · [Citazioni](citation.md)

## 1. Prova lo ZIP in una cartella separata

Conserva la vecchia cartella, comprese le modifiche locali MATLAB. Estrai lo ZIP
in una cartella vuota. Apri `site/index.html` nel browser per leggere il manuale
anche senza connessione. Esegui i [comandi per macOS](../README.it.md).

## 2. Prepara un ramo senza toccare la vecchia copia

Quando decidi di integrare il lavoro, entra nella cartella estratta che contiene
il nuovo README. I comandi seguenti creano una copia Git separata, nella cartella
adiacente `cpso-review`, senza estrarre i vecchi file. Scegli un nome libero.
La copia include anche i file nascosti. I prodotti di compilazione sono ignorati.

```bash
source_dir="$PWD"
cd ..
git clone --no-checkout --branch main https://github.com/GiovanniIacuzzo/cpso.git cpso-review
cd cpso-review
git branch -m release/serial-cpso
git branch --unset-upstream
ditto "$source_dir" .
git add -A
git diff --cached --stat
git status --short
```

Controlla che l'ultimo commit di partenza sia quello atteso. L'analisi è partita
da `d0cd1ec`. Se nel frattempo il ramo è avanzato, confronta le novità prima
di confermare la sostituzione. Verifica le eliminazioni, soprattutto le vecchie
directory `Matlab` e `myCPSO`. Non copiare la cartella `.git` dello ZIP di partenza.
Il nuovo ZIP non ne contiene una.

## 3. Controlla prima del rilascio

- Verifica nome e ORCID dello sviluppatore nei metadati di citazione e nella scheda Zenodo.
- Esegui la [verifica numerica](verification.md) e confronta le scelte nella [nota matematica](method.md) con gli autori. Il risultato di 985 su 1.000 va riportato con le convenzioni adottate.
- Solo dopo la revisione, crea il commit sul ramo, pubblica il ramo e apri una pull request verso main. Il workflow eseguirà anche i test MATLAB e la prova della toolbox. Esamina i log prima di integrare.
- Per la versione stabile aggiorna insieme versione, data, autori, note e metadati. Verifica nuovamente tutti i pacchetti sul commit destinato al tag.

## 4. Ottieni il DOI

Collega GitHub a [Zenodo](https://help.zenodo.org/docs/vcs/enable-repository/) e abilita
la repository prima della release stabile. Prepara il tag annotato e la bozza
GitHub Release seguendo la [checklist](release.md). Dopo la pubblicazione verifica
l'archivio su Zenodo. Cita il DOI della specifica versione eseguita insieme al DOI
dell'articolo di Orlando e Ricciardello. Il DOI scientifico non identifica il codice.
La distribuzione su PyPI e l'eventuale pubblicazione su File Exchange sono passaggi
distinti dal deposito su Zenodo.
