# Age dataset licenses

The terms of the datasets of the age catalog, as their official sources state them. The sources
were read on 2026-12-05. TysirAI hosts none of this data; each card points to the official source
only.

"Unstated" means that no terms were found on the pages listed, or that the pages could not be
reached. It does not mean that the data is free to use or to redistribute. Every card therefore
lists `no_redistribution` in its allowed uses unless the terms allow it, and `no_commercial`
where the terms forbid commercial use. All the datasets hold faces of real people.

| Dataset | Official source | Terms | Redistribution | Commercial use |
|---|---|---|---|---|
| AgeDB | [iBUG, Imperial College London](https://ibug.doc.ic.ac.uk/resources/agedb/) (archive password on request) | "non-commercial research purposes only"; no further copying, publishing or distribution of the annotations; copies for internal use at a single site of one organization allowed; the images are not addressed separately | forbidden (annotations); treated as forbidden for the images | forbidden |
| CACD | [project page](https://bcsiriuschen.github.io/CARC/) | "for academic research purpose only" | unstated | forbidden |
| FG-NET | no live official page found | none found | unstated | unstated |
| UTKFace | [project page](https://susanqq.github.io/UTKFace/) | "available for non-commercial research purposes only" (sic: "avaiable") | unstated | forbidden |
| APPA-REAL | [ChaLearn LAP](https://chalearnlap.cvc.uab.cat/dataset/26/description/) (page marked deprecated) | none found; the page asks to cite two papers | unstated | unstated |
| IMDB-Clean | [official repository](https://github.com/yiminglin-ai/imdb-clean) | MIT for the annotations only; the images are those of [IMDB-WIKI](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/), "for academic research purpose only" | unstated (images) | forbidden (images) |
| FACES | [Max Planck Institute for Human Development](https://faces.mpdl.mpg.de/) (registration per person and study) | "freely available for usage in scientific research"; publishing a picture needs the FACES Platform Release Agreement | unstated | unstated |

## Not yet in the catalog

These datasets have no card yet: no official source gave the number of samples, and a card
states the size of every split. Their cards are written from the copies of the official releases.

| Dataset | Official source | What is known |
|---|---|---|
| AFAD | the authors' GitHub repositories (`tarball`, `tarball-lite`) | Niu et al., CVPR 2016; "more than 160K" images; no license file |
| MORPH II | University of North Carolina Wilmington | the academic release page is gone; access is paid; terms not read |
| PAL | UT Dallas (`pal.utdallas.edu`) | the server did not respond on 2026-12-05; terms not read |

## Open checks

1. FG-NET: find the official host or an official statement of the terms.
2. FACES: read the text of the FACES Platform Release Agreement.
3. APPA-REAL: check the column names of the CSV files and the terms of the extended annotations.
4. IMDB-Clean: check the volume and DOI of the IEEE TIP paper.
5. AFAD, MORPH II and PAL: counts and terms from the official releases.
