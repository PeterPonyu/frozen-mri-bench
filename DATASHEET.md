# Datasheet

## Purpose

The benchmark asks how well features of frozen 3D encoders predict age from T1-weighted brain MRI at sites that the probe has not seen. It was made to compare encoders under one fixed input, and to test whether their order holds at other sites, in other cohorts and with other probes.

## Composition

The release holds input code, encoder wrappers, a registry of 20 encoders, a builder for the splits, probes, statistics and tests. The folder `published/` holds results: the error of every encoder at every held-out site, for two input routes, and in part also after a correction with ten labelled scans of the site. **The release holds no scans, identifiers, ages, features or individual predictions.** The split builder makes the cohort tables on your machine from files that you obtain from the owners.

The list of encoders is not complete. Encoders that read tissue maps instead of the scan were left out.

| Cohort | Scans with age and site | Usable | Sites | Scans in groups with identical voxels |
|---|---:|---:|---:|---:|
| Healthy Brain Network (HBN) | 3,123 | 3,119 | 4 | 4 |
| ABIDE-I | 1,101 | 1,097 | 20 | 2 |
| ADHD-200 | 792 | 791 | 8 | 4 |

One scan per person. "Usable" scans cover at least 140 mm along every axis and show a head. The counts belong to the files that were available to the authors; HBN in particular still grows, so compare your counts with these. Labels are age (known for every scan), sex (known for all 3,119 HBN scans, for 3,107 of them from the public files), and diagnosis (autism in ABIDE-I, known for every scan; ADHD in ADHD-200, known for 765 of 791).

To compare with `published/adhd200.csv`, leave out Peking_2, Peking_3 and the test sets of Peking_1 and Pittsburgh, which were not used.

**Age in HBN.** The benchmark uses the public age at enrolment for every child. The scan can be up to about a year later, so take the labels as approximate.

`published/hbn_more_children.csv` covers 3,804 scans, among them 691 more children.

A site is the acquisition site in HBN, `SITE_ID` in ABIDE-I and the site folder in ADHD-200. Some institutions gave two collections to ABIDE-I, which count as two sites. A probe for one of them is then fitted on the other as well, unless `score` is told `--by-institution`; `published/abide1_by_institution.csv` has these scores.

The scores in `published/` for ABIDE-I and ADHD-200 use participants up to 22 years at sites with at least ten of them: 869 scans at 18 sites and 788 at eight. No site in these files has fewer than ten scans.

CoRR was used to measure how much repeated scans of one person differ.

## Collection

The cohorts were collected by others, with their own consent and ethics approval, and are shared in de-identified form.

- [HBN](http://fcon_1000.projects.nitrc.org/indi/cmi_healthy_brain_network/MRI_EEG.html): imaging with age, sex and handedness is open without an agreement, under CC BY 4.0. For a subset of the participants, marked in the column `Commercial_Use` of the metadata file, the licence is CC BY-NC-SA. Full phenotypes need an agreement.
- [ABIDE-I](https://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html): CC BY-NC-SA 3.0, after registration, non-commercial use.
- [ADHD-200](https://fcon_1000.projects.nitrc.org/indi/adhd200/) and [CoRR](https://fcon_1000.projects.nitrc.org/indi/CoRR/html/): after registration, for unrestricted non-commercial use under the general policy of the initiative that shares them. No licence was found on their pages.

The facts about encoders in the registry come from the publications, model pages and dataset lists of their authors. Overlap means that a pretraining set names one of the cohorts. It cannot show that the same person was scanned in two studies under different identifiers.

## Preprocessing and labels

- **Choice of scan.** HBN: the first available of the T1w types `VNavNorm`, `MPRAGE`, `VNav`, other. ABIDE-I and ADHD-200: the first T1w file of each person.
- **Folders.** HBN: `Site-<name>/sub-*/anat/` with one participant table per site; the tables of the releases (`HBN_R*_Pheno.csv`), put beside them, fill in the sex where it is missing. ABIDE-I and ADHD-200: `RawDataBIDS/<site>/sub-*/` with the phenotype tables of the release (`Phenotypic_V1_0b.csv`; `RawData/<site>/*.csv` or `pheno/*.csv`).
- **Labels.** The sources code sex and diagnosis in different ways. The builder writes `male` (1 or 0) and `case` (1 patient, 0 control) for every cohort and leaves unknown values empty. Ages outside 3 to 90 (ABIDE-I) or 3 to 40 (ADHD-200) are treated as errors.
- **Checks.** Coverage and head mask as in the README. Scans that fail are listed in the table with the reason and are not used.
- **Duplicates.** Scans with identical voxels are numbered as a group in the column `duplicate`. The ranking keeps them; `frozenmri score --drop-duplicates` leaves out every member.

## Use

Suitable: comparing frozen encoders, input routes and probes; studying differences between sites. A new entry should state its input and its pretraining data.

Not suitable: any decision about a person. The accuracy for diagnosis is far too low for use with patients. Predictions of age, sex or diagnosis from brain scans can be misused to profile people, so publish group results only.

Limits: participants are 5 to 22 years old in HBN and in the external analyses, and were scanned mostly in North America, Europe and China. Sites differ in age, sex, diagnosis and scanner at the same time. Every site has the same weight in the score, however small it is. HBN has four sites, one of them at 1.5 T.

## Distribution and maintenance

The code is under the MIT licence, the metadata and the scores are under CC BY 4.0. The authors maintain both. Each release gets a version number, and the registry gives the SHA-256 of every weight file, so a score can be traced to its files.
