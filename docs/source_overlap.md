# Are our Indian Ocean CoralNet sources already in ReefNet?

Checked 2026-12-13 against `Overview_Sources_for_Image_Download.csv` and
`Metadata_ReefNet_by_CoralNet_sources.xlsx` from `ReefNet/ReefNet-1.0`. The check matches
by CoralNet source ID and by keywords in source names.

## Planned sources

| CoralNet ID | Name (brief) | In ReefNet? | ReefNet split | Annotated images in ReefNet | Clean held-out? |
|---|---|---|---|---|---|
| 2795 | Maldives_2021 | **yes** | train | 993 of 7,779 | no |
| 3401 | Maldives_2022 | **yes** | train | 11 of 7,196 | no (barely used, but same site/programme) |
| 6447 | Chagos bleaching 2015 | no | n/a | n/a | **yes** |
| 4963 | Kenya bleaching 2024 | no | n/a | n/a | yes by source; same region as `REEFolution Kenya` (3354, ReefNet test) |
| 6712 | Seychelles | no | n/a | n/a | **yes** |
| 8436 | Mauritius | no | n/a | n/a | **yes** |
| 6625 | Oman | no | n/a | n/a | yes by source; same province as `Southern Arabian Gulf…` (1713, ReefNet test) |

## Indian Ocean in ReefNet overall

ReefNet's "Western Indo-Pacific" realm has 19 sources (about 78K images and 665K annotations).
Most of these are Red Sea or **Maldives**. There are 9 Maldives sources: 2795, 3401, 3416,
3417, 3421, 3460, 3497, 3499, 3551. So the Maldives is **not** under-represented in ReefNet.
The gaps are the Chagos, Seychelles, Mauritius, India (Lakshadweep, Andaman) and Sri Lanka.

## Likely train/test leakage inside ReefNet (Maldives)

Image names in the Maldives sources are survey photo IDs. For example,
`ADD_167_10m_20210328_T2_14` reads as site 167, 10 m depth, 28 March 2021, transect 2, frame 14.
The **same photo names appear in several ReefNet sources, including across ReefNet's train/test
split**:

| Pair | Splits | Shared image names |
|---|---|---|
| 2795 Maldives_2021 vs 3460 Maldives_Katie | train vs **test** | 223 |
| 3551 2Maldives_2Katie vs 3460 Maldives_Katie | train vs **test** | 57 |
| 2795 vs 3499 mal100 | train vs train | 544 |
| 3499 vs 3551 | train vs train | 223 |

The annotated points in shared images are different (0 identical row/column/label triples
between 3460 and 3551). These are different annotation passes, probably over the same photos.
If the pixels match, models trained on ReefNet have already seen photos in its Maldives test
set, and the published Maldives test scores are optimistic.

**To confirm:** crawl 3460 and compare SHA-256 hashes (or perceptual hashes, if re-encoded) with
2795. Matching names alone don't prove the pixels are identical.

## No bleaching labels for the Indian Ocean in ReefNet

ReefNet has 13,890 "Bleached" points overall (1.1% of hard-coral points), mostly from Hawaii.
Across all 13 Central Indian Ocean Islands and Western Indian Ocean sources there are **15**.
The Arabian Gulf source (1713, test) has 1,878. Bleaching estimates for the Indian Ocean
therefore need new labels; this is why the Chagos 2015 and Kenya 2024 bleaching sources matter.

Note: the CSV uses non-breaking spaces in region names; `vidruma.data.reefnet.load` normalises them.
