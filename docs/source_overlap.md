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

## Possible leakage inside ReefNet

`Maldives_Katie` (3460, **test**) and `2Maldives_2Katie` (3551, **train**) both list exactly
7,202 images from the same contributors. They may be the same images. This is unconfirmed;
confirm with image hashes after crawling a sample from both. If they are duplicates, ReefNet's
published test scores for the Maldives are optimistic.
