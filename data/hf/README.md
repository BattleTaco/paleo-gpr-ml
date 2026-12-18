---
pretty_name: Museum Fossil Specimen Photos (GBIF, six museums)
license: other
license_name: cc0-1.0-and-cc-by-4.0
task_categories:
  - image-classification
tags:
  - paleontology
  - fossils
  - natural-history
  - museum-collections
  - domain-shift
  - shortcut-learning
  - spurious-correlations
  - gbif
size_categories:
  - 1K<n<10K
configs:
  - config_name: genus_matched
    data_dir: genus_matched
    default: true
  - config_name: pilot
    data_dir: pilot
---

# Museum Fossil Specimen Photos

8,623 photos of fossil specimens from six natural history museums, collected from GBIF with
every licence, rights holder and source record kept per photo. I built it to test one question:
when a model learns to recognize fossils from museum photos, does it learn the fossil, or the
museum that took the photo?

It learns a lot of the museum. Frozen DINOv2-large and SigLIP 2 embeddings with a linear probe
lose about 0.3 balanced accuracy on a museum the probe never saw (0.76 to 0.47 and 0.77 to
0.44 over 15 classes). The museum is still readable when the comparison is held to one genus or
one species, from the fossil cut out on white (83 to 86% of the museum signal kept), and from the
outline alone, where it is largely how elongated the specimen is. Every experiment was
pre-registered before it ran.

- **Code, pre-registrations and results:** [github.com/BattleTaco/paleo-gpr-ml](https://github.com/BattleTaco/paleo-gpr-ml)
  (archived on Zenodo, [doi:10.5281/zenodo.24914375](https://doi.org/10.5281/zenodo.24914375))
- **Paper:** preprint submitted to arXiv (cs.CV), December 2026. This card will link it once it is public.

## Subsets

| Config | Photos | What it is | Used in |
|---|---|---|---|
| `genus_matched` (default) | 4,926 | One photo per specimen, sampled so that several museums hold the same genus. Folder is `class/genus/gbif_id.jpg` | Experiments 07 to 13: genus, species and locality matched probes, cutout and outline views |
| `pilot` | 3,697 | 15 macrofossil classes, balanced across museums, capped share per museum. Folder is `class/gbif_id.jpg` | Experiments 04 to 06: museum shortcut, edge blanking, museum erasure |

The two subsets share no specimens (no GBIF id appears in both). There is no fixed train/test
split, on purpose: the experiments hold out one museum at a time (leave-one-museum-out), with
95% bootstrap intervals over duplicate groups. Use `institution` to build your own held-out
museum split, and `duplicate_group` to keep near-identical photos on one side.

```python
from datasets import load_dataset

ds = load_dataset("battletaco/museum-fossil-photos", "genus_matched", split="train")
photos = ds.filter(lambda r: r["is_specimen_photo"] and r["used_in_probes"])
held_out = photos.filter(lambda r: r["institution"] == "FMNH")
```

## Fields

| Field | Meaning |
|---|---|
| `image` | The photo, RGB JPEG, longest side at most 1600 px |
| `class_label` | Taxonomic class used as the label (for example Trilobita, Bivalvia) |
| `genus`, `cell_genus` | Genus from GBIF; `cell_genus` is the genus cell used in the matched experiments (genus_matched only) |
| `institution` | Museum code: YPM, FMNH, USNM, NHMUK, MNHNL, LACM |
| `catalog_number`, `gbif_id`, `gbif_url` | The specimen record, so every photo traces back to its source |
| `phylum` to `species`, `scientific_name`, `country` | Taxonomy and country as published on GBIF |
| `license` | The licence that applies to this photo: `CC0-1.0` or `CC-BY-4.0` |
| `license_source` | `media` if the photo carries its own licence on GBIF, `record` if it states none and the record licence applies |
| `media_license`, `occurrence_license`, `rights_holder`, `image_url` | As published on GBIF, unchanged |
| `photo_type`, `is_specimen_photo` | Zero-shot SigLIP 2 filter: specimen photo, label or ledger page, or scale bar only. The experiments use `is_specimen_photo = True` |
| `duplicate_group`, `group_size` | Exact and near-duplicate groups (same specimen photographed twice, reposted images) |
| `used_in_probes` | Whether the photo went into the probes after filtering and de-duplication |

## Licences and attribution

The specimen records are CC0 on GBIF. The photos themselves are CC0 or CC BY 4.0, depending on
the museum:

| Subset | Museum | Photos | Licence |
|---|---|---|---|
| pilot | FMNH | 471 | CC0-1.0 |
| pilot | LACM | 175 | CC-BY-4.0 |
| pilot | MNHNL | 722 | CC-BY-4.0 |
| pilot | NHMUK | 645 | CC-BY-4.0 |
| pilot | USNM | 621 | CC0-1.0 |
| pilot | YPM | 1,063 | CC0-1.0 |
| genus_matched | FMNH | 1,080 | CC0-1.0 |
| genus_matched | LACM | 80 | CC-BY-4.0 |
| genus_matched | MNHNL | 240 | CC-BY-4.0 |
| genus_matched | NHMUK | 391 | CC-BY-4.0 |
| genus_matched | USNM | 583 | CC0-1.0 |
| genus_matched | YPM | 2,552 | CC0-1.0 |

FMNH photos carry no licence of their own on GBIF, so the CC0 licence of their records and
dataset applies (`license_source = record`). **CC BY 4.0 photos (LACM, MNHNL, NHMUK) need
attribution** to the rights holder in `rights_holder` (NHMUK: The Trustees of the Natural
History Museum, London; MNHNL: National Museum of Natural History Luxembourg; LACM states none on GBIF, so credit
the Natural History Museum of Los Angeles County), with a link to the licence and the source record in
`gbif_url`. If you use this dataset, please also cite the source GBIF datasets:

- Invertebrate Paleontology Division, Yale Peabody Museum. [doi:10.15468/nqheui](https://doi.org/10.15468/nqheui)
- Vertebrate Paleontology Division, Yale Peabody Museum. [doi:10.15468/ym5axs](https://doi.org/10.15468/ym5axs)
- Paleobotany Division, Yale Peabody Museum. [doi:10.15468/hpasyo](https://doi.org/10.15468/hpasyo)
- Field Museum of Natural History (Geology) Fossil Invertebrates Collection. [doi:10.15468/cjabhe](https://doi.org/10.15468/cjabhe)
- NMNH Paleobiology Specimen Records (USNM). [doi:10.15468/7m0fvd](https://doi.org/10.15468/7m0fvd)
- Natural History Museum (London) Collection Specimens. [doi:10.5519/qd.njtl6pgb](https://doi.org/10.5519/qd.njtl6pgb)
- Palaeontological collections, National Museum of Natural History Luxembourg. [doi:10.15468/vbuvyu](https://doi.org/10.15468/vbuvyu)
- LACM Invertebrate Paleontology. [doi:10.15468/6nxzen](https://doi.org/10.15468/6nxzen)

My own additions (the metadata columns, filters and groupings) are CC0.

## Good uses, and limits

Good for: testing whether a vision model or representation transfers across institutions,
benchmarking shortcut and spurious-correlation methods on real data where the shortcut (the
museum) is known and recorded per image, and studying collection bias.

Limits worth knowing:

- **Museum and content are tangled.** Museums hold different taxa, prepare and photograph them
  differently. `genus_matched` reduces this, but most matched cells are FMNH against YPM.
- **Not a species identification benchmark.** Labels are GBIF taxonomy as published, not
  re-checked by a specialist, and `class_label` is coarse on purpose.
- **The photo-type filter is automatic.** A few labels, ledgers or scale-only photos can remain
  in `is_specimen_photo = True`.
- **Six museums only,** chosen because they publish openly licensed photos on GBIF. This is not
  a sample of all collections.

## Citation

```bibtex
@software{ramirez_paleo_gpr_ml,
  author    = {Ramirez, Michael},
  title     = {paleo-gpr-ml: domain shift in fossil detection, simulated radar and museum photos},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24914375},
  url       = {https://github.com/BattleTaco/paleo-gpr-ml}
}
```
