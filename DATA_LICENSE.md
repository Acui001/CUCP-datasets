# CUCP data license and scope

## License

The CUCP authors apply the **Creative Commons Attribution 4.0 International
(CC BY 4.0)** license to the original annotation and benchmark-split materials
listed below, to the extent that they hold the rights necessary to license
those materials. The complete terms are in the
[official CC BY 4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode).

## Covered materials

The license covers the CUCP authors' contributions in the following released
files, when those files are included in a CUCP release:

| Material | Files |
| --- | --- |
| Binary sentiment labels | `utils/cucp_benchmark_splits/all_emotion_labels.npy` |
| Six-class experience-aspect labels | `utils/cucp_benchmark_splits/all_sensory_labels.npy` |
| Fixed benchmark partition indices | `utils/cucp_benchmark_splits/train_indices.npy`, `utils/cucp_benchmark_splits/val_indices.npy`, `utils/cucp_benchmark_splits/test_indices.npy` |
| Label columns in the corpus CSV | The CUCP authors' `情绪极性` and `体验` annotation columns in `data_CUCP.csv` and `data_CUCP_no_stopwords.csv`, **not** either `评论` text column or either combined file as a whole |

The benchmark-split arrays contain 103,831 entries in the same row order as
`data_CUCP.csv`. The three zero-based split-index arrays contain 62,298,
20,766, and 20,767 indices and together cover all CSV data rows. The CSV is
GBK-encoded. Licensing the authors' label columns does not license the
third-party review text in the same CSV.

## Materials outside this license

This license **does not apply** to:

- The `评论` columns of `data_CUCP.csv` and `data_CUCP_no_stopwords.csv`: review text collected from Dianping,
  Ctrip, Xiaohongshu, or other third-party sources, including copies, cleaned
  text, excerpts, and rewritten variants. The CUCP project has permission to
  distribute the text in this release; this notice does not grant downstream
  rights to republish, adapt, or commercially use that third-party text.
- The workflow figure in `img/CUCP_prosess.pdf` and its PNG preview, insofar
  as they include third-party review examples, platform logos, or other
  third-party material. They are supplied for documentation, not under a
  blanket CC BY 4.0 grant.
- Usernames, personal information, platform logos, screenshots, or other
  third-party content.
- Software code in `utils/`, which has the root
  [MIT license](LICENSE) for the authors' contributions, and
  pretrained checkpoints or fine-tuned model weights, whose terms must be
  checked separately if released.

Permission for the CUCP project to distribute third-party material is distinct
from permission for the project to sublicense that material to all downstream
users. A file that combines covered annotations with excluded material is
**not licensed as a whole** under CC BY 4.0 by this notice; its components
require separate rights and notices.

## Attribution

When sharing or adapting the covered materials, provide attribution to the
**CUCP authors**, identify the release and source repository, link to
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and indicate any
changes. Please also cite the associated CUCP paper once its final citation is
available. Suggested wording:

> CUCP annotation labels and benchmark split files, by the CUCP authors,
> licensed under CC BY 4.0. Source: https://github.com/Acui001/CUCP-datasets.
> Changes: [describe
> changes, or state "none"].

When the paper is published, add its final citation or DOI to the release
README. The
[CC BY 4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode)
governs the legal attribution requirements.

## Version and rights check

State the release version and date in the README so users can identify which
labels and split indices they used. The licensor is identified here as **CUCP
authors**; before publication, confirm that this designation reflects the
actual authors' and institution's rights in the covered materials.
