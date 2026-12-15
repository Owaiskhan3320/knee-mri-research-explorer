# Interactive viewer

[Open the GitHub Pages demo](https://owaiskhan3320.github.io/knee-mri-research-explorer/). Select **Current plane** and switch planes to change which images contribute to the scores. Select a finding to see a three-slice group that received the highest attention weight for that finding. Attention describes model weighting, not an injury location.

## What runs where

- The browser displays static assets and a small JSON file. Viewing controls, comparison and CSV export run in the browser. The site accepts no files and has no inference endpoint.
- The [offline exporter](../scripts/build_viewer.py) uses the local epoch-8 checkpoint, project preprocessing and the original model forward pass. It records the sigmoid scores and reads the attention layer to identify the highest-weighted valid window for each finding.
- The four contact sheets are AI-generated illustrations created for this project. Each has eight images. Study 01 groups three independent, simulated series. Study 02 has a single sagittal series. The images are not spatially registered or physically acquired sequences. No patient or competition images were used to generate the artwork.
- For this software exercise the exporter assigns a 140 mm field of view, artificial spacing and fixed model slots (3, 4, 2 for the first sample, 0 for the second). It uses temporary DICOM frames to exercise the window loader. Sampling eight windows from six possible centers repeats some groups. An example with one plane masks all other slots.
- The example scores have no clinical interpretation. The [validation table](epoch8_weak_validation.json) and [Kaggle results](../training/README.md) are separate evaluations on actual studies.

## Local preview

From the repository root, run `python -m http.server 8080 --bind 127.0.0.1 --directory site` and open http://127.0.0.1:8080/. No checkpoint is needed to browse the committed site. To regenerate the sample scores with the authorized local model and installed application dependencies, run `python -m scripts.build_viewer` from the root. Only the four hash-checked sheets are accepted.

GitHub Pages serves the root of the `gh-pages` branch, which contains only the contents of `site/`. The app, weights and local working folders are outside the published tree. [Inter](https://github.com/rsms/inter) is bundled under the [SIL Open Font License](../site/assets/OFL.txt).
