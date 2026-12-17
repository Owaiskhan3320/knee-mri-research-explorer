# Knee MRI Abnormality Detection

A single knee MRI can show several problems, and a small injury may appear in only a few images. I built a model that reads the images together and gives each of **12 possible findings** its own score, including ligament injuries, meniscus damage, osteoarthritis and fractures.

**[Try the interactive demo](https://owaiskhan3320.github.io/knee-mri-research-explorer/)** · [RSNA competition](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection) · [Training notebook](https://www.kaggle.com/code/owaiskhan15/knee-convnext-tiny-budget?scriptVersionId=360434584) · [Inference notebook](https://www.kaggle.com/code/owaiskhan15/knee-convnext-verified-inference?scriptVersionId=360716321)

| Model | Training studies | Kaggle public AUC | Kaggle private AUC |
| --- | ---: | ---: | ---: |
| ConvNeXt-Tiny | 3,655 | **0.833** | **0.824** |

[![Interactive knee MRI viewer showing a synthetic side view, eight slice thumbnails and 12 precomputed model scores](docs/interactive-viewer.png)](https://owaiskhan3320.github.io/knee-mri-research-explorer/)

**Try it in 30 seconds.** Open sample study 01 and select **Current plane**. Switch from **Sagittal** (side view) to **Coronal** (front view) to see how the scores change. Select a finding to see the three images the model gave the most weight.

The public viewer uses two AI-generated examples and scores computed offline with the trained model. These examples illustrate the software and have no medical meaning. [How the demo works](docs/VIEWER.md)

## How the model learns from radiology reports

A report describes an entire MRI exam. It might say that a ligament is torn without telling us which image shows the tear. That left two questions for training. Which findings did the report actually describe, and which images should the model pay attention to?

I used [Pilkwang Kim’s published labels](https://www.kaggle.com/datasets/pilkwang/rsna-knee-llm-labels), extracted from the competition reports using a language model. For example, consider a report that says “The anterior cruciate ligament is torn. No fracture is seen.”

| Finding | Example label | How I used it |
| --- | --- | --- |
| Anterior cruciate ligament (ACL) injury | Present | Included in training |
| Fracture | Absent | Included in training |
| Medial collateral ligament (MCL) injury | Unknown | Excluded from the loss |

I kept the published scores for known findings and skipped entries marked unknown. This let the model learn from a partially labelled scan without treating every unmentioned condition as absent.

## How the model reads a new scan

**At prediction time, the model only needs the MRI images.** I used pydicom to read and order the images, then grouped neighboring slices in threes so the model could see the tissue around each slice.

```mermaid
flowchart TD
    A["MRI images from several views"] --> B["Group three adjacent slices"]
    B --> C["ConvNeXt-Tiny extracts visual features"]
    C --> D["Gated attention weighs each group for each finding"]
    D --> E["12 scores for the whole exam"]
    F["Published labels from reports"] --> G["Compare only known findings during training"]
    E --> G
```

The same images can carry different weight for a fracture and a ligament injury. **Gated attention** learns those weights separately for each finding. This approach is called multiple-instance learning. The model learns from one set of labels for the whole exam, even though it examines many groups of slices.

<details>
<summary><strong>Training configuration and data split</strong></summary>

| Setting | Value |
| --- | --- |
| Framework | PyTorch and torchvision |
| Image encoder | ConvNeXt-Tiny initialized with ImageNet weights |
| Inputs | 224 × 224 pixels per slice, five combinations of view and fat suppression |
| Sampling | Up to 10 three-slice groups in training and 40 during evaluation |
| Loss | Masked binary cross-entropy with soft labels |
| Optimizer | AdamW with separate learning rates for the encoder and prediction layers |
| Memory management | Mixed precision and gradient accumulation over four batches |
| Selected checkpoint | Epoch 8, based on validation loss |

I reused the study assignments from an earlier experiment and checked that groups stayed within a single split. I trained on 3,655 studies, selected the checkpoint using 637 report-labelled studies and reviewed results on 58 expert-labelled studies. The training archive depends on previously prepared data and image caches.

[Training source, notebook versions and settings](training/README.md) · [Experiment history](docs/TRAINING_HISTORY.md)

</details>

## Results

ROC AUC measures how often the model ranks a positive case above a negative one. A score of 0.5 represents chance and 1.0 represents perfect ranking. Kaggle averaged the AUCs of all 12 findings to get the **macro ROC AUC**.

| Evaluation | Macro ROC AUC | What it measures |
| --- | ---: | --- |
| Kaggle private test | **0.824** | Final competition result for this model |
| Kaggle public test | 0.833 | Feedback during the competition |
| Report-labelled validation | 0.848 | Agreement with labels extracted from reports |
| Expert-labelled development | 0.853 | A check on 58 studies reused during development |

### Which findings were hardest?

On the **637 validation studies**, the model ranked medial osteoarthritis cases most reliably (0.909). MCL injuries (0.767) and lateral meniscus injuries (0.788) were the hardest to distinguish. The chart uses only known labels for each finding.

![Validation ROC AUC for all 12 findings, from 0.909 for medial osteoarthritis to 0.767 for MCL injury. Exact values and case counts follow.](docs/validation-by-finding.png)

<details>
<summary><strong>All 12 validation scores and case counts</strong></summary>

| Finding | Positive | Negative | ROC AUC |
| --- | ---: | ---: | ---: |
| Medial osteoarthritis | 246 | 230 | 0.909 |
| Fracture | 46 | 225 | 0.898 |
| Patellofemoral osteoarthritis | 304 | 221 | 0.894 |
| Lateral osteoarthritis | 174 | 256 | 0.871 |
| Joint effusion | 381 | 188 | 0.867 |
| Baker’s cyst | 155 | 176 | 0.865 |
| Medial meniscus injury | 370 | 235 | 0.838 |
| ACL injury | 181 | 405 | 0.831 |
| Synovitis | 86 | 13 | 0.826 |
| Bone contusion | 188 | 319 | 0.821 |
| Lateral meniscus injury | 172 | 408 | 0.788 |
| MCL injury | 121 | 463 | 0.767 |

[Evaluation method and reproducible metrics](docs/PER_FINDING_EVALUATION.md) · [Error analysis](docs/ERROR_ANALYSIS.md)

</details>

## Running the model on a CPU

I built a local application so I could run the Kaggle model on a desktop. Users can load an authorized MRI study, review the images and export all 12 scores. FastAPI and Gradio share a job queue. A background worker keeps the model in memory between requests.

```mermaid
flowchart LR
    A["Gradio viewer"] --> C["Job queue"]
    B["FastAPI endpoint"] --> C
    C --> D["Validate and prepare images"]
    D --> E["CPU prediction"]
    E --> F["Image previews and 12 scores"]
```

I replayed **3 studies containing 464 DICOM files** on Windows and Linux. The processed pixels matched the Kaggle reference exactly, and every prediction differed by less than 0.000001. This check verified that the application reproduced the same model outputs across environments.

[Watch the local app](docs/demo.mp4) · [Verification and 70 passing tests](docs/ENGINEERING_EVIDENCE.md)

## What I learned

- **Label coverage matters.** Only 13 validation studies had a known negative label for synovitis. I put less weight on that AUC because a handful of cases could change it substantially.
- **A higher public score can be misleading.** A follow-up run slightly improved the public score but increased validation loss from 0.537 to 0.567. I kept the epoch-8 model.
- **Check the images as well as the scores.** Comparing the pixels before inference let me verify that both environments prepared the same input for the model.

## Run it yourself

The [browser demo](https://owaiskhan3320.github.io/knee-mri-research-explorer/) needs no installation. The full local application requires an authorized model bundle.

<details>
<summary><strong>Preview the interactive demo locally</strong></summary>

With Git and Python installed, run these commands.

```bash
git clone https://github.com/Owaiskhan3320/knee-mri-research-explorer.git
cd knee-mri-research-explorer
python -m http.server 8080 --bind 127.0.0.1 --directory site
```

Open [localhost:8080](http://127.0.0.1:8080/). The sample scores are included.

</details>

<details>
<summary><strong>Run the full inference application on Windows</strong></summary>

Install Python 3.12 and obtain the [authorized model bundle](models/README.md). The public repository excludes the trained weights and patient scans. From the repository root, run the following in PowerShell with your bundle path.

```powershell
.\setup.ps1
& '.\.venv\Scripts\python.exe' 'scripts\import_bundle.py' 'C:\path\to\authorized-output.zip'
.\start.ps1
```

Open [localhost:7860](http://127.0.0.1:7860/). Choose **Generated software test**, then **Run local analysis** to check the application with artificial data.

[Setup, API, tests and Docker](docs/LOCAL_USAGE.md)

</details>

<details>
<summary><strong>Repository structure and technology stack</strong></summary>

| Directory | Contents |
| --- | --- |
| [training/](training/README.md) | PyTorch model, training notebooks and evaluation settings |
| [app/](app/) | DICOM processing, FastAPI service, CPU worker and Gradio interface |
| [site/](site/) | HTML, CSS and JavaScript viewer hosted on GitHub Pages |
| [scripts/](scripts/) | Evaluation, sample export and verification tools |
| [tests/](tests/) | Automated tests with pytest |
| [docs/](docs/) | Experiment history, error analysis and deployment checks |
| [models/](models/README.md) | Model identity and local import instructions |

</details>

## Limitations and credits

This is a research and teaching project. Report-derived labels can contain errors. The scores are uncalibrated, and performance across hospitals and scanners remains unverified. Attention weights cannot locate an injury. **The model is not intended for diagnosis or patient care.** [Model card](docs/MODEL_CARD.md)

**Owais Khan** · [GitHub](https://github.com/Owaiskhan3320) · [Questions and issues](https://github.com/Owaiskhan3320/knee-mri-research-explorer/issues)

I used AI coding assistance for training, evaluation, analysis, the application and deployment. The project builds on the RSNA dataset, Pilkwang Kim’s report labels, [ConvNeXt](https://arxiv.org/abs/2201.03545) and [attention-based multiple-instance learning](https://arxiv.org/abs/1802.04712).

[Full credits and data terms](THIRD_PARTY.md) · [MIT license for project code](LICENSE)
