<p align="center">
  <img src="./design/sequifier-wordmark.png" alt="Sequifier" width="80%">
</p>

## What can I do with sequifier?

With sequifier, you can train a transformer model on sequence data.

The sequence data can be uni- or multivariate, discrete or continuous, contain different frequencies across variables or consist of images or video, or any combination of these.

The transformer can be causal or masked (like BERT), emit predictions, autoregressive generations or embeddings, and be trained with supervised or reinforcement learning algorithms.

Scaling across CPUs and GPUs, together with a self-supervised loss, enables the training of foundation models on large amounts of data, that learn general representations of a domain and support multiple downstream applications.

<p align="center">
  <img src="./design/sequifier-architecture.png" alt="Sequifier" width="95%">
</p>


## Why use sequifier?

sequifier provides a *declarative interface* for the model you want, trained on your data. It boils down the architectural decisions you need to make to their most concise form, and once defined, takes care of the implementation. It manages project state, so that the evolution of a modelling project remains tractable.

Developing a foundation modelling repo with a general purpose machine learning framework, such as pytorch, jax or keras, is like an artisanal process, where a plethora of technical decisions need to be manually implemented, and unexpected interactions and edge cases warded off. Sequifier is the automation of this process: it translates technical decisions captured in a structured config into a scalable program that implements these decisions. You can focus on the training data, evaluation and architectural choices, instead of being bogged down with implementation details.

sequifier also provides *state management*: As modelling projects evolve, keeping track of dependencies between datasets, configurations, checkpoints and predictions becomes increasingly difficult. Sequifier maintains project state, identifies which computations need to be rerun and reuses compatible existing artifacts. You can inspect the planned work before executing it. It does for foundation modelling what terraform does for cloud infrastructure management.


<table>
  <tr>
    <th width="50%">pytorch, jax, keras, etc</th>
    <th width="50%">sequifier</th>
  </tr>
  <tr>
    <td align="center">
      <img src="./design/hand-braiding.png" width="100%">
    </td>
    <td align="center">
      <img src="./design/braiding-machine.png" width="100%">
    </td>
  </tr>
</table>



## The larger vision

Language, image and video generation, protein modelling, and general-purpose robotics have large ecosystems of open-source software, supported by the enormous economic value that these domains provide. But many applications of foundation models are smaller, and do not promise trillions in economic value, but are nonetheless worth pursuing. Examples include specialised applications in finance, industrial automation, ecology, health, computer systems, biology and neuroscience, and consumer-facing applications. By standardising onto the general purpose framework that sequifier provides, we can amortise the development cost of model implementations and interpretability and experimentation tooling across many applications. This will lead to better, and better-understood, models across domains.

In terms of UX, sequifier tries to translate the *terraform philosophy* to *foundation modelling*: Human-interfacing configuration should be as concise as possible while being sufficiently expressive to give the user full control, and the project state should be transparently available.

<p align="center">
  <img src="./design/sequifier-global.png" alt="Sequifier" width="90%">
</p>


## What about AI agents?

You can of course develop a foundation modelling codebase from scratch with AI. In practice, this will often work well enough with small demo projects, but for larger training runs, mistakes are too expensive for this approach. The other disadvantage is that often AI will fill in technical decisions you haven't made, and these might be wrong. This can still happen when using AI to configure sequifier (which we recommend! It's a bit of a slog otherwise), but then you'll typically be able to see the misconfiguration in the config.


## Getting started

Install with `python -m pip install sequifier` in a Python 3.10+ environment.
The [CPU quickstart](documentation/workflows.md) generates its own CSV and
walks through training, prediction and visualization. Read it offline with
`sequifier docs workflows`.

Run `sequifier docs --help` to list topics, `sequifier docs train` for one
guide, or `sequifier docs > manual.md` to save the complete installed manual.

### The 101 tutorial: modelling sleep states

Data science tutorials frequently use the iris or titanic datasets to illustrate the core workflow. We have created a similar tutorial: [modelling transitions in sleep phases using sequifier](https://github.com/0xideas/sequifier-sleep). It is the simplest multivariate use case, with one categorical and one continuous variable, and can be run on almost any machine.

### Running a small pilot

With AI agent frameworks, such as Codex and Claude Code, it is easy to instruct an AI agent to build a small model prototype on data that you own and know, and work from there. It's worth being explicit about leveraging native sequifier features wherever possible, as they easily go off track and fill in (often imagined) gaps with custom scripts.


## What can I use it for?

Multivariate transformers have *many* applications.

These independent references illustrate some of them; inclusion does not imply that the cited work used or is affiliated with sequifier.

**Finance**

- Transaction Foundation Models ([Overview](https://sistemalabs.com/blog/shaping-the-problem), [EWE-1](https://sistemalabs.com/blog/introducing-ewe-1))
- Order Book Transformers ([TransLOB](https://arxiv.org/abs/2003.00130))
- Volatility Forecasting ([paper](https://www.sciencedirect.com/science/article/abs/pii/S0952197624003816))
- Macroeconomic Models ([BISTRO](https://www.bis.org/publications/bistro-general-purpose-oracle-macroeconomic-time-series))

**Health/Bio**

- Health Records ([BEHRT](https://www.nature.com/articles/s41598-020-62922-y), [Med-BERT](https://www.nature.com/articles/s41746-021-00455-y))
- Treatment Outcome Prediction ([G-Transformer](https://arxiv.org/abs/2406.05504))
- Health Trajectory Prediction ([ETHOS](https://www.nature.com/articles/s41746-024-01235-0))
- Glucose Forecasting ([GluForecast](https://arxiv.org/html/2606.18640v1))
- ECG rhythm/arrhythmia monitoring ([Heart Language Model](https://www.nature.com/articles/s41598-024-84270-x))

**Cybersecurity**

- Network Intrusion Detection ([paper](https://arxiv.org/pdf/2309.01070))
- Encrypted Traffic Analysis ([Criss-Cross Traffic Transformer](https://ieeexplore.ieee.org/document/11396346))
- Insider Threat Detection ([paper](https://www.nature.com/articles/s41598-025-12063-x))
- In-Vehicle Intrusion Detection ([paper](https://www.sciencedirect.com/science/article/abs/pii/S0950705124007251))
- IoT Anomaly Detection ([paper](https://www.sciopen.com/article/10.32604/cmc.2024.053765))
- System Logs Anomaly Detection ([DeepEAD](https://ieeexplore.ieee.org/document/10279563))

**Industrial & IoT**

- Remaining Useful Life Estimation ([paper](https://www.sciencedirect.com/science/article/abs/pii/S095219762400633X))
- Fault Diagnosis ([paper](https://www.sciencedirect.com/science/article/abs/pii/S0957582026001485))
- Anomaly Detection for Industrial Control Systems ([paper](https://onlinelibrary.wiley.com/doi/10.1155/2024/5459452))
- Soft Sensing ([Debutanizer](https://www.sciencedirect.com/science/article/abs/pii/S1876107024003249))
- Battery State-of-Health Estimation ([DS-transformer](https://www.nature.com/articles/s41598-026-52202-6))
- Production Line Modelling ([paper](https://www.sciencedirect.com/science/article/pii/S2212827126007791?))

**Agriculture & Environment**

- Soil Moisture Forecasting ([paper](https://link.springer.com/chapter/10.1007/978-3-032-19763-4_18))
- Crop Water Demand ([paper](https://www.mdpi.com/2073-4395/16/16/1600))
- Rainfall–runoff modelling ([paper](https://www.sciencedirect.com/science/article/abs/pii/S0022169422003560))
- Drought Forecasting ([paper](https://www.sciencedirect.com/science/article/abs/pii/S1364815225000787))
- Land Surface Dynamics ([paper](https://www.sciencedirect.com/science/article/abs/pii/S0022169425002446))

**Neuroscience**

- Neural Population Dynamics ([Neural Data Transformer](https://pmc.ncbi.nlm.nih.gov/articles/PMC10541112/))
- Neural + Motor Modelling ([Intracortical Motor Decoder](https://www.biorxiv.org/content/10.1101/2025.02.02.634313v1))
- fMRI State Prediction ([paper](https://arxiv.org/abs/2412.19814))
- Seizure Detection ([BIOT](https://arxiv.org/abs/2305.10351))
- Magnetoencephalography Data ([MEG-GPT](https://arxiv.org/abs/2510.18080))

**Animal Communication**

- Sperm Whales ([whale-gpt](https://github.com/0xideas/whale-gpt), [WhAM](https://github.com/Project-CETI/wham/))
- Bengalese Finches ([paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8746767/))
- Zebra Finches ([ZF-Aim](https://www.biorxiv.org/content/10.64898/2026.02.12.705387v1))

Sequifier aims to standardise model implementation across these fields, to make them comparable, transfer learnings between domains, and converge on optimal solutions faster.

## Materials

For a more detailed look at the core workflows and data requirements, please look at [workflows](./documentation/workflows.md)

To get the full documentation, visit [sequifier.com](https://sequifier.com)

For changes in each published version, see the [release notes](https://github.com/0xideas/sequifier/releases).


### System Requirements

Sequifier currently runs on MacOS and Linux.

## Citation

Please cite with:

```bibtex
@software{sequifier_2025,
  author = {Luithlen, Leon},
  title = {sequifier - transformers for multivariate sequence generation and representation learning},
  year = {2025},
  publisher = {GitHub},
  version = {v4.0.0.0},
  url = {https://github.com/0xideas/sequifier}
}

```
