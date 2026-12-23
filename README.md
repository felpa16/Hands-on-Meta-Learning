# Meta-Learning and Domain Adaptation Across Digit Datasets

A model that reads handwritten digits almost perfectly can fail on the same digits when the background changes. This project studies how to close that gap when labels in the new domain are scarce or missing. It implements three meta-learning methods (**ProtoNet**, **MAML** and **ProtoMAML**) and one domain adaptation method (**DANN**) in PyTorch.

> 📄 **The complete report for this project, which includes methodology, results and analysis, can be found [here (English translation)](report/Report_EN.pdf) or [here (original Spanish version)](report/Informe_ES.pdf).**

*Advanced Computer Vision, Universidad de San Andrés. By Manuel Ramirez Silva and Felipe Laffaye.*

## The problem

The task is always the same: which digit is in the image? What changes is the domain:

- **MNIST:** handwritten digits on a plain background. The only labeled training domain.
- **MNIST-M:** MNIST digits blended with colored photo backgrounds.
- **SVHN:** photos of real house numbers.

| Method | Idea | What it sees from the new domain |
|---|---|---|
| **ProtoNet** | Classifies by distance to the average embedding of each class | K labeled examples per class, at test time |
| **MAML** | Learns initial weights that adapt in a few gradient steps | K labeled examples per class, at test time |
| **ProtoMAML** | MAML with its classifier initialized from ProtoNet's prototypes | K labeled examples per class, at test time |
| **DANN** | Trains the encoder to fool a domain classifier, so its features don't depend on the domain | Unlabeled images, during training |

All four share the same small four-layer CNN design. For the meta-learning methods, MNIST-M and SVHN images are first converted to look more like MNIST:

<img src="checkpoints/pipeline_mnistm.png" alt="Preprocessing stages applied to MNIST-M images" width="420">

## Results

### Meta-learning

Accuracy on 10-way episodes with K = 16 labeled examples per class (chance is 10%):

| Method | MNIST | MNIST-M | SVHN |
|---|---:|---:|---:|
| ProtoNet | 96.8% | 55.3% | 27.3% |
| MAML | 93.1% | 14.4% | 10.7% |
| **ProtoMAML** | **97.1%** | **64.6%** | **28.4%** |

![Accuracy against number of examples, for each method and domain](checkpoints/comparison_protonet_maml_protomaml.png)

### Domain adaptation (MNIST → MNIST-M)

| Model | MNIST | MNIST-M |
|---|---:|---:|
| Baseline (no adaptation) | 99.11% | 56.25% |
| **DANN** | 99.09% | **73.77%** |

In the t-SNE plots below, MNIST and MNIST-M embeddings (top row, colored by domain) are separated without adaptation and largely mixed with DANN:

![t-SNE of the embeddings before and after adaptation](checkpoints/dann_tsne_comparison.png)

## Conclusions

- **Unlabeled data from the target domain beat a few labeled examples.** DANN gained 17.5 points on MNIST-M without a single target label or any real loss on MNIST, and outperformed the best meta-learning method.
- **Initialization matters.** Plain MAML drops to near chance outside MNIST, while starting its classifier from prototypes makes ProtoMAML the best of the three.
- **Meta-learning alone could not bridge a large gap.** No method passed 28.4% on SVHN.
- **Less preprocessing worked better for DANN.** Feeding it plain resized RGB images gave markedly better results than the grayscale pipeline used for the other methods, probably because that pipeline discards useful color and texture. Weight decay and gradient clipping helped keep the adversarial training stable.

## Repository structure

```
├── data/
│   ├── prepare_datasets.py       # Loads and splits MNIST, MNIST-M and SVHN
│   ├── episodic_sampler.py       # Builds N-way K-shot episodes
│   └── preprocess.py             # Makes MNIST-M and SVHN resemble MNIST
├── models/
│   ├── protonet.py               # ProtoNet and the CNN encoder
│   ├── maml.py                   # MAML and ProtoMAML (second-order gradients)
│   └── dann.py                   # DANN, gradient reversal layer and baseline
├── eval/                         # Cross-domain evaluation and grid searches
├── dann_analysis.ipynb           # DANN results walkthrough (in Spanish)
├── checkpoints/                  # Trained weights, figures and grid search results
└── report/                       # Full report (English and Spanish)
```

## Running it

```bash
pip install torch torchvision numpy matplotlib scikit-learn opencv-python pillow scipy
```

MNIST and SVHN download automatically. MNIST-M has to be placed manually as follows:

```
data/mnist_m/
├── mnist_m_train/
├── mnist_m_train_labels.txt
├── mnist_m_test/
└── mnist_m_test_labels.txt
```

Then, from the root of the repository:

```bash
python -m models.protonet                           # train ProtoNet on MNIST
python -m models.maml                               # train MAML and ProtoMAML
python -m eval.evaluate_all                         # compare the three across domains
python -m models.dann --epochs 60 --head_dim 512    # train DANN and its baseline
```

ProtoNet must be trained before running the comparison, since its MNIST checkpoint is not included. These commands overwrite files in `checkpoints/`; use `--save_dir` to write elsewhere.

## References

- Snell et al., [Prototypical Networks for Few-shot Learning](https://arxiv.org/abs/1703.05175)
- Finn et al., [Model-Agnostic Meta-Learning](https://arxiv.org/abs/1703.03400) (MAML)
- Triantafillou et al., [Meta-Dataset](https://arxiv.org/abs/1903.03096) (ProtoMAML)
- Ganin et al., [Domain-Adversarial Training of Neural Networks](https://arxiv.org/abs/1505.07818) (DANN)
