---
title: "Introduction to SIREN: Sinusoidal Representation Networks for Implicit Neural Representations"
date: 2021-03-19
description: "Implicit Neural Representations yield memory-efficient shape or object or appearance or scene reconstructions for various machine learning problems, including 2D/3D images, videos, audio and wave..."
tags: ["computer-vision", "python"]
category: "Computer Vision"
kind: "Review Article"
publication: Analytics India Magazine
aim_url: "https://analyticsindiamag.com/introduction-to-siren-sinusoidal-representation-networks-for-implicit-neural-representations/"
cover: /assets/blog/introduction-to-siren-sinusoidal-representation-networks-for-implicit-neural/img1.webp
source_docx: "SIREN.docx"
---
Implicit Neural Representations yield memory-efficient shape or object or appearance or scene reconstructions for various machine learning problems, including 2D/3D images, videos, audio and wave problems. However, present implicit neural representations employ non-periodic activation functions such as ReLU, tanh, sigmoid and softplus. ReLU is linear, continuous and differentiable to first-order, but it cannot be differentiated twice. On the other hand, a few variants of ReLU, tanh, sigmoid and softplus are twice-differentiable and continuous. But, these functions are unable to handle a physical signal’s spatial and temporal derivatives. Therefore, these functions fail to yield satisfactory reconstructions for complex and higher-order problems.

Vincent Sitzmann, Julien N. P. Martel, Alexander W. Bergman, David B. Lindell and Gordon Wetzstein of Stanford University have introduced a periodic activation network for representing higher-order complex problems. This periodic activation network produces the sine form of the input signal and is named Sinusoidal Representation Networks, shortly, SIREN. Because sinusoidal functions are differentiable to any degree, they help achieve precise 2D and 3D reconstructions along with their spatial and temporal derivatives. SIRENs are trained and validated for these representations using hyper networks with quick and accurate sine activation functions.

![Figure 2](/assets/blog/introduction-to-siren-sinusoidal-representation-networks-for-implicit-neural/img2.webp)

The generalized form of the problems that SIREN solves.

The SIREN helps modeling complex first-order and second-order ordinary differential equations (ODE) and partial differential equations (PDE), and solves them to great accuracy. The complex problems that the SIREN can solve include famous boundary value problems (BVP) and initial value problems (IVP) such as the Eikonal equations, the Poisson’s equations, the Helmholtz equation, the wave equation and the heat equation.

![Figure 3](/assets/blog/introduction-to-siren-sinusoidal-representation-networks-for-implicit-neural/img3.webp)

Comparison of SIREN with other competing implicit neural representation architectures for 2D image reconstruction task in PSNR (Peak Signal-to-Noise Ratio) scale ([Source](https://arxiv.org/abs/2006.09661)).

![Figure 4](/assets/blog/introduction-to-siren-sinusoidal-representation-networks-for-implicit-neural/img4.webp)

Reconstruction of 2D image, its first derivative and second derivative by softplus, ReLU PE, tanh and SIREN architectures over several iterations ([Source](https://vsitzmann.github.io/siren/img/poisson_convergence_15s_label.mp4))

![Figure 5](/assets/blog/introduction-to-siren-sinusoidal-representation-networks-for-implicit-neural/img5.webp)

Reconstruction of audio signal by ReLU, ReLU PE and SIREN architectures ([Source](https://vsitzmann.github.io/siren/))

![Figure 6](/assets/blog/introduction-to-siren-sinusoidal-representation-networks-for-implicit-neural/img6.webp)

Indoor video reconstruction by SIREN and ReLU architectures ([Source](https://vsitzmann.github.io/siren/))

![Figure 7](/assets/blog/introduction-to-siren-sinusoidal-representation-networks-for-implicit-neural/img7.webp)

Outdoor video reconstruction by SIREN and ReLU architectures ([Source](https://vsitzmann.github.io/siren/))

![Figure 8](/assets/blog/introduction-to-siren-sinusoidal-representation-networks-for-implicit-neural/img8.webp)

SIREN solves non-homogeneous Helmholtz equation over a few iterations while other functions fail at all ([Source](https://vsitzmann.github.io/siren/))

![Figure 9](/assets/blog/introduction-to-siren-sinusoidal-representation-networks-for-implicit-neural/img9.webp)

SIREN solves a wave equation over a few iterations while tanh function fails at all ([Source](https://vsitzmann.github.io/siren/))

![Figure 10](/assets/blog/introduction-to-siren-sinusoidal-representation-networks-for-implicit-neural/img10.webp)

Continuous 3D structure-aware Neural Scene Representation by SIREN: 3D reconstruction from a single-pose 2D image alone! ([Source](https://vsitzmann.github.io/siren/))

### Python Implementation

SIREN needs a GPU runtime, and PyTorch and conda environment. Download the source code into the local machine using the command,

!git clone https://github.com/vsitzmann/siren.git

Output:

![Figure 11](/assets/blog/introduction-to-siren-sinusoidal-representation-networks-for-implicit-neural/img11.webp)

Download the Anaconda-3 package using the following command, if the local machine does not have a conda environment.

```python
!wget https://repo.anaconda.com/archive/Anaconda3-2020.02-Linux-x86_64.sh
```

Output:

![Figure 12](/assets/blog/introduction-to-siren-sinusoidal-representation-networks-for-implicit-neural/img12.webp)

Install the downloaded Anaconda-3 package using the following command.

```python
!bash Anaconda3-2020.02-Linux-x86_64.sh
```

Enable the conda directory to run further commands,

```python
%cd content/siren/
!export PATH=~/anaconda3/bin:$PATH
!exec bash
```

and activate the environment and SIREN by providing the following commands inside the inner base mode command cell as shown below.

![Figure 13](/assets/blog/introduction-to-siren-sinusoidal-representation-networks-for-implicit-neural/img13.webp)

Activate SIREN,

```bash
conda activate siren
```

The following command performs experimental image training with SIREN.

```python
!python experiment_scripts/train_img.py --model_type=sine
```

The following command performs experimental audio training with SIREN on in-built audio clips.

```python
!python experiment_scipts/train_audio.py --model_type=sine --wav_path=<path_to_audio_file>
```

The following command performs experimental video training with SIREN on in-built bikes-video dataset.

```python
!python experiment_scipts/train_video.py --model_type=sine --experiment_name bikes_video
```

The following command performs experimental 3D-scene reconstruction on in-built Thai statue data by fitting a signed distance function (SDF) with SIREN.

```python
!python experiments_scripts/train_single_sdf.py --model_type=sine --point_cloud_path=<path_to_the_model_in_xyz_format> --batch_size=250000 --experiment_name=experiment_1
```

### Wrapping up

Apart from performing implicit neural representations on 2D/3D image, scene, video, audio datasets, the SIREN architecture is capable of solving complex higher-order differential equations, both ODE and PDE such as the wave equation, the heat equation, the Poisson’s equation, the Helmholtz equation and the Eikonal equations. SIREN’s periodic-activation-function approach may open a vast mathematical field of solving non-homogeneous and complex higher-order problems in the future.

#### References:

- [Original research paper](https://arxiv.org/abs/2006.09661)
- [Official website of SIREN](https://vsitzmann.github.io/siren/)
- [Source code Repository](https://github.com/vsitzmann/siren)
- [Simplified PyTorch implementation](https://colab.research.google.com/github/vsitzmann/siren/blob/master/explore_siren.ipynb)
- [SIREN in TensorFlow Playground](https://dcato98.github.io/playground/#activation=sine)
