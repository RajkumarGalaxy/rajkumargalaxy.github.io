---
title: "What is GSDT: GNNs for Simultaneous Detection and Tracking"
date: 2021-04-05
description: "Multi-Object Tracking, also called the MOT, is the detection and follow-up of multiple moving objects at the same time in a dynamic environment. It finds crucial applications including autonomous..."
tags: ["python", "graph-neural-networks", "computer-vision", "deep-learning", "pytorch"]
category: "Computer Vision"
kind: "Review Article"
publication: Analytics India Magazine
aim_url: "https://analyticsindiamag.com/gsdt-gnns-for-simultaneous-detection-and-tracking/"
cover: /assets/blog/what-is-gsdt-gnns-for-simultaneous-detection-and-tracking/img1.webp
source_docx: "GSDT_ Joint MOT using GNN.docx"
---
Multi-Object Tracking, also called the MOT, is the detection and follow-up of multiple moving objects at the same time in a dynamic environment. It finds crucial applications including autonomous vehicles, robot navigation, security surveillance, medical imaging and sports analysis. Multi-Object Tracking comprises two key challenges, namely, object detection and data association. Object detection is performed by a neural network that looks for the objects of interest, whereas, data association is performed by a time-lapse-aware neural network that looks for correspondences between the same object in two different frames. Traditional multi-object tracking approaches to train the object detection network and the data association network separately. These networks are optimized separately to obtain better performance in their parts of the job. This strategy fails to handle object detection and data association end-to-end in machine learning modeling, though these tasks rely wholly on each other. This issue limits improvement in performance beyond a certain level.

A few recent approaches introduced joint multi-object tracking to tackle the above-said problem. Some attempted tracking objects individually and independently that easily resolved the data association problem, but they led to a new problem. They ignored object-object relationships as they started tracking objects individually. Object-object relationships are crucial in identifying relative patterns among objects. On the other hand, some approaches attempted, including object-object relationships, but they necessitated training object detectors separately.

To this end, Yongxin Wang, Kris Kitani, Xinshuo Weng of the Robotics Institute, Carnegie Mellon University has developed an end-to-end trainable joint Multi-Object Tracking architecture using Graphical Neural Networks that is named GSDT, the abbreviation for GNNs for Simultaneous Detection and Tracking. GSDT models object-object relationships for both the data association and object detection. It follows the joint multi-object tracking strategy; thus it can be trained and optimized as a whole. It employs Graphical Neural Networks to obtain more discriminative features. This model achieves state-of-the-art results in various public multi-object datasets, including MOT15, MOT16, MOT17 and MOT20.

![Figure 2](/assets/blog/what-is-gsdt-gnns-for-simultaneous-detection-and-tracking/img2.webp)

A sample Multi-object tracking on MOT20 dataset using the GSDT model ([source](https://www.xinshuoweng.com/papers/GSDT/main2.gif))

## How GSDT differs from competing models

![Figure 3](/assets/blog/what-is-gsdt-gnns-for-simultaneous-detection-and-tracking/img3.webp)

The training strategy of GSDT compared to the previous works ([source](https://www.xinshuoweng.com/papers/GSDT/slides.pdf))

In GSDT, two images from successive frames and tracklets from the previous frame are given to the model as inputs. The model attempts to detect the objects in the current frame with these inputs and associate those detected objects with the tracklets of the previous frame. By associating the tracklets to the objects, the model decides iteratively whether to continue using a specific tracklet or to discontinue it or to initiate a new tracklet at the current frame.

![Figure 4](/assets/blog/what-is-gsdt-gnns-for-simultaneous-detection-and-tracking/img4.webp)

An overview of the GSDT Architecture ([source](https://arxiv.org/pdf/2006.13164v2.pdf))

An object detector and a re-identification module are used in GSDT to detect multiple objects and associate them simultaneously. In addition, graphical neural networks are used to extract and learn features and improve both object detection and data association performances. In short, the GSDT architecture is composed of four modules, namely, GNNs-based feature extraction module, node feature aggregation module, object detection module and data association module.

![Figure 5](/assets/blog/what-is-gsdt-gnns-for-simultaneous-detection-and-tracking/img5.webp)

Functional overview of node feature aggregation ([source](https://arxiv.org/pdf/2006.13164v2.pdf))

## Python implementation of GSDT

1. GSDT requires a PyTorch environment with CUDA enabled GPU runtime. Download the source codes from the official repository.

```python
!git clone https://github.com/yongxinw/GSDT.git
```

Output:

![Figure 6](/assets/blog/what-is-gsdt-gnns-for-simultaneous-detection-and-tracking/img6.webp)

1. Change the directory to refer to the downloaded GSDT and explore its contents.

```python
%cd /content/GSDT/
!ls -p
```

Output:

![Figure 7](/assets/blog/what-is-gsdt-gnns-for-simultaneous-detection-and-tracking/img7.webp)

1. GSDT works well with Anaconda-3 distribution. Download and install if the local machine does not have a conda environment.

```python
!wget https://repo.anaconda.com/archive/Anaconda3-2020.02-Linux-x86_64.sh
!bash Anaconda3-2020.02-Linux-x86_64.sh
```

Output:

![Figure 8](/assets/blog/what-is-gsdt-gnns-for-simultaneous-detection-and-tracking/img8.webp)

1. Enable and activate the conda environment.

!bash

1. Inside the conda’s base environment, provide the following command.

```bash
conda create -n dev python=3.6
```

A part of Code and Output:

![Figure 9](/assets/blog/what-is-gsdt-gnns-for-simultaneous-detection-and-tracking/img9.webp)

1. Activate conda’s development environment using the following command and run the following steps inside the development environment only.

```bash
conda activate dev
```

1. Install the dependencies in the development environment by running pip command in recursion.

```bash
pip install -r requirements.txt
```

A part of Code and Output:

![Figure 10](/assets/blog/what-is-gsdt-gnns-for-simultaneous-detection-and-tracking/img10.webp)

1. Install the PyTorch version 1.7.0 that is compatible with the CUDA version 10.2. Anaconda distribution comes with CUDA 10.2 by default.

```bash
pip install torch==1.7.0
```

1. Install the PyTorch Geometric package

```bash
bash install_pyg.sh CUDA_version=cu102
```

Output:

![Figure 11](/assets/blog/what-is-gsdt-gnns-for-simultaneous-detection-and-tracking/img11.webp)

1. Build Deformable Convolutional Neural Network version 2 from the source file using the following command successively.

```bash
cd ./src/lib/models/networks/DCNv2
bash make.sh
```

1. Download the dataset from [MOT15](https://motchallenge.net/data/2D_MOT_2015/) and [MOT20](https://motchallenge.net/data/MOT20/) challenges. Once the dataset is ready, the following commands generate labels corresponding to the objects.

```python
cd src
python gen_labels_15.py
python gen_labels_20.py
```

1. Download the pre-trained models corresponding to the [MOT15](https://drive.google.com/file/d/1K_6yN1jD7fpmGN23Z4NgsROO5mZRf6ay/view?usp=sharing) dataset and [MOT20](https://drive.google.com/file/d/1cX92Sp9NpWmL-UwAQJyR88AjGp6UpOgW/view?usp=sharing) dataset and their weights and move them to /content/GSDT/experiments. Perform sample evaluation on two frames from the datasets, each using the following commands successively.

```python
cd ./experiments
track_gnn_mot_AGNNConv_RoIAlign_mot15.sh model_mot15
track_gnn_mot_AGNNConv_RoIAlign_mot20.sh model_mot20
```

## Performance of GSDT

GSDT has been evaluated on the open challenges MOT15, MOT16, MOT17 and MOT20. Compared with competing models, the model has been submitted by its authors to the official [leaderboard](https://motchallenge.net/results/MOT15/?det=All) of the MOT challenge. Models are evaluated based on numerous standard metrics including MOTA, IDF1, MT, ML and IDS.

![Figure 12](/assets/blog/what-is-gsdt-gnns-for-simultaneous-detection-and-tracking/img12.webp)

A sample multi-object tracking on MOT20 dataset using the GSDT model ([Source](https://www.xinshuoweng.com/papers/GSDT/main1.gif))

![Figure 13](/assets/blog/what-is-gsdt-gnns-for-simultaneous-detection-and-tracking/img13.webp)

A sample multi-object tracking on MOT17 dataset using the GSDT model ([Source](https://www.xinshuoweng.com/papers/GSDT/main3.gif))

GSDT greatly outperforms most of the well-acclaimed models including DMT, LIF\_TsimInt, MDP\_SubCNN, CDA\_DDAL, MPNTrack, EAMTT, AP\_HWDPL, NOMTwSDP, RAR15, Tube\_TK, CTrackerV1, CTTrack17, SORT20 and POI. GSDT is recognized as the state-of-the-art in the MOT challenge during its publication.

![Figure 14](/assets/blog/what-is-gsdt-gnns-for-simultaneous-detection-and-tracking/img14.webp)

A sample multi-object tracking on MOT17 dataset using the GSDT model ([Source](https://www.xinshuoweng.com/papers/GSDT/main4.gif))

### Further reading

- [Original research paper](https://arxiv.org/abs/2006.13164v2)
- [Source code repository](https://github.com/yongxinw/GSDT)
- [Official website](https://www.xinshuoweng.com/projects/GSDT/)
- [MOT Challenge Leaderboard](https://motchallenge.net/results/MOT15/?det=All)
