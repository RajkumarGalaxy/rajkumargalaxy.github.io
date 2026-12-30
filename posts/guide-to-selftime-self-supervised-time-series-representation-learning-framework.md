---
title: "Guide to SelfTime: Self-supervised Time Series Representation Learning Framework with Python code"
date: 2021-03-22
description: "Time-series forecasting is one of the most widely dealt with machine learning problems ever. Time series forecasting finds crucial applications in various fields including signal communication,..."
tags: ["python", "time-series", "deep-learning", "computer-vision"]
category: "Time-series"
kind: "Review Article"
publication: Analytics India Magazine
aim_url: "https://analyticsindiamag.com/guide-to-selftime-self-supervised-time-series-representation-learning-framework-with-python-code/"
cover: /assets/blog/guide-to-selftime-self-supervised-time-series-representation-learning-framework/img1.webp
source_docx: "SelfTime.docx"
---
Time-series forecasting is one of the most widely dealt with machine learning problems ever. Time series forecasting finds crucial applications in various fields including signal communication, climate, space science, healthcare, financial and marketing industries. Deep learning models outshine in time series analysis nowadays with great performance in various public datasets.

The key idea of deep learning models is to learn the inter-sample relationships to predict the future. However, intra-temporal relationships among different features within a sample are hardly dealt with. Extracting intra-temporal relationships yields better pattern understanding in the time series representation learning even with fewer data samples. Without an intra-temporal relationship extraction system, a deep learning model becomes data-hungry and requires a lot of manually-annotated tabular data for supervised training.

Present self-supervised representation learning approaches let models train with unannotated as well as fewer data. Self-supervised learning approaches yield huge success in different computer vision tasks including image inpainting, video inpainting, object tracking, rotation prediction and pace prediction. However, these approaches fail to capture the complete temporal-relationships in the case of high-dimensional time series structured data.

Haoyi Fan and Fengbin Zhang of Harbin University of Science and Technology, China and Yue Gao of Tsinghua University, China introduced SelfTime, the Self-supervised Time Series Representation Framework. This framework explores inter-sample relationships among subsequent samples and intra-temporal relationships within each sample to capture the underlying spatial and temporal patterns in an unannotated structured time series dataset.

### How does SelfTime work?

A sample or a piece of a sample taken for exploring the pattern is called an anchor sample or an anchor piece respectively. In the case of inter-sample relation reasoning, a sample is taken as an anchor and is transformed using the standard augmentation method to develop a new transformed-time-series sample that is denoted the positive sample. Another real sample is taken from some nearer time scale and is denoted the negative sample. Inter-sample relation reasoning is captured between these positive and negative samples.

![Figure 2](/assets/blog/guide-to-selftime-self-supervised-time-series-representation-learning-framework/img2.webp)

Concept of inter-sample relation reasoning and Intra-temporal relation reasoning ([Source](https://arxiv.org/pdf/2011.13548v1.pdf))

On the other hand, a sample of interest is broken into pieces to learn intra-temporal relationships. One of the broken pieces is taken as an anchor and the rest are called references. Intra-temporal relation reasoning is performed between the anchor and each of the references individually. The number of references for each anchor can be varied based on the problem. If three references are chosen for analysis, it is termed 3-scale temporal relations and the references are called short-term, middle-term and long-term relations based on the temporal distance between the anchor and references.

A shared representation learning backbone is developed with two relation-reasoning-heads based on the inter-sample relations and the intra-sample relations extracted separately. Finally, the time series representations are extracted from unlabeled data by supervising the two different relation-reasoning-heads. Since SelfTime explores in-depth relationships among different data samples and different time pieces, it exhibits extraordinary performance in representation learning of time series data, especially high-dimensional data.

![Figure 3](/assets/blog/guide-to-selftime-self-supervised-time-series-representation-learning-framework/img3.webp)

Architecture of SelfTime framework ([Source](https://github.com/haoyfan/SelfTime/blob/master/img/method.jpg))

### Python implementation of SelfTime

The desired requirements for SelfTime architecture building are Python 3.6 or 3.7, Pytorch 1.4.0 and CUDA GPU runtime. The following command downloads the [source code](https://github.com/haoyfan/SelfTime) to the local machine.

```python
!git clone https://github.com/haoyfan/SelfTime.git
```

Output:

![Figure 4](/assets/blog/guide-to-selftime-self-supervised-time-series-representation-learning-framework/img4.webp)

Verify proper download by exploring the SelfTime directory using the command,

```python
!ls SelfTime
```

Output:

![Figure 5](/assets/blog/guide-to-selftime-self-supervised-time-series-representation-learning-framework/img5.webp)

Change directory to run the containing files using the following line-magic command

```python
%cd SelfTime/
```

The following command pre-trains the inter-sample relation head-on in-built CricketX dataset

```python
!python train_ssl.py --dataset_name CricketX --model_name InterSample
```

The following command pre-trains the intra-temporal relation head-on in-built CricketX dataset

```python
!python train_ssl.py --dataset_name CricketX --model_name IntraTemporal
```

The following command pre-trains SelfTime model on in-built CricketX dataset

```python
!python train_ssl.py --dataset_name CricketX --model_name SelfTime
```

Output:

![Figure 6](/assets/blog/guide-to-selftime-self-supervised-time-series-representation-learning-framework/img6.webp)

Once trained the framework parts separately, the three parts of the framework can be evaluated on the test data. The following commands evaluate the three networks on the in-built CricketX data’s test set.

```python
!python test_linear.py --dataset_name CricketX --model_name InterSample
!python test_linear.py --dataset_name CricketX --model_name IntraTemporal
!python test_linear.py --dataset_name CricketX --model_name SelfTime
```

Finally, supervised training of the whole framework based on the pre-trained individual networks can be performed using the following command. This training is governed by early stopping based on on-time evaluation performance.

```python
!python train_test_supervised.py --dataset_name CricketX --model_name SupCE
```

A portion of the output:

![Figure 7](/assets/blog/guide-to-selftime-self-supervised-time-series-representation-learning-framework/img7.webp)

The results of the final supervised training are stored in a new directory called ‘results’. Model performance can be explored by visualizing the losses and other metrics over iterations.

### Performance of SelfTime

SelfTime has been evaluated and compared with other well-acclaimed models using public time-series datasets such as CricketX, UWaveGestureLibraryAll (UGLA), DodgerLoopDay (DLD), and InsectWingbeatSound (IWS) from the [UCR Time Series](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/) Archive, and the bearing datasets [XJTU2](https://biaowang.tech/xjtu-sy-bearing-datasets/) and [MFPT](https://www.mfpt.org/fault-data-sets/).

Transformed data samples are generated by augmenting the magnitude domain and the time domain such as jittering, scaling, cutout, magnitude warping, time warping, window warping and window slicing. These transformed samples are used as positive samples to extract inter-sample relationships. All the recent state-of-the-art models have undergone identical augmentations to justify comparisons.

![Figure 8](/assets/blog/guide-to-selftime-self-supervised-time-series-representation-learning-framework/img8.webp)

Different transformations performed on real data (blue in colour) to generate positive samples (red in colour).

SelfTime massively outperforms recent state-of-the-arts in time-series domain namely, Triplet Loss model (2019), Deep InfoMax (2019), Forecast (2020), Transformation (2020), SimCLR (2020) and Relation (2020).

![Figure 9](/assets/blog/guide-to-selftime-self-supervised-time-series-representation-learning-framework/img9.webp)

Qualitative comparison of state-of-the-art models with SelfTime on UGLA classification dataset. Classes are differentiated using different colours. SelfTime classifies the classes clearly.

#### Further reading

- [Original research paper](https://arxiv.org/abs/2011.13548v1)
- [Source code repository](https://github.com/haoyfan/SelfTime)
