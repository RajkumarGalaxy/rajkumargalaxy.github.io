---
title: "PyTorch Code for Self-Attention Computer Vision"
date: 2021-03-11
description: "As discussed in one of our articles, Self-Attention is gradually gaining prominent place from sequence modeling in natural language processing to Medical Image Segmentation. It replaces..."
tags: ["transformers", "computer-vision", "explainable-ai", "python", "numpy"]
category: "Computer Vision"
kind: "Tutorial"
publication: Analytics India Magazine
aim_url: "https://analyticsindiamag.com/pytorch-code-for-self-attention-computer-vision/"
cover: /assets/blog/pytorch-code-for-self-attention-computer-vision/img1.webp
source_docx: "Self-Attention-CV.docx"
---
As discussed in [one of our articles](https://analyticsindiamag.com/going-beyond-cnn-stand-alone-self-attention/), Self-Attention is gradually gaining prominent place from sequence modeling in natural language processing to Medical Image Segmentation. It replaces conventional recurrent neural networks and convolutional neural networks in many applications to achieve new state-of-the-art in respective fields. Transformers, its variants and extensions are well-utilizing self-attention mechanisms.

Self-Attention Computer Vision, known technically as self\_attention\_cv, is a PyTorch based library providing a one-stop solution for all of the self-attention based requirements. It includes varieties of self-attention based layers and pre-trained models that can be simply employed in any custom architecture. Rather than building the self-attention layers or blocks from scratch, this library helps its users perform model building in no-time. On the other hand, the pre-trained heavy models such as TransUNet, ViT can be incorporated into custom models and can finish training in minimal time even in a CPU environment! According to its contributors Adaloglou Nicolas and Sergios Karagiannakos, the library is still under development by updating the latest models and architectures.

We will explore the self-attention-based layers, blocks, and pre-trained models available in the library with randomly generated simple inputs in the sequel. The setup requires the PyTorch environment and Python 3.6+ to train and evaluate the models.

The following command installs the self\_attention\_cv library and its dependencies.

```python
!pip install self_attention_cv
```

Since the library and its modules run on top of the PyTorch framework, we need to import the framework.

```python
import torch
```

Self-Attention based layers, blocks, models are provided as modules of the self\_attention\_cv library and they can be imported as per need.

## Multi-head Attention

According to the authors of the paper, [Attention Is All You Need](https://arxiv.org/pdf/1706.03762.pdf), an attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum of the values. The weight assigned to each value is computed by a compatibility function of the query with the corresponding key.

![Figure 2](/assets/blog/pytorch-code-for-self-attention-computer-vision/img2.webp)

A single self-attention layer and a multi-head self-attention layer ([Source](https://arxiv.org/pdf/1706.03762.pdf)).

Queries are obtained from the previous decoded layer and the memory keys and values are obtained from the encoded layer’s output. These parameters are the vectors/matrices of text tokens in case of text processing, image patches in case of image processing, and sequence of images in case of video processing. A multi-head self-attention layer consists of a number of single self-attention layers stacked in parallel. Transformers heavily rely on this multi-head self-attention layer in every stage of its architecture. The following codes demonstrate an example of multi-head self-attention modules with randomly generated tokens each of dimension 64.

```python
from self_attention_cv import MultiHeadSelfAttention

model = MultiHeadSelfAttention(dim=64)
x = torch.rand(16, 10, 64)  # [batch, tokens, dim]
mask = torch.zeros(10, 10)  # tokens X tokens
mask[5:8, 5:8] = 1
y = model(x, mask)

print('Shape of output is: ', y.shape)
print('-'*70)
print('Output corresponding to the first token/patch in the first batch \n')
print(y.detach().numpy()[0][0])
```

![Figure 3](/assets/blog/pytorch-code-for-self-attention-computer-vision/img3.webp)

## Axial Attention

Axial attention is a special kind of self-attention layers collection incorporated in autoregressive models such as [Axial Transformers](https://arxiv.org/pdf/1912.12180.pdf) that take high-dimensional data as input such as high-resolution images. The following codes demonstrate Axial attention block implementation with randomly generated image data of size 64 by 64.

```python
# Axial Attention
from self_attention_cv import AxialAttentionBlock

model = AxialAttentionBlock(in_channels=256, dim=64, heads=8)
x = torch.rand(1, 256, 64, 64)  # [batch, tokens, dim, dim]
y = model(x)

print('Shape of output is: ', y.shape)
print('-'*70)
print('Output corresponding to the first token/patch in the first batch \n')
print(y.detach().numpy()[0][0])
```

![Figure 4](/assets/blog/pytorch-code-for-self-attention-computer-vision/img4.webp)

## Bottleneck Attention block

[Bottleneck Transformers](https://arxiv.org/pdf/2101.11605.pdf) employ multi-head self-attention layers in multiple computer vision tasks. The whole transformer block is available as a module in our library. The Bottleneck block is demonstrated in the following codes with randomly generated images of size 32 by 32.

```python
from self_attention_cv.bottleneck_transformer import BottleneckBlock
x = torch.rand(1, 512, 32, 32)
bottleneck_block = BottleneckBlock(in_channels=512, fmap_size=(32, 32), heads=4, out_channels=1024, pooling=True)
y = bottleneck_block(x)

print('Shape of output is: ', y.shape)
print('-'*70)
print('Output corresponding to the first patch in the first head, first batch \n')
print(y.detach().numpy()[0][0][0])
```

![Figure 5](/assets/blog/pytorch-code-for-self-attention-computer-vision/img5.webp)

## Vanilla Transformer Encoder

The encoder part of base Transformer architecture can be simply obtained using the module TransformerEncoder. The following codes demonstrate usage of this module with randomly generated tokens of dimension 64.

```python
# Transformer Encoder
from self_attention_cv import TransformerEncoder

model = TransformerEncoder(dim=64,blocks=6,heads=8)
x = torch.rand(16, 10, 64)  # [batch, tokens, dim]
mask = torch.zeros(10, 10)  # tokens X tokens
mask[5:8, 5:8] = 1
y = model(x,mask)

print('Shape of output is: ', y.shape)
print('-'*70)
print('Output corresponding to the first token/patch in the first batch \n')
print(y.detach().numpy()[0][0])
```

![Figure 6](/assets/blog/pytorch-code-for-self-attention-computer-vision/img6.webp)

## Vision Transformer

Vision Transformer (ViT) became popular with all kinds of computer vision tasks, achieving state-of-the-art performance in many applications at its publication time. Though few other latest architectures outperform ViT, most of them are built on top of it. The basic ViT is available as a module so that it can be simply used in any custom architecture. The following codes demonstrate the module’s usage with randomly generated 3-channel colored images of ize 256 by 256 in a 10-class classification problem.

```python
from self_attention_cv import ViT

model = ViT(img_dim=256, in_channels=3, patch_dim=16, num_classes=10,dim=512)
x = torch.rand(2, 3, 256, 256)
y = model(x) # [2,10]

print('Shape of output is: ', y.shape)
print('-'*70)
print('Output corresponding to the first image \n')
print(y.detach().numpy()[0])
```

![Figure 7](/assets/blog/pytorch-code-for-self-attention-computer-vision/img7.webp)

## Vision Transformer with ResNet50 backbone

The Vision Transformer backed with ResNet performs greatly with many of the computer vision tasks. The following codes demonstrate the corresponding module’s usage with randomly generated 3-channel colored images of size 256 by 256 in a 10-class classification problem.

```python
from self_attention_cv import ResNet50ViT

model = ResNet50ViT(img_dim=256, pretrained_resnet=False, 
                        blocks=6, num_classes=10, 
                        dim_linear_block=256, dim=256)
x = torch.rand(2, 3, 256, 256)
y = model(x) # [2,10]

print('Shape of output is: ', y.shape)
print('-'*70)
print('Output corresponding to the first image \n')
print(y.detach().numpy()[0])
```

![Figure 8](/assets/blog/pytorch-code-for-self-attention-computer-vision/img8.webp)

## TransUNet

[TransUNet](https://analyticsindiamag.com/hands-on-transunet-transformers-for-medical-image-segmentation/) is the present state-of-the-art architecture in Medical Image Segmentation tasks. This architecture is available as a module in the self\_attention\_cv library. The following codes demonstrate the module’s usage with randomly generated 3-channel colored images of dimensions 128 by 128. The output of the model built with this module corresponds to the dimensions of the input images.

```python
from self_attention_cv.transunet import TransUnet
x = torch.rand(2, 3, 128, 128)
model = TransUnet(in_channels=3, img_dim=128, vit_blocks=8,
vit_dim_linear_mhsa_block=512, classes=5)
y = model(x) # [2, 5, 128, 128]

print('Shape of output is: ', y.shape)
print('-'*70)
print('Output corresponding to the first image \n')
print(y.detach().numpy()[0][0])
```

![Figure 9](/assets/blog/pytorch-code-for-self-attention-computer-vision/img9.webp)

## 1D Absolute Positional Embeddings

Two forms of positional embeddings are fed into a self-attention layer to denote memory vectors’ position, namely, absolute positioning and relative positioning. Position-aware self-attention models exhibit memory efficiency and improved performance. Self-attention Computer Vision library has separate modules for absolute and relative position embeddings for 1D and 2D sequential data. The following codes demonstrate application of 1-dimensional absolute positional embedding of tokens of dimension 64 with the corresponding module.

```python
from self_attention_cv.pos_embeddings import AbsPosEmb1D

model = AbsPosEmb1D(tokens=20, dim_head=64)
# batch heads tokens dim_head
x = torch.rand(2, 3, 20, 64)
y = model(x)

print('Shape of output is: ', y.shape)
print('-'*70)
print('Output corresponding to the first token in the first head, first batch \n')
print(y.detach().numpy()[0][0][0])
```

![Figure 10](/assets/blog/pytorch-code-for-self-attention-computer-vision/img10.webp)

## 1D Relative Positional Embeddings

[Relative positional embedding](https://arxiv.org/abs/1803.02155) helps greater performance in Neural Machine Translation compared to absolute positional embedding. The following codes demonstrate the application of 1-dimensional relative positional embedding of tokens of dimension 64 with the corresponding module.

```python
from self_attention_cv.pos_embeddings import RelPosEmb1D

model = RelPosEmb1D(tokens=20, dim_head=64, heads=3)
x = torch.rand(2, 3, 20, 64)
y = model(x)

print('Shape of output is: ', y.shape)
print('-'*70)
print('Output corresponding to the first token in the first head, first batch \n')
print(y.detach().numpy()[0][0][0])
```

![Figure 11](/assets/blog/pytorch-code-for-self-attention-computer-vision/img11.webp)

## 2D Relative Positional Embeddings

The following codes demonstrate the 2-dimensional relative positional embedding module usage with input feature map patches of dimension 32 by 32.

```python
from self_attention_cv.pos_embeddings import RelPosEmb2D
dim = 32  # spatial dim of the feat map
model = RelPosEmb2D(
    feat_map_size=(dim, dim),
    dim_head=128)

x = torch.rand(2, 4, dim*dim, 128)
y = model(x)

print('Shape of output is: ', y.shape)
print('-'*70)
print('Output corresponding to the first patch in the first head, first batch \n')
print(y.detach().numpy()[0][0][0])
```

![Figure 12](/assets/blog/pytorch-code-for-self-attention-computer-vision/img12.webp)

References and Further reading:

- [Source code repository](https://github.com/The-AI-Summer/self-attention-cv)
- [Notebook with this article’s codes](https://github.com/RajkumarGalaxy/ML-Image-Processing/blob/master/self_attention_cv.ipynb)
- [Introduction to Self-attention](https://analyticsindiamag.com/going-beyond-cnn-stand-alone-self-attention/)
- [Research paper - Attention is all you need](https://arxiv.org/abs/1706.03762)
- [Research paper - Axial Transformers](https://arxiv.org/abs/1912.12180)
- [Research paper - Bottleneck Transformers](https://arxiv.org/abs/2101.11605)
- [Research paper - Self-attention with relative positioning](https://arxiv.org/abs/1803.02155)
