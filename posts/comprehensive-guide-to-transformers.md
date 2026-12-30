---
title: "A Complete Learning Path To Transformers (With Guide To 23 Architectures)"
date: 2021-05-28
description: "Transformers, introduced in 2017 by Ashish Vaswani, et al., began a revolution in deep learning. The attention mechanism incorporated in Transformers led to numerous researches in different..."
tags: ["transformers", "nlp", "computer-vision", "deep-learning", "generative-models"]
category: "NLP"
kind: "Blog"
publication: Analytics India Magazine
aim_url: "https://analyticsindiamag.com/a-complete-learning-path-to-transformers/"
source_docx: "Comprehensive Guide To Transformers.docx"
---
Transformers, introduced in 2017 by Ashish Vaswani, et al., began a revolution in deep learning. The attention mechanism incorporated in Transformers led to numerous researches in different domains, though the original Transformers were meant only for natural language processing. This article discusses most of the transformers, introduced so far, spanning different domains starting from NLP, to Image processing, to Video generation.

Transformers overcame difficulties faced by recurrent neural networks (RNNs) such as memory constraints due to serially processing a lot of parameters at each time step and failure to effectively utilize parallel processing hardware systems such as GPUs and TPUs. Moreover, Transformers can handle sequential data and contextual data that a convolutional neural network lacks. There are a couple of libraries released exclusively for Transformers, their functionalities and their variants, including [HuggingFace](https://github.com/huggingface/transformers/#model-architectures) and [Self-AttentionCV](https://analyticsindiamag.com/pytorch-code-for-self-attention-computer-vision/).

Read more [here](https://analyticsindiamag.com/why-transformers-play-a-crucial-role-in-nlp-development/).

## Natural Language Processing

### 1| BERT

When language modeling architectures read a text sentence either from left to right or from right to left, BERT, the Bidirectional Encoder Representations from Transformers reads a sentence in whole in both directions. It demonstrated that it can understand the context of text very well. When building an end-to-end language model is costly because of numerous parameters that take several hours to train, BERT was developed by Google to be used as a pre-trained base for language modeling. BERT still continues to be one of the preferred pre-trained models though many variants and extensions have been developed after BERT.

Read more about BERT [here](https://analyticsindiamag.com/how-i-used-bidirectional-encoder-representations-from-transformers-bert-to-analyze-twitter-data/).

### 2| Transformer XL

Transformer XL is a large size transformer, developed to address a few issues faced by BERT. BERT can handle only a fixed sized input. BERT could not have variable length inputs, while real-world text sentences possess sentences of different lengths. Transformer XL can take text sentences of different lengths as its input. This helps Transformer XL give more importance to context yield by a whole sentence. To do this, Transformer XL stores hidden states of the previous steps and uses them in the current time-step.

Read more [here](https://analyticsindiamag.com/what-is-transformer-xl/).

### 3| XL-Net

XL-Net is an extension of Transformer XL with a few more improvements. It resolves an important problem that the baseline BERT faced. BERT infers next words based on a probability distribution, while the predicted words are almost independent to each other. This sometimes affects the context of predicted sentences. XL-Net introduced a bi-directional positional encoder that could solve this problem.

Read more [here](https://analyticsindiamag.com/guide-to-xlnet-for-language-understanding/).

### 4| RoBERTa

RoBERTa, introduced by Facebook AI Research, is a 350-million-parameter Language Transformer built with BERT’s template. This model was trained with more data than BERT for a very long duration of more than 25,000 GPU hours to generalize it among different tasks. A couple of variants of RoBERTa were introduced in a task-specific manner with minor modifications.

Read more about RoBERTa and its variants [here](https://analyticsindiamag.com/nlp-models-bert-state-of-the-art-glue-baseline-language/).

### 5| ALBERT

The goal of releasing BERT - use as a pre-trained model with fine-tuning as per task - became impractical in many situations because of the number of parameters that BERT has. In this scenario, ALBERT, A Lite BERT was introduced with 90% reduction in parameters while performing close to the baseline BERT. ALBERT implements multi-head attention layers that share parameters. Since parameters are shared across layers, the total number of parameters is contained greatly while improving the performance by stacking multiple layers.

Read more [here](https://analyticsindiamag.com/complete-guide-to-albert-a-lite-bertwith-python-code/).

### 6| DistilBERT

DistilBERT is a variant of BERT developed with an objective identical to that of ALBERT. DistilBERT has 40% fewer parameters than the baseline BERT while retaining 97% performance of the baseline. Further, it consumed a relatively small training duration compared to the baseline BERT. It was reported that DistilBERT’s training was 60% faster than the baseline BERT. The model was trained exclusively for Next Sentence Prediction with Dynamic Masking principle. To reduce the number of parameters, DistilBERT used almost half of the layers compared to the baseline BERT. In addition, it removed an embedding layer and a pooling layer. Its pre-trained version is available for deployment through the HuggingFace library.

Read more [here](https://analyticsindiamag.com/python-guide-to-huggingface-distilbert-smaller-faster-cheaper-distilled-bert/).

### 7| ELECTRA

ELECTRA is a yet efficient model that surpassed every other model released before it by compute power, training time and data requirements. BERT and other variants discussed above use language masking to train the model. While 15% of training data was masked, the models were trained to find those masked tokens. 85% remaining data was used to find the 15% masked data. This became the major reason BERT and its variants required a large amount of data. ELECTRA uses a BERT-like model to generate tokens from masks, and it identifies whether the generated token is original or masked while providing it to the generator. Thus ELECTRA behaves as a discriminator and trains with minimal data to achieve extraordinary performance.

Read more [here](https://analyticsindiamag.com/how-electra-outperforms-roberta-albert-and-xlnet/).

### 8| DeBERTa

DeBERTa, another variant of BERT, introduced disentangled attention mechanism and enhanced mask decoder that improve model performance significantly. Disentangled attention mechanism suggests two vector representations for each input token, one to represent the word and another to represent the position. Further, enhanced mask decoder suggests absolute positioning of input masks that can help generate tokens efficiently. DeBERTa, developed by Microsoft, outperformed every other BERT variant.

Read more [here](https://analyticsindiamag.com/microsofts-new-bert-model-surpasses-human-performance-on-superglue-benchmark/).

### 9| Reformer

Google’s Reformer made Transformers more efficient with three new techniques: Locality-sensitive hashing attention, Chunked feed forward layers, and Reversible residual layers. These techniques help improve memory consumption and efficiency. This Reformer, unlike other Transformers, can generate very long sentences with great context retention. Because of its robustness, Reformer can be applied to different domains such as image, video and music generation, and time-series analysis.

Read more [here](https://analyticsindiamag.com/hands-on-guide-to-reformer-the-efficient-transformer/).

### 10| Evolved Transformer

Google’s attempt to find a well performing transformer in the task of Neural Machine Translation through its Neural Architecture Search (NAS) resulted in the Evolved Transformer. This AI developed Evolved Transformer outperformed any other human developed Transformer variant, during its publication, in the famous translation benchmark - WMT tasks. The Evolved Transformer has a few architectural modifications in the attention block and the convolution block of the original Transformer, while the functionality remains almost unchanged.

Read more [here](https://analyticsindiamag.com/hands-on-guide-to-the-evolved-transformer-on-neural-machine-translation/).

### 11| GPT-3

Which transformer is the biggest one? The obvious answer is GPT-3. GPT stands for Generative Pre-Training Transformer. The first version, the GPT, was released before BERT with just 110 million parameters. OpenAI has released the latest version of GPT, the GPT-3, in 2020. It has 175 billion parameters being trained on enormous data that no other model has been trained with. Being trained with a variety of data, GPT-3 can generate text, even codes, in many domains with great contextual accuracy. While a large community celebrates GPT-3, its size makes it practically non-deployable in all devices.

Read more [here](https://analyticsindiamag.com/open-ai-gpt-3-language-model/).

### 12| ENCONTER

While text generating models behave like a poet or a writer in generating texts as they wish, control over generated text becomes crucial to improve reliability on text generators. ENCONTER can generate constrained texts with entities as constraints. For example,if this model is provided with the job title and skills of the job seeker, it can generate a job description.

Read more [here](https://analyticsindiamag.com/complete-guide-to-enconter-entity-constrained-insertion-transformer-for-language-modeling/).

### 13| CTRL

Salesforce’s CTRL, the Conditional Transformer Language model, supports control on text generation via many attributes, called control codes. Attributes can be adjusted finely to obtain texts to human expectations. Texts can be conditioned by date, time, contents, names, and evel URLs. While the next word is conditioned on the previous words in other language models, CTRL conditions the prediction on a control code also.

Read more [here](https://analyticsindiamag.com/guide-to-salesforces-ctrl-conditional-transformer-language-model/).

## Image Processing

### 14| Vision Transformer

When Transformers are thought to be confined to Natural Language Processing, Vision Transformer broke that rule. It proved that attention mechanisms can effectively process images also. It breaks an image into many patches and feeds the model with a sequence of these patches. Vision Transformer learned the key features greatly and surpassed most convolutional neural network models in its time. Vision Transformer opened a new gate to address tasks from many domains with Transformers.

Read more [here](https://analyticsindiamag.com/hands-on-vision-transformers-with-pytorch/).

### 15| DeiT

When Vision Transformer outperformed many carefully-curated CNNs on ImageNet dataset, it needed a lot of external data along with ImageNet. Because of more data, the Vision Transformer required more compute power also. In this scenario, DeiT, the Data Efficient Image Transformer was introduced, that was trained only on ImageNet with relatively less compute power, while achieving a new milestone on top-1 accuracy scale. While the Vision Transformer employed a multi-layer perceptron as decision head, DeiT employed a linear classifier.

Read more [here](https://analyticsindiamag.com/introducing-deit-data-efficient-image-transformers/).

### 16| DALL.E

In continuation with the tremendous success of GPT-3, OpenAI released DALL.E, a text-image inter-domain transformer - a variant of GPT-3. DALL.E was trained with a series of texts and corresponding images, such that if a text prompt is provided to the model, it can generate an image or a set of images regarding the prompt. Generated image can be controlled by providing texts with more attributes.

Read more [here](https://analyticsindiamag.com/openais-dall-e-can-create-images-from-text-prompts/).

### 17| Image-Recipe Hierarchical Transformer

Amazon’s Image-Recipe Hierarchical Transformer is another inter-domain transformer that can output the recipe if it is provided with a photograph of food, or vice-versa. It employs a hierarchical transformer architecture with two parallel encoders, one for image and another for recipe text. It is robust enough to train either with image-recipe pairs in a supervised mode or recipe-only in a self-supervised mode.

Read more [here](https://analyticsindiamag.com/amazons-cross-modal-recipe-retrieval-transformer/).

### 18| DETR

DETR, the Detection Transformers, is a mixed variant of a CNN and a Transformer that detects objects in an image with bounding boxes. DETR employs a CNN as a feature extractor and a transformer encoder to further proceed with the extracted features. It greatly performs in object detection, classification and localization, close to well-acclaimed CNN-only models. Further, fine-tuning of DETR can be achieved with unannotated image data in an unsupervised manner. This approach of DETR is called UpDETR.

Read more about DETR [here](https://analyticsindiamag.com/object-detection-with-transformers/) and UpDETR [here](https://analyticsindiamag.com/how-to-detect-objects-with-detection-transformers/).

### 19| Point Transformer

3D data is collected mostly in point-cloud form. Point-clouds have data points in sparse sets. Since the attention mechanism is basically a set operator, point-cloud data can be effectively and efficiently processed by transformer architectures. Many contemporary researches have been made recently to develop Transformers for point-cloud 3D data, and they are successful in accomplishing state-of-the-art results in the respective tasks they have been applied with.

Read more [here](https://analyticsindiamag.com/how-point-transformer-excels-in-3d-image-processing/).

## Medical Image Segmentation

### 20| Medical Transformer

Though image segmentation is widely applied in many fields such as autonomous driving, robot navigation, and virtual reality, Medical Image Segmentation is the most critical application among all. Transformer architecture with some minor modifications resulted in the Medical Transformer, meant exclusively for Medical Image Segmentation with greater accuracy.

Read more [here](https://analyticsindiamag.com/guide-to-medical-transformer-attention-for-medical-image-segmentation/).

### 21| TransUNet

TransUNet is a great blend of convolutional neural networks and Transformers. Following the successes of skip-connections of the UNet architecture and attention mechanisms of the Transformer architecture, TransUNet was developed to incorporate those functionalities in one architecture. TransUNet captures the local features with convolutional layers, while it captures the global contexts with Transformer layers. TransUNet outperformed the CNN-only UNet versions in Medical Image Segmentation.

Read more [here](https://analyticsindiamag.com/hands-on-transunet-transformers-for-medical-image-segmentation/).

## Video Processing

### 22| Video GPT

Video GPT, the video generating Transformer, has a carefully curated architecture that incorporates a Vector Quantized Variational AutoEncoder (VQ-VAE) and self-attention blocks to learn from raw videos and to generate high quality video outputs. This architecture follows the footprints of the original GPT architecture. It generates realistic videos conditioned by sampling that compete with GANs.

Read more [here](https://analyticsindiamag.com/guide-to-video-gpt-a-transformer-based-architecture-for-video-generation/).

### 23| TimeSformer

Facebook AI Research developed a Transformer-only architecture called TimeSformer, exclusively for video processing. TimeSformer outshined most CNN-only models and CNN-Transformer blends in real-time video processing tasks such as Kinetics-400 and Kinetics-600. This Transformer captures both local and global relationships among image patches to achieve greater results. Moreover, TimeSformer is more compute-efficient compared to its competitors that struggle with heavy computation needs caused by 3D convolutional neural networks.

Read more [here](https://analyticsindiamag.com/behind-facebooks-timesformer-a-new-video-architecture-based-purely-on-transformers/).

### References and Further Reading

Got interested in Transformers? Read more about Transformers, a few more interesting variants and their implementation with the following resources.

[The Original Transformer](https://arxiv.org/abs/1706.03762)

[When Transformers Fail](https://analyticsindiamag.com/when-transformers-fail/)

[What Is Transformer-iN-Transformer?](https://analyticsindiamag.com/what-is-transformer-in-transformer/)

[BAIDU's ERNIE 2.0 Gets NLP Top Honours, Eclipses BERT & XLNet](https://analyticsindiamag.com/baidus-ernie-2-0-gets-nlp-top-honours-eclipses-bert-xlnet/)

[This New BERT Is Way Faster & Smaller Than The Original](https://analyticsindiamag.com/this-new-bert-is-way-faster-smaller-than-the-original/)

[Thinking Beyond Transformers: Google Introduces Performers](https://analyticsindiamag.com/transformers-attention-google-introduces-performers/)

[How To Use BERT Transformer For Grammar Checking?](https://analyticsindiamag.com/how-to-use-bert-transformer-for-grammar-checking/)

[Meet Linformer: The First Ever Linear-Time Transformer Architecture By Facebook](https://analyticsindiamag.com/meet-linformer-the-first-ever-linear-time-transformer-architecture-by-facebook/)
