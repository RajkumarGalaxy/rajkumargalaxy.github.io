---
title: "Getting Started With Object Detection Using TensorFlow"
date: 2021-05-17
description: "Object detection is the process of classifying and locating objects in an image using a deep learning model. Object detection is a crucial task in autonomous Computer Vision applications such as..."
tags: ["computer-vision", "tensorflow", "python", "keras", "explainable-ai"]
category: "Computer Vision"
kind: "Tutorial"
publication: Analytics India Magazine
aim_url: "https://analyticsindiamag.com/object-detection-using-tensorflow/"
cover: /assets/blog/getting-started-with-object-detection-using-tensorflow/img1.webp
source_docx: "Object Detection Using TensorFlow.docx"
---
Object detection is the process of classifying and locating objects in an image using a deep learning model. Object detection is a crucial task in autonomous Computer Vision applications such as Robot Navigation, Self-driving Vehicles, Sports Analytics and Virtual Reality.

Locating objects is done mostly with bounding boxes. Instance segmentation masks and key points are also used separately for locating objects or along with bounding boxes. A bounding box is a simple rectangle box that bounds an object. Representation of bounding boxes is standardized for interchangeability and reproducibility of object detection datasets and object detection models. One of the famous and widely used bounding box formats is COCO format. This format was introduced by the “Common Objects in Context” dataset, which is a huge collection of annotated images prepared exclusively for object detection. This format describes a bounding box with four parameters as \[top\_left\_x, top\_left\_y, width, height\].

In this article, we discuss how to perform Object Detection with a pre-trained EfficientDet model using TensorFlow. Google’s EfficientDet is one of the famous object detection models. This model is trained on the popular [COCO2017](http://cocodataset.org/#home) dataset. This dataset has around 160,000 images that contain 80 object classes. The EfficientDet model’s training checkpoints are available open-source and can be readily implemented in any custom object detection model via transfer learning.

This article assumes that the readers understand the fundamentals of deep learning, computer vision, image segmentation, and transfer learning. Nevertheless, the following articles may instantly fulfill the prerequisites:

1. [Getting Started With Deep Learning Using TensorFlow Keras](https://analyticsindiamag.com/deep-learning-using-tensorflow-keras/)
2. [Getting Started With Computer Vision Using TensorFlow Keras](https://analyticsindiamag.com/computer-vision-using-tensorflow-keras/)
3. [Exploring Transfer Learning Using TensorFlow Keras](https://analyticsindiamag.com/transfer-learning-using-tensorflow-keras/)
4. [Getting Started with Semantic Segmentation Using TensorFlow Keras](https://analyticsindiamag.com/semantic-segmentation-using-tensorflow-keras/)

Let’s dive deeper into hands-on object detection.

## Object Detection API

TensorFlow’s Object Detection API is a useful tool for pre-processing and post-processing data and object detection inferences. Its visualization module is built on top of Matplotlib and performs visualizations of images along with their coloured bounding boxes, object classes, keypoints, instance segmentation masks with fine control. Here, we use this API for post-processing the inference results and visualize the results.

Download the Object Detection API from its source repository.

```python
!git clone --depth 1 https://github.com/tensorflow/models
```

Output:

![Figure 2](/assets/blog/getting-started-with-object-detection-using-tensorflow/img2.webp)

This clone brings many TensorFlow models at once. Install Object Detection API and its dependencies using the following commands.

%%bash

sudo apt install -y protobuf-compiler

```python
# change directory
```

cd models/research/

protoc object\_detection/protos/\*.proto --python\_out=.

cp object\_detection/packages/tf2/setup.py .

```python
# install dependencies
```

python -m pip install .

A portion of the output:

![Figure 3](/assets/blog/getting-started-with-object-detection-using-tensorflow/img3.webp)

## Create the environment

Import necessary libraries, frameworks and modules.

```python
import matplotlib
import matplotlib.pyplot as plt
import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from object_detection.utils import label_map_util
from object_detection.utils import visualization_utils as viz_utils
from object_detection.utils import ops as utils_ops
%matplotlib inline
```

## Prepare EfficientDet Model

Load the pre-trained model with weights from the TensorFlow Hub.

```python
model_url = 'https://tfhub.dev/tensorflow/efficientdet/d0/1'
efficientdet = hub.load(model_url)
```

The model is completely ready for deployment or inference. TensorFlow Hub has a great collection of ready-to-deploy pre-trained models. Models and their checkpoints can be loaded with a single line of code.

## Prepare some Data for Inference

Download some image data to perform inference. The following data source contains open-source images, each contains multiple objects suitable for object detection. Clone the source and download the data into the local (or virtual) machine.

!git clone [https://github.com/RajkumarGalaxy/dataset.git](https://github.com/RajkumarGalaxy/dataset.git)

Output:

![Figure 4](/assets/blog/getting-started-with-object-detection-using-tensorflow/img4.webp)

Read the images and save them in the required format in a list. EfficientDet receives input images in the shape of \[1, 512, 512, 3\]. It does not support batching. It receives images one by one. The shape supported by our version is 512 by 512 pixels. There are other versions of EfficientDet that support 640 by 640, 768 by 768, 1024 by 1024, and so on. Each image should be in 3 colour channels. If a grayscale image is used, it should be modified to the required shape format.

```python
images = []
# Read 10 images from the downloaded dataset
for i in range(1,11):
    url = './dataset/Images/%03d.jpg'%i
    img = cv2.imread(url)
    # cv2 reads image in BGR format
    # convert BGR into RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # EfficientDet expects 512 by 512
    img = tf.image.resize(img, (512,512))
    # EfficientDet expects uint8
    img = tf.cast(img, tf.uint8)
    # EffiencientDet expects [1,512,512,3]
    img = tf.expand_dims(img, axis=0)
    images.append(img)
```

Check the image shape.

images\[0\].shape

Output:

![Figure 5](/assets/blog/getting-started-with-object-detection-using-tensorflow/img5.webp)

Sample an image and visualize it.

```python
img = images[0].numpy().reshape(512,512,3)
plt.figure(figsize=(8,6))
plt.imshow(img)
plt.axis('off')
plt.colorbar()
plt.show()
```

Output:

![Figure 6](/assets/blog/getting-started-with-object-detection-using-tensorflow/img6.webp)

The pixel values range from 0 to 255. EfficientDet expects images not to be scaled or normalized. Hence, our data is ready for inference.

Visualize all our test images. There are 10 images in our test data.

```python
plt.figure(figsize=(8,20))
for i in range(10):
    img = images[i].numpy().reshape(512,512,3)
    plt.subplot(5,2,i+1)
    plt.imshow(img)
    plt.axis('off')
plt.show()
```

Output:

![Figure 7](/assets/blog/getting-started-with-object-detection-using-tensorflow/img7.webp)

![Figure 8](/assets/blog/getting-started-with-object-detection-using-tensorflow/img8.webp)

![Figure 9](/assets/blog/getting-started-with-object-detection-using-tensorflow/img9.webp)

![Figure 10](/assets/blog/getting-started-with-object-detection-using-tensorflow/img10.webp)

![Figure 11](/assets/blog/getting-started-with-object-detection-using-tensorflow/img11.webp)

## Inference - Object Detection

Perform inference with the EfficientDet Model on the pre-processed image data.

```python
results = []
# infer and save results in a list
for i in range(10):
    res = efficientdet(images[i])
    results.append(res)
# what results do we obtain?
```

results\[0\].keys()

Output:

![Figure 12](/assets/blog/getting-started-with-object-detection-using-tensorflow/img12.webp)

Out of these results, we are interested in detection\_boxes, detection\_classes, and detection\_scores required to visualize the detections.

During inference, classified objects are reported as integers. The following helper method obtains the original class name against the class numbers from the originally trained dataset.

```python
label = './models/research/object_detection/data/mscoco_label_map.pbtxt'
category = label_map_util.create_category_index_from_labelmap(label, 
                                                         use_display_name=True)
```

## Visualize the Results

Define a helper function that displays the input images and results on top of them. The bounding boxes, locations, object class, class name, and colour are extracted from the results and displayed as images.

```python
def display_detections(image, result):
    result = {key:val.numpy() for key,val in result.items()}
    viz_utils.visualize_boxes_and_labels_on_image_array(
      image,
      result['detection_boxes'][0],
      result['detection_classes'][0].astype(int),
      result['detection_scores'][0],
      category,
      use_normalized_coordinates=True,
      max_boxes_to_draw=200,
      min_score_thresh=.30,
      agnostic_mode=False,
      keypoints=None,
      keypoint_scores=None,
      keypoint_edges=None)
    plt.figure(figsize=(10,10))
    plt.imshow(image)
    plt.axis('off')
    plt.show()
```

Display the input images along with inferences made on them.

```python
for i in range(10):
    img = images[i].numpy().copy()[0]
    res = results[i]
    display_detections(img, res)
```

Output:

![Figure 13](/assets/blog/getting-started-with-object-detection-using-tensorflow/img13.webp)

![Figure 14](/assets/blog/getting-started-with-object-detection-using-tensorflow/img14.webp)

![Figure 15](/assets/blog/getting-started-with-object-detection-using-tensorflow/img15.webp)

![Figure 16](/assets/blog/getting-started-with-object-detection-using-tensorflow/img16.webp)

![Figure 17](/assets/blog/getting-started-with-object-detection-using-tensorflow/img17.webp)

![Figure 18](/assets/blog/getting-started-with-object-detection-using-tensorflow/img18.webp)

![Figure 19](/assets/blog/getting-started-with-object-detection-using-tensorflow/img19.webp)

![Figure 20](/assets/blog/getting-started-with-object-detection-using-tensorflow/img20.webp)

![Figure 21](/assets/blog/getting-started-with-object-detection-using-tensorflow/img21.webp)

![Figure 22](/assets/blog/getting-started-with-object-detection-using-tensorflow/img22.webp)

[This notebook](https://github.com/RajkumarGalaxy/ComputerVision/blob/master/get-started-object-detection-tensorflow.ipynb) contains the above code implementation.

## Wrapping Up

In this article, we have discussed object detection and its standard data formats. We have discussed an object detection model implementation with the famous EfficentDet model pre-trained on COCO 2017 dataset. We have learnt to perform object detection by loading a pre-trained model and its checkpoints, inferencing test images, post-processing the results and visualizing the object detections as bounding boxes.

Interested readers can choose a different version of the EfficientDet model or a different model (such as CenterNet, Faster R-CNN, Mask R-CNN and SSD), preprocess the data according to the model’s requirements and perform inference on their own data.

### References:

- [TensorFlow Datasets Catalog](https://www.tensorflow.org/datasets/catalog/overview#all_datasets)
- [TensorFlow Hub: Home](https://tfhub.dev/)
- [TensorFlow Official Object Detection Notebook](https://github.com/tensorflow/hub/blob/master/examples/colab/tf2_object_detection.ipynb)
- [COCO - Common Objects in Context](http://cocodataset.org/#home)
