# Classical Image Processing and Object Recognition Using OpenCV

A collection of classical computer vision and image processing projects implemented using Python and OpenCV. This project explores traffic sign recognition, object detection, contour matching, and shape classification through handcrafted image processing techniques without relying on deep learning models.

The project was developed as part of the **Multi-Media course** at Amirkabir University of Technology (Tehran Polytechnic).

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [1. Traffic Sign Recognition and Classification](#1-traffic-sign-recognition-and-classification)
  - [Single-Sign Classification](#11-single-sign-classification)
  - [Multiple-Sign Detection](#12-multiple-sign-detection)
  - [Results](#13-results)
- [2. Recognition and Separation of Similar Shapes](#2-recognition-and-separation-of-similar-shapes-using-contour-matching)
  - [Method 1: Template-Based Classification](#21-method-1-template-based-classification)
  - [Method 2: Rule-Based Classification Pipeline](#22-method-2-rule-based-classification-pipeline)
  - [Results and Comparison](#23-results-and-comparison)
- [Image Processing Techniques](#image-processing-techniques)
- [Technologies and Libraries](#technologies-and-libraries)
- [Installation and Usage](#installation-and-usage)
- [Project Report](#project-report)
- [Authors](#authors)

---

## Overview

This project focuses on solving practical computer vision problems using classical image processing techniques. Instead of using neural networks or deep learning architectures, it relies on image preprocessing, color analysis, contour extraction, geometric features, and shape matching to recognize and classify objects.

The project consists of two main questions:

1. **Traffic Sign Recognition and Classification:** Identifying traffic sign categories in images containing either a single sign or multiple signs.
2. **Recognition and Separation of Similar Shapes:** Grouping and classifying visually similar objects, including numbers, fruits, and animals, using contour matching and geometric and color features.

Both problems demonstrate how carefully designed image processing pipelines can solve object recognition tasks using interpretable features and predefined decision rules.

---

# 1. Traffic Sign Recognition and Classification

The first part focuses on recognizing and classifying traffic signs using their dominant colors, geometric shapes, and contour characteristics.

Four main categories of traffic signs are considered:

- **Warning:** Generally triangular signs with red backgrounds.
- **Prohibitory:** Typically circular signs with red backgrounds.
- **Information:** Usually rectangular signs with blue backgrounds.
- **Route Guide:** Signs with more diverse colors and complex geometric structures.

Two different scenarios are investigated.

## 1.1. Single-Sign Classification

In this scenario, each input image contains exactly one traffic sign. The objective is to identify its category and assign the corresponding label.

The classification process uses two complementary approaches:

**Color and Geometric Classification**

Three categories are recognized using predefined color ranges and geometric properties:

| Category | Dominant Color | Geometric Shape |
|---|---|---|
| Warning | Red | Triangle |
| Prohibitory | Red | Circle |
| Information | Blue | Rectangle |

Color masks are generated to identify potential sign regions. The extracted contours are then analyzed to determine their geometric structures.

**Route Guide Recognition Using Contour Matching**

Route Guide signs cannot be reliably classified using simple color and shape rules because of their diverse appearances.

To address this limitation, a reference sign is selected and its contour is extracted. The input images undergo preprocessing operations, including:

- Grayscale conversion
- Gaussian blurring
- Canny edge detection
- Contour extraction
- Convex Hull refinement
- Largest contour selection

The extracted contours are subsequently compared with the reference contour to identify Route Guide signs based on geometric similarity.

## 1.2. Multiple-Sign Detection

In the second scenario, an input image may contain multiple traffic signs. Therefore, the algorithm must first detect individual sign regions and then classify each detected region independently.

The processing pipeline consists of:

1. **Color Mask Generation:** Extracting red and blue regions using predefined color ranges.
2. **Contour Extraction:** Identifying potential traffic sign boundaries.
3. **Contour Filtering:** Removing small and irrelevant contours.
4. **Geometric Analysis:** Examining the shape of the remaining contours.
5. **Classification:** Assigning one of the following labels:
   - Information
   - Prohibitory
   - Warning
   - UNKNOWN

The combination of color segmentation and geometric analysis allows the algorithm to distinguish multiple traffic signs within a single image.

## 1.3. Results

The single-sign classification approach achieved an overall accuracy of **96%**, with only one incorrectly classified sample in the evaluated dataset.

The multiple-sign detection approach successfully identifies and distinguishes traffic sign regions using color and geometric features.

---

# 2. Recognition and Separation of Similar Shapes Using Contour Matching

The second part focuses on recognizing and separating similar objects within an image.

The input image contains nine objects belonging to three main groups:

- Numbers
- Fruits
- Animals

The objective is to identify objects belonging to the same category and generate separate output images for each class.

An important requirement is to preserve the original spatial properties of the objects. Their positions, sizes, and orientations must remain unchanged in the generated images, while the background should be white.

Two different approaches are implemented and evaluated.

## 2.1. Method 1: Template-Based Classification

The first approach performs object recognition by comparing extracted features against a collection of predefined reference images (Templates).

### Object Extraction and Preprocessing

The input image is processed to separate foreground objects from the white background.

The main preprocessing steps include:

- Multichannel thresholding
- Binary mask generation
- External contour extraction using `findContours`
- Removal of small contours
- Sorting objects according to their spatial positions

### Contour Normalization Using PCA

To reduce the influence of object position, scale, and orientation, Principal Component Analysis (PCA) is applied to the extracted contours.

The normalization process includes:

1. Translating contour points relative to their geometric center.
2. Identifying the principal directions using PCA.
3. Aligning the contour with its principal axes.
4. Normalizing the scale according to the contour area.

### Feature Extraction

Three categories of features are extracted from each object:

**1. Shape Features**

- Contour similarity using OpenCV's `matchShapes` function.
- Hu Moments for describing geometric shape characteristics.

**2. Geometric Features**

Four geometric ratios are calculated:

- Aspect Ratio
- Extent
- Solidity
- Circularity

Together with the seven Hu Moments, these features form an 11-dimensional geometric feature vector.

**3. Color Features**

Color information is extracted using a two-dimensional histogram of the Hue and Saturation channels in the HSV color space.

The Chi-Square Distance is used to measure the similarity between color histograms.

### Weighted Feature Matching

The extracted features are compared against available templates.

A weighted cost function combines shape, geometric, and color similarities. Different feature weights can be assigned according to the characteristics of each target class.

Finally, each object is assigned to the class with the minimum combined matching cost.

---

## 2.2. Method 2: Rule-Based Classification Pipeline

The second approach performs object classification without using reference templates.

Instead, it uses a multi-stage pipeline based on contour similarity, geometric properties, color information, and specific structural characteristics.

### Object Extraction and Normalization

Similar to the first method, foreground objects are extracted from the white background using thresholding and contour detection.

Small contours are removed, and the remaining objects are sorted according to their spatial positions.

PCA is subsequently applied to normalize the contours and reduce the effects of translation, scale, and orientation variations.

### Stage 1: Animal Grouping Using Contour Matching

Animals are identified by comparing their normalized contours using OpenCV's `matchShapes` function.

A similarity graph is constructed in which:

- Each object represents a vertex.
- An edge connects two objects if their contour similarity satisfies a predefined threshold.

Connected Components are then extracted from the graph, and the three largest clusters are selected as animal groups.

### Stage 2: Number Recognition Using Internal Holes

The algorithm examines the number of internal holes in each remaining object.

Contour hierarchy is obtained using `RETR_CCOMP`, allowing the algorithm to identify both external and internal contours.

The classification rules are:

- Two internal holes → Number 8
- One internal hole → Number 9
- No internal holes → Continue to the next stage

Additional thresholds are used to eliminate small or irrelevant internal regions.

### Stage 3: Apple Detection Using Circular Fill Fraction

Objects without internal holes are examined based on their similarity to a circular structure.

The Circle Fill Fraction is calculated as:

`Fill Fraction = Contour Area / (π × r²)`

Where `r` is the radius of the minimum enclosing circle.

Objects satisfying the predefined threshold are classified as apples.

### Stage 4: Cucumber Detection Using Geometric and Color Features

The remaining objects are analyzed using their geometric properties and color characteristics.

The Fatness ratio is calculated as:

`Fatness = min(width, height) / max(width, height)`

A lower value indicates a more elongated shape.

The algorithm also examines the mean Hue and Saturation values of the object.

Objects satisfying both the elongation and green-color conditions are classified as cucumbers.

### Stage 5: Distinguishing Number 7 from Bananas

The remaining objects are compared using contour similarity and geometric features.

Contour matching and geometric criteria are combined to distinguish the number 7 from bananas.

This final stage completes the classification pipeline.

---

## 2.3. Results and Comparison

Both methods generate separate output images for the identified classes while preserving the original positions, dimensions, and orientations of the objects.

| Feature | Method 1: Template-Based | Method 2: Rule-Based |
|---|---|---|
| Reference Templates | Required | Not required |
| Shape Matching | Yes | Yes |
| Geometric Features | Yes | Yes |
| Color Features | Yes | Yes |
| Classification Strategy | Weighted feature matching | Sequential decision rules |
| Flexibility | Depends on available templates and feature weights | Depends on predefined rules and thresholds |

**Advantages of Method 1:**

- Combines multiple independent feature types.
- Supports multiple reference samples per class.
- Allows feature weights to be adjusted for different categories.
- Suitable when reliable reference templates are available.

**Limitations of Method 1:**

- Depends on the quality and diversity of reference templates.
- Requires feature extraction and template comparison.
- Needs appropriate configuration of feature weights.

**Advantages of Method 2:**

- Does not require reference images.
- Uses interpretable and predefined classification rules.
- Allows individual processing stages to be examined independently.
- Reduces dependence on reference datasets.

**Limitations of Method 2:**

- Sensitive to threshold configuration.
- Requires specific rules for different object categories.
- Errors in early stages may affect subsequent classification stages.
- May struggle with visually similar objects when the selected features are insufficient.

---

# Image Processing Techniques

The following techniques are implemented throughout the project:

| Technique | Application |
|---|---|
| Color Space Conversion | Color-based object segmentation |
| Thresholding | Foreground and background separation |
| Gaussian Blurring | Noise reduction |
| Canny Edge Detection | Edge extraction |
| Contour Detection | Object boundary identification |
| Convex Hull | Contour refinement |
| Contour Matching | Shape similarity measurement |
| Hu Moments | Geometric shape description |
| Principal Component Analysis (PCA) | Contour normalization |
| HSV Histograms | Color feature extraction |
| Connected Components | Grouping similar objects |
| Geometric Feature Extraction | Object classification |

---

# Technologies and Libraries

The project is primarily implemented using:

- **Python** – Main programming language.
- **OpenCV** – Image processing, contour extraction, shape matching, and computer vision operations.
- **NumPy** – Numerical operations and image data manipulation.

---

# Installation and Usage

## 1. Clone the Repository

```bash
git clone https://github.com/SinaShahSi1/OpenCV-Image-Processing-Projects.git

cd OpenCV-Image-Processing-Projects
```

## 2. Install Dependencies

Make sure Python and pip are installed.

Install the main required libraries:

```bash
pip install opencv-python numpy
```

## 3. Run the Project

The implementation files are available in the `Codes/` directory.

Navigate to the corresponding project directory and run the desired Python script:

```bash
cd Codes
```

Run the relevant Python file:

```bash
python your_script.py
```

Replace `your_script.py` with the name of the desired implementation file.

**Note:** Input image paths and any required reference templates should be configured according to the local directory structure before execution.

---

# Project Report

The complete technical report, including implementation details, algorithm descriptions, processing stages, figures, and experimental results, is available in the repository:

[**Project3.pdf – Full Project Report**](Project3.pdf)

---

# Authors

This project was developed by:

- **Ali Ramazanzadeh**
- **AliSina Shahmohammadi**
- **Arian Abdollahi**

**Institution:** Amirkabir University of Technology (Tehran Polytechnic)  
**Department:** Electrical Engineering  
**Course:** Multi-Media  
**Instructor:** Dr. Saeed Sharifian  
**Date:** January 2025

---

*This project demonstrates the capabilities of classical computer vision techniques for object recognition and classification through interpretable image processing algorithms.*
