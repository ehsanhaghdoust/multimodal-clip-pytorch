# multimodal-clip-pytorch
PyTorch implementation of Multimodal Contrastive Learning (CLIP) trained from scratch on Flickr8k with custom vision/text projection heads, symmetric cross-entropy loss, and zero-shot image-text retrieval.


# Multimodal Contrastive Learning (CLIP) from Scratch in PyTorch

A clean PyTorch implementation of OpenAI's **Contrastive Language–Image Pretraining (CLIP)** architecture, trained from scratch on the **Flickr8k** dataset to align image and text representations in a shared latent space for zero-shot cross-modal retrieval.

## Overview
- **Dual-Encoder Architecture:** Combines a vision backbone and a Transformer-based text encoder mapped into a joint normalized embedding space via custom projection heads.
- **Symmetric Contrastive Objective:** Implements temperature-scaled symmetric cross-entropy loss across image-to-text and text-to-image cosine similarity logits.
- **Zero-Shot Retrieval & Evaluation:** Evaluates cross-modal alignment using Recall@K (`R@1`, `R@5`, `R@10`) and visualizes image-to-text and text-to-image similarity matrices.

## Repository Structure
```text
├── clip_flickr8k_from_scratch.ipynb   # End-to-end training, evaluation, and retrieval notebook
├── README.md                          # Project documentation
└── requirements.txt                   # Dependencies
```

## Quickstart
### Clone the repository:
```text
git clone [https://github.com/ehsanhaghdoust/multimodal-clip-pytorch.git](https://github.com/ehsanhaghdoust/multimodal-clip-pytorch.git)
cd multimodal-clip-pytorch
```


### Install dependencies:
```text
pip install -r requirements.txt
```
