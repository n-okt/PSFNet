## PSFNet: Physics-guided Scalable and Flexible Network for All-in-One Image Restoration

This is the official PyTorch implementation of the paper

> **Abstract:** In recent years, many all-in-one image restoration methods capable of handling multiple degradation types have been proposed. However, most of them perform degradation removal by implicitly extracting degradation-specific physical features. Such implicit feature extraction can adversely affect the restoration performance for certain degradations, such as severe blur, suggesting that degradation-specific features are not sufficiently extracted in practice. To address this issue, methods that explicitly extract physical features of degradations have been proposed. However, these methods incorporate physical models into their network architectures, which limits their scalability and flexibility. In this study, we propose the Physics-guided Scalable and Flexible Network (PSFNet), which explicitly exploits physical features while maintaining high scalability and flexibility. PSFNet consists of a two-stage network architecture, in which the first-stage degradation parameter estimation network extracts physical features of degradations, and the second-stage degradation removal network performs image restoration using these features. In the degradation parameter estimation network, we introduce a Mixture of Experts (MoE) and a DegEstimator that computes expert mixing weights, enabling stable extraction of physical features in the presence of multiple degradation types. Furthermore, we introduce a cross-attention-based physical feature injection module into the degradation removal network. Experimental results demonstrate that PSFNet achieves better restoration performance than existing methods, with particularly significant improvements in image deblurring. Furthermore, we evaluate the scalability and flexibility of PSFNet and conduct comprehensive ablation studies on the methods and positions for injecting physical features.

## Overall pipeline of PSFNet
<p align="center">
  <img src = "./figures/Overall_pipeline.png" alt="Overall pipeline of PSFNet" width="800"> 

## :pushpin: Installation
```python
python 3.12.3
pytorch 2.9.0
cuda 13.0
```

Clone our repository and then install dependencies:
```bash
git clone https://github.com/n-okt/PSFNet.git
cd PSFNet
pip install -r requirements.txt
```

## :pushpin: Training and Evaluation
The 4340 Steel dataset primarily used in our paper cannot be released publicly. Here, we explain how to run training, validation, and testing with the 316L Grains dataset.

### :memo: Data preparation
#### 1. Download 
