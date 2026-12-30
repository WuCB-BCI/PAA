# Boundary-Aware Prototype-driven Adversarial Alignment for Cross-Corpus EEG Emotion Recognition
###   Guangli Li, [Canbiao Wu](https://github.com/WuCB-BCI ""), Na Tian, Li Zhang* , and Zhen Liang*

# Abstract
Electroencephalography (EEG)-based emotion recognition suffers from severe performance degradation when models are transferred across heterogeneous datasets due to physiological variability, experimental paradigm differences, and device inconsistencies. Existing domain adversarial methods primarily enforce global marginal alignment and often overlook class-conditional mismatch and decision boundary distortion, limiting cross-corpus generalization. In this work, we propose a unified Prototype-driven Adversarial Alignment (PAA) framework for cross-corpus EEG emotion recognition. The framework is progressively instantiated in three configurations: PAA-L, which performs prototype-guided local class-conditional alignment; PAA-C, which further incorporates contrastive semantic regularization to enhance intra-class compactness and inter-class separability; and PAA-M, the full boundary-aware configuration that integrates dual relation-aware classifiers within a three-stage adversarial optimization scheme to refine representations of pairs with uncertain class relationships. By combining prototype-guided subdomain alignment, contrastive discriminative enhancement, and boundary-aware aggregation within a coherent adversarial architecture, the proposed framework reformulates emotion recognition as a relation-driven representation learning problem, reducing sensitivity to label noise and improving cross-domain stability. Extensive experiments on SEED, SEED-IV, and SEED-V database, and PAA demonstrates state-of-the-art performance under four cross-corpus evaluation protocols, with average improvements of 6.72%, 5.59%, 6.69%, and 4.83%, respectively. Furthermore, the proposed framework generalizes effectively to the depression identification scenarios, validating its application potential in heterogeneous settings. The major contributions of this work are summarized as follows：
*   We propose a unified Prototype-driven Adversarial Alignment (PAA) framework for cross-corpus EEG emotion recognition, which reformulates domain adaptation from conventional global marginal matching to class-conditional and boundary-aware feature refinement.
*   The PAA framework is progressively instantiated in three configurations (PAA-L, PAA-C, and PAA-M) corresponding to local class-conditional alignment, contrastive semantic enhancement, and boundary-aware aggregation, respectively. This progressive design enables systematic refinement of cross-domain consistency from subdomain alignment to discriminative regularization and finally to decision boundary stabilization.
*   The full configuration, PAA-M, introduces a dual relation-aware classifier architecture with a three-stage adversarial optimization scheme that identifies controversial pairs and refines their feature representations, thereby mitigating decision boundary bias and negative transfer.
*   Extensive evaluations on SEED, SEED-IV, and SEED-V demonstrate state-of-the-art performance under multiple cross-corpus protocols. In addition, the PAA framework is effectively extended to depression recognition, which shows its application potential.


# Installation
*   Python 3.8
*   Pytorch 2.0.0
*   NVIDIA CUDA 11.8
*   NVIDIA CUDNN 8700
*   Numpy 1.24.3
*   Scikit-learn 0.22.1
*   scipy 1.5.2 
*   GPU NVIDA GeForce RTX 3090/4090
### Feature Alignment
<p align="center">
  <img src="./Figure/Fig1.png" width="800">
</p>

### Model Framework
<p align="center">
  <img src="./Figure/Fig2.png" width="800">
</p>

# Databases
*   [SEED](https://bcmi.sjtu.edu.cn/~seed/index.html "")
*   [SEED-IV](https://bcmi.sjtu.edu.cn/~seed/seed-iv.html "")
*   [SEED-V](https://bcmi.sjtu.edu.cn/~seed/seed-v.html "")
*   [MDD](https://figshare.com/articles/dataset/EEG_Data_New/4244171/1 "") 
# Training
*   Data Process Module: DataProcess.py
*   Data process pipeline: paa_utils.py
*   Basic architecture definition file: PAA_Basic_Architecture.py
*   Implementation of domain adversarial training: adversarial.py
*   PAA_L definition file: PAA_L.py
*   PAA_C definition file: PAA_C.py
*   Pipeline of the PAA_L and PAA_C: Operation_PAAL_PAAC.py
*   PAA_M definition file: PAA_M.py
*   Pipeline of the PAA_M : Operation_PAA_M.py
# Usage
*   Run the main function in the Operation_PAAL_PAAC.py or Operation_PAA_M.py
