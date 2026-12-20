---
language:
- en
tags:
- arxiv:2611.11964
- 3d-reconstruction
- multi-view-geometry
- low-light
- parameter-efficient-fine-tuning
library_name: pytorch
---

# 3R-Adapter: Retrieval, Rewiring, and Refinement for Efficient Adaptation of 3D Reconstruction Model

When appearance changes across views, a frozen reconstruction model can lose correspondences needed for reliable geometry. Deformable Retrieval finds candidate cross-view evidence, Relational Rewiring adjusts feature interactions, and Consistency Refinement consolidates the updated correspondences.

[NeurIPS 2026 Spotlight paper](https://arxiv.org/abs/2611.11964) · [arXiv](https://arxiv.org/abs/2611.11964) · [Project](https://azx030512.github.io/papers/3r-adapter/) · [Code](https://github.com/PKU-OV3-LAB/3R-Adapter)

## Model and weight availability

The [weight manifest](https://github.com/PKU-OV3-LAB/3R-Adapter/blob/main/results/release_weights.json) lists validation-selected files and hashes. It is not a download endpoint. The GitHub release assets are presentation/site material, not downstream weight files. [Base weights and training instructions](https://github.com/PKU-OV3-LAB/3R-Adapter#pretrained-weights) are available.

This card documents the implementation and its release status. No model binary is hosted in this card repository.

## Intended use and evaluation

Table 4(c) · Night cross-view Match@1 (%) with a fixed 3×3 spatial tolerance. These scores measure correspondence recovery, not camera pose accuracy or Chamfer distance.

| Decoder block | Frozen | Adapted |
| --- | --- | --- |
| 19 | 2.86 | 3.85 |
| 21 | 14.38 | 19.21 |
| 23 | 26.47 | 33.19 |
| 25 | 36.02 | 44.41 |

Model variant, initialization, decoder blocks and data regime matter. Do not apply the parameter count or low-light improvement of one configuration to all backbones. Distances in the joint human–scene evaluation are normalized.

## Reproduction

[Quick start and configuration](https://github.com/PKU-OV3-LAB/3R-Adapter#quick-start) · [Machine-readable results](https://github.com/PKU-OV3-LAB/3R-Adapter/blob/main/results/public_results.json)

## Citation

```bibtex
@misc{ai20263radapterretrievalrewiringrefinement,
  title         = {3R-Adapter: Retrieval, Rewiring, and Refinement
                   for Efficient Adaptation of 3D Reconstruction Model},
  author        = {Zixiang Ai and Zhenyu Cui and Xu Zou and Jiahuan Zhou},
  year          = {2026},
  eprint        = {2611.11964},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.11964}
}
```
