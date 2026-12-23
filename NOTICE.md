# Attribution

## Upstream method and assets

- **Paper:** Taeuk Jang, Hoin Jung, and Xiaoqian Wang. “Target Bias Is All You Need: Zero-Shot Debiasing of Vision-Language Models with Bias Corpus.” ICCV 2025.
- **Code:** https://github.com/Taeuk-Jang/ZSDebias at commit `e2ae4c4`.
- The upstream repository did not provide a LICENSE file or license metadata on 2026-12-23. Its source, official checkpoint, and raw data are **not included or relicensed here**. Users obtain those materials directly from the upstream authors/providers and follow their terms.
- The CUB Waterbirds evaluation follows the upstream working tree's cached ViT-L/14 features and test split. Raw images, raw CUB data, cached embeddings, checkpoint weights, and training code are not included in this repository.

## This release

The author's original contribution represented here is the inference-time routing analysis, the fixed-seed evaluation design, the standalone verifier, and the derived evidence tables/figures. The original code and figures in this repository are © 2026 Haoyang Chen; see `LICENSE`.

Suggested attribution for the upstream method:

```bibtex
@InProceedings{Jang_2025_ICCV,
  author    = {Jang, Taeuk and Jung, Hoin and Wang, Xiaoqian},
  title     = {Target Bias Is All You Need: Zero-Shot Debiasing of Vision-Language Models with Bias Corpus},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2025}
}
```
