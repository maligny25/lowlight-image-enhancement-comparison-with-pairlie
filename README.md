# Low-Light Image Enhancement Comparison with PairLIE

Comparative evaluation of classical spatial/histogram-based methods (GHE, CLAHE, Bilateral Filtering) and the unsupervised deep learning framework **PairLIE** on the LOL dataset (CEN 415 Image Processing Project).

## Citation & Acknowledgments

The PairLIE network architecture and pre-trained weights in `models/pairlie/` are adapted from the official repository ([zhenqifu/PairLIE](https://github.com/zhenqifu/PairLIE)) for academic benchmarking purposes:

```bibtex
@inproceedings{fu2023learning,
  title={Learning a Simple Low-Light Image Enhancer From Paired Low-Light Instances},
  author={Fu, Zhenqi and Yang, Yan and Tu, Xiaotong and Huang, Yue and Ding, Xinghao and Ma, Kai-Kuang},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={22252--22261},
  year={2023}
}