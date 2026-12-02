# Third-party code and weights

Upstream license texts are retained in `licenses/`. The BEN3 inference code uses MIT-licensed components. Its weights include a DINOv3 encoder subject to the DINOv3 License.

| Component | Pinned source | Files / use |
|---|---|---|
| ToonOut weights | [joelseytre/toonout](https://huggingface.co/joelseytre/toonout/tree/cbf720eca394edcde66b861a8a8c20fbabe9c748) | `birefnet_finetuned_toonout.pth` |
| ToonOut reference implementation | [MatteoKartoon/BiRefNet](https://github.com/MatteoKartoon/BiRefNet/tree/ba5d19a7bf16b1ea7746bb9e9bec83d97dad9709) | Benchmark reference, MIT notice |
| BiRefNet inference architecture | [ZhengPeng7/BiRefNet_HR](https://huggingface.co/ZhengPeng7/BiRefNet_HR/tree/a7a562f6fd16021180f2f4348f4de003a2d3d1e1) | Vendored `birefnet.py`, `BiRefNet_config.py`. Used at 1024 px with ToonOut weights. **No HR weights used.** |
| BEN3 inference architecture | [ComfyUI-BEN3](https://github.com/yebisu0529-ship-it/ComfyUI-BEN3/tree/cfce04a13e61694af02745df5314a39ccf09498f), based on [PramaLLC/BEN3](https://github.com/PramaLLC/BEN3) | Adapted architecture and key normalization in `alr_neo/vendor/ben3.py`; MIT notices in `licenses/BEN3.txt` |
| BEN3 FP16 weights | [StudioYebisu-ship-it/BEN3-safetensors-ComfyUI](https://huggingface.co/StudioYebisu-ship-it/BEN3-safetensors-ComfyUI/tree/daa332318560b94800483f8670cbaf0c5dd1c4e9) | `ben3_fp16.safetensors`; DINOv3 terms in `licenses/DINOV3_LICENSE.md` |

Inference wrappers preserve host RNG and backend settings around imports, model construction, and inference.
Weights are loaded locally with strict state-dict matching. ToonOut uses `torch.load(weights_only=True)` and BEN3 uses Safetensors.
Hugging Face remote-code execution is not enabled.
The flattened BiRefNet architecture produced exactly the same ToonOut alpha as the original ToonOut implementation on both regression images.
