# ComfyUI版の検証記録

ALRemover v1.5.0-beta.1を、Windows、RTX 5070、ComfyUI 0.47.0、Python 3.12、Transformers 5.25.0で検証しました。

- BEN3を既定として登録し、BEN3、ToonOut、順送り、逆送りの4方式を実行しました。旧指定 `BEN2` でも同じBEN3の経路が実行されました。
- 896×1152の入力でキャラクターと背景をRGBA PNGへ保存し、元RGBと入力アルファの分配が一致することを確認しました。
- Keep／Eraseで指定した範囲のアルファが変わり、範囲外のピクセルが一致することを確認しました。修正のみの変更では切り抜き結果が再利用され、修正を無効にすると元の切り抜きに戻りました。
- 配布元のSHA-256に一致するBEN3 FP16重みを用意して検証しました。

付属の `tests/verify_comfyui.py` で確認できます。[旧BEN2版の検証記録](https://github.com/dr1610/ALRemover/blob/v1.4.0-beta.1/docs/comfyui-verified.md)
