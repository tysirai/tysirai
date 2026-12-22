---
title: Scene Text Recognition Demo
emoji: 🔤
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Read a word in your browser with CRNN, by TysirAI
tags:
  - scene-text-recognition
  - onnx
models:
  - tysirai/CRNN-STR
---

# Scene Text Recognition Demo

Reads the word in a cropped image with `tysirai/CRNN-STR@v1`, in the browser, with ONNX
Runtime Web. The image is not uploaded.

1. The network is the ONNX export of the model (`tysirai export tysirai/CRNN-STR@v1`),
   checked on the fidelity set of the model, and checked against its SHA-256 by the page.
2. The steps before and after the network are those of the model graph, written again in
   `recognize.js`: torchvision's float to 8-bit conversion, Pillow's gray conversion and its
   bilinear resize (Pillow 13), then greedy CTC decoding. On 30 images of IIIT5K, the network
   input is the same as in Python, value for value.
3. The browser decodes the image file itself, so a JPEG can differ slightly from the pixels
   Pillow decodes.

The code is in the [TysirAI repository](https://github.com/tysirai/tysirai), `demos/str`.
