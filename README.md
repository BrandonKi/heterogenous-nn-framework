# MNIST examples: build and run

MNIST training and inference using **Python**, **C++**, **C**.
Trained models can be shared between any of the languages.

Also, includes inference using a trained model on an open-source AMD AI Engine-style simulator. (NPU)

---

## 1. Build

First, clone then cd into the repository.

```bash
./build.sh # requires CUDA
```

## 2. MNIST data

By default, demos use data from `data/mnist_bin`, it will be automatically populated when building for the first time.

## 3. Python (sample_mnist.py)

Train and save a model file:

```bash
./run_python.sh --epochs 5 --save tutorial_mnist.mlp2
```

Inference using the model file:

```bash
./run_python.sh --model tutorial_mnist.mlp2
```

---

## 4. C++ (mnist_cpp)

```bash
# can optionally retrain the model
# ./run_cpp.sh --epochs 1 --save tutorial_mnist.mlp2 
./run_cpp.sh --model tutorial_mnist.mlp2
```

---

## 5. C (mnist_c)

```bash
# can optionally retrain the model
# ./run_c.sh --epochs 1 --save tutorial_mnist.mlp2
./run_c.sh --model tutorial_mnist.mlp2
```

You can use the same `tutorial_mnist.mlp2` file produced by Python, C++, or C in the next section.

---

## 6. AMD AI Engine (NPU) inference on the simulator

This path does not train. It loads a pre-made `.mlp2` (from sections 3–5 above).

It exports a standalone C++ program, compiles it, and runs one test image through the simulator.

Additionaly it generates a graph JSON that can be viewed in the browser visualizer.

### 6.1 Export C++ and graph JSON

Requires the Python `nn` module from `./build.sh` so make sure the project is built first then continue.

```bash
./run_python.sh scripts/npu_export_mnist.py --model tutorial_mnist.mlp2
```

View the generated C++ file:
```bash
vim ./build/npu_mnist_gen.cpp
```

The other two generated files will be used in Section 7 (Graph visualizer).

### 6.2 Compile and run

```bash
bash scripts/compile_npu_generated.sh build/npu_mnist_gen.cpp build/npu_mnist_exe
./build/npu_mnist_exe --mnist-bin-dir data/mnist_bin --image-index 0
```

The program reads one row from `test_images.bin`, prints logits checks, predicted_label, and ground_truth_label.

### 6.3 One-shot check

End-to-end simulation example (after `build.sh`):

```bash
bash scripts/e2e_npu_mnist.sh --model tutorial_mnist.mlp2 --image-index 0
```

---

## 7. Graph visualizer (examples/npu_graph_viz.html)

The export in section 6.1 produces `ml_proj.npu_graph` JSON that describes the tiles and connections of the AMD AI Engine (NPU) (kernels and FIFO edges).

1. Open the page in a browser (`python3 -m http.server` and open `/examples/npu_graph_viz.html`).
2. At the top of the page, select the JSON source. The Fused and Split options are just small examples, they are not the MNIST export.
3. Use the file input and pick your exported file, e.g. `build/npu_mnist_graph.json`.
