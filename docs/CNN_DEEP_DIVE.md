# CNN Deep Dive — Cat vs Dog Classifier

## Architecture at a Glance

```
Input (150×150×3)
  │
  ├─ Block 1: Conv2D(32, 3×3) → ReLU → MaxPool(2×2)    [148×148×32 → 74×74×32]
  ├─ Block 2: Conv2D(64, 3×3) → ReLU → MaxPool(2×2)    [72×72×64  → 36×36×64]
  ├─ Block 3: Conv2D(128,3×3) → ReLU → MaxPool(2×2)    [34×34×128 → 17×17×128]
  ├─ Block 4: Conv2D(128,3×3) → ReLU → MaxPool(2×2)    [15×15×128 → 7×7×128]
  │
  ├─ Flatten                                             [6272]
  ├─ Dense(512) → ReLU                                  [512]
  ├─ Dropout(0.5)                                        [512]
  └─ Dense(1) → Sigmoid                                 [1] → 0.0-1.0
```

## Layer-by-Layer Tensor Shape Trace

Starting shape: `(batch, 150, 150, 3)` — batch of 32 images

| Layer | Operation | Output Shape | # Params |
|-------|-----------|-------------|----------|
| Input | — | (32, 150, 150, 3) | 0 |
| Conv2D(32, 3×3) | `(150-3+1)=148` | (32, 148, 148, 32) | 896 |
| MaxPool(2×2) | `148÷2=74` | (32, 74, 74, 32) | 0 |
| Conv2D(64, 3×3) | `74-3+1=72` | (32, 72, 72, 64) | 18,496 |
| MaxPool(2×2) | `72÷2=36` | (32, 36, 36, 64) | 0 |
| Conv2D(128, 3×3) | `36-3+1=34` | (32, 34, 34, 128) | 73,856 |
| MaxPool(2×2) | `34÷2=17` | (32, 17, 17, 128) | 0 |
| Conv2D(128, 3×3) | `17-3+1=15` | (32, 15, 15, 128) | 147,584 |
| MaxPool(2×2) | `15÷2=7` | (32, 7, 7, 128) | 0 |
| Flatten | `7×7×128=6272` | (32, 6272) | 0 |
| Dense(512) | matrix multiply | (32, 512) | 3,211,776 |
| Dropout(0.5) | zero 50% | (32, 512) | 0 |
| Dense(1) | matrix multiply | (32, 1) | 513 |
| **Total** | | | **3,453,121** |

## Convolution: Mathematical Detail

### How Conv2D Works

For a single 3×3 kernel on a grayscale patch:
```
Input patch (5×5, simplified):
  1  2  3  4  5
  6  7  8  9  10
  11 12 13 14 15
  16 17 18 19 20
  21 22 23 24 25

Kernel (3×3):
  0  1  0
  0  1  0
  0  1  0

Convolution at position (0,0):
  = 1×0 + 2×1 + 3×0 +
    6×0 + 7×1 + 8×0 +
    11×0+ 12×1+ 13×0
  = 2 + 7 + 12 = 21
```

This kernel detects vertical edges (middle column = 1, rest = 0).  
The CNN learns 32 different kernels in Block 1 — each detecting different patterns.

### Parameter Calculation for Conv2D(32, 3×3)

```
Parameters per filter = kernel_H × kernel_W × input_channels + 1 (bias)
                      = 3 × 3 × 3 + 1 = 28

Total for 32 filters = 28 × 32 = 896 parameters
```

### Feature Maps

After Conv2D(32), we have 32 feature maps. Each is a 148×148 "activation map" showing where its specific pattern was found in the image.

- Feature map 1 might light up where horizontal edges are
- Feature map 15 might respond to curved shapes
- Feature map 28 might detect fur-like textures

## Loss Function: Binary Cross-Entropy

```
L = -[y · log(p) + (1-y) · log(1-p)]
```

Where:
- `y` = true label (0=Cat, 1=Dog)  
- `p` = sigmoid output (model's predicted probability of Dog)

### Numerical Example

```
Case 1: Actual=Dog (y=1), Predicted p=0.9
  L = -[1·log(0.9) + 0·log(0.1)]
  L = -log(0.9) = 0.105  ← Low loss, correct!

Case 2: Actual=Dog (y=1), Predicted p=0.2
  L = -[1·log(0.2) + 0·log(0.8)]
  L = -log(0.2) = 1.609  ← High loss, very wrong!

Case 3: Actual=Cat (y=0), Predicted p=0.1
  L = -[0·log(0.1) + 1·log(0.9)]
  L = -log(0.9) = 0.105  ← Low loss, correct!
```

## Backpropagation & Gradient Updates

1. **Forward pass**: Image → prediction → loss
2. **Backward pass**: Chain rule applies, compute ∂L/∂W for every weight
3. **Weight update**: `W_new = W_old - learning_rate × ∂L/∂W`

```python
# What Keras model.fit() does internally:
for batch in train_dataset:
    with tf.GradientTape() as tape:
        predictions = model(batch_images, training=True)
        loss = binary_crossentropy(batch_labels, predictions)
    
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
```

## Why This Architecture Was Chosen

1. **4 Conv blocks** — deep enough to learn meaningful cat/dog features
2. **32→64→128→128 filter progression** — gradual complexity increase
3. **No padding='same'** — valid padding, slight spatial reduction (acceptable)
4. **Dropout(0.5)** — strong regularization for binary classification
5. **Dense(512)** — large enough representation space before final decision
6. **Sigmoid (not Softmax)** — binary problem, single output neuron is cleaner

## What the Network Likely Learns (Per Layer)

| Block | Likely Features |
|-------|----------------|
| Block 1 (32 filters) | Edges, corners, basic gradients |
| Block 2 (64 filters) | Curves, simple textures, outlines |
| Block 3 (128 filters) | Ears, eyes, snout shapes, fur patterns |
| Block 4 (128 filters) | Combined facial features, pose, overall shape |
| Dense(512) | High-level decision: "this pattern = cat" |
