# Activation Functions Demo — From Scratch in Python

🔗 **Repo:** [github.com/avrajyoti07/3DL_Activation_Function](https://github.com/avrajyoti07/3DL_Activation_Function)

A from-scratch, no-libraries implementation of the core **activation functions** used in neural networks — built using only Python's built-in `math` module. This is the third project in my Deep Learning starter phase, focused on understanding *what activation functions actually compute* before relying on `keras`/`tensorflow` built-ins.

## What's in this repo

| File | Description |
|---|---|
| `2activation_func.ipynb` | Main notebook — implements and tests four activation functions from scratch |
| `README.md` | You're here |

## What the notebook does

Implements each activation function as a plain Python function, then calls it with a few extreme, positive, and negative inputs to observe its behavior:

| Function | Formula | Tested inputs → outputs |
|---|---|---|
| **Sigmoid** | `1 / (1 + e^-x)` | `1000 → 1.0`, `1 → 0.7311`, `-56 → ~4.78e-25` |
| **Tanh** | `(e^x − e^-x) / (e^x + e^-x)` | `-56 → -1.0`, `50 → 1.0`, `1 → 0.7616` |
| **ReLU** | `max(0, x)` | `0 → 0`, `100 → 100`, `-99 → 0` |
| **Leaky ReLU** | `max(0.1x, x)` | `-100 → -10.0`, `100 → 100`, `0 → 0.0` |

## Concepts covered

- **Sigmoid**: squashes any real number into `(0, 1)`; saturates hard at both ends (e.g. `sigmoid(1000)` rounds to exactly `1.0`), which is a classic cause of the *vanishing gradient* problem in deep networks
- **Tanh**: zero-centered version of sigmoid, squashing into `(-1, 1)`; saturates the same way at extreme inputs, but tends to work better than sigmoid in hidden layers since its output is centered around 0
- **ReLU**: simplest and most widely used activation in modern networks — passes positive values through unchanged and zeroes out everything negative; cheap to compute but can suffer from the *dying ReLU* problem (a neuron stuck outputting 0 forever)
- **Leaky ReLU**: fixes dying ReLU by letting negative inputs through at a small slope (`0.1x` here) instead of flattening them to exactly 0

## Tech stack

- Python 3
- `math` (standard library only — no `numpy`, `tensorflow`, or `matplotlib` needed)

## Getting started

**1. Clone the repo**
```bash
git clone https://github.com/avrajyoti07/3DL_Activation_Function.git
cd 3DL_Activation_Function
```

**2. Run the notebook**
```bash
jupyter notebook 2activation_func.ipynb
```
No installs needed beyond a standard Python 3 + Jupyter setup — every function here is built with plain `math`.

## Key takeaway

Sigmoid and tanh both saturate at large positive/negative inputs, which flattens their gradient to near-zero and slows down learning in deep networks — this is exactly why ReLU-family activations became the default choice for hidden layers. Leaky ReLU is a small tweak on ReLU that keeps a tiny gradient alive for negative inputs, avoiding neurons that get permanently "stuck."

## Next steps

- [ ] Plot each function over a range of `x` values (e.g. -10 to 10) to visualize the curves side by side
- [ ] Implement and plot the **derivative** of each activation function
- [ ] Compare how each activation affects training speed/accuracy inside an actual neural network (tie this back into the [Hand Digits Classification](https://github.com/avrajyoti07/2DL_Hand_Digits_Classification) project)
- [ ] Add Softmax for multi-class output layers

## Author

Built by [avrajyoti07](https://github.com/avrajyoti07) as part of a Deep Learning learning journey.
Feel free to fork, star, or open an issue if you spot something to improve!

## License

This project is open source under the [MIT License](LICENSE).
