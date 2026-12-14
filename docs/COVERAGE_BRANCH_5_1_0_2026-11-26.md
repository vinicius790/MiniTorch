| Name                                      |    Stmts |     Miss |   Branch |   BrPart |   Cover |   Missing |
|------------------------------------------ | -------: | -------: | -------: | -------: | ------: | --------: |
| src/minitorch/\_\_main\_\_.py             |      138 |        1 |       20 |        0 |     99% |        68 |
| src/minitorch/adversarial.py              |       79 |        0 |       22 |        3 |     97% |43->46, 50->exit, 143->145 |
| src/minitorch/autograd.py                 |      135 |        4 |       46 |        5 |     95% |65, 77, 130, 186->182, 246 |
| src/minitorch/batch\_augment.py           |       91 |       17 |       30 |       10 |     76% |23, 27, 48, 50, 73, 79, 92, 94, 104, 117->119, 124, 128-132, 135, 147 |
| src/minitorch/data.py                     |      447 |       31 |      184 |       24 |     91% |100->102, 114->exit, 236, 260, 347, 384-385, 401, 432->exit, 436-437, 475-476, 492, 495-496, 500->exit, 503, 515, 525, 530-531, 535-536, 541-542, 622, 646, 671, 687, 693, 700, 721, 729, 732 |
| src/minitorch/distributions.py            |      369 |        7 |       34 |        2 |     98% |54, 423, 501, 523, 532, 542, 546 |
| src/minitorch/explain.py                  |      125 |        1 |       28 |        1 |     99% |        69 |
| src/minitorch/export.py                   |      105 |        2 |       56 |        2 |     98% |  147, 274 |
| src/minitorch/functional/\_utils.py       |       36 |        1 |       16 |        1 |     96% |        27 |
| src/minitorch/functional/activation.py    |      139 |        0 |       20 |        1 |     99% |  132->136 |
| src/minitorch/functional/conv.py          |      291 |        9 |       92 |       10 |     95% |170, 207, 227, 257, 263, 283->285, 288, 322, 489, 518 |
| src/minitorch/functional/loss.py          |      209 |        0 |       66 |        2 |     99% |161->163, 194->197 |
| src/minitorch/functional/normalization.py |       73 |        2 |       28 |        2 |     96% |  121, 124 |
| src/minitorch/metrics.py                  |      230 |        1 |       62 |        1 |     99% |        74 |
| src/minitorch/mnist\_data.py              |       94 |        6 |       24 |        6 |     90% |107, 110, 118, 121, 124, 140 |
| src/minitorch/model\_selection.py         |      143 |       15 |       56 |        6 |     89% |24-25, 27, 33, 55, 70, 108->110, 116->119, 125, 140, 146, 149, 156-157, 174, 212, 232 |
| src/minitorch/models.py                   |      382 |       14 |      104 |       13 |     94% |541, 564, 581, 588, 616->618, 618->620, 621, 623, 627, 631, 633, 672, 696, 698, 700, 753 |
| src/minitorch/nn/activation.py            |      114 |        1 |        2 |        1 |     98% |       131 |
| src/minitorch/nn/conv.py                  |      140 |        6 |       18 |        2 |     94% |43, 109, 163-166 |
| src/minitorch/nn/graph.py                 |      139 |        0 |       24 |        1 |     99% |  176->178 |
| src/minitorch/nn/linear.py                |       70 |        3 |       14 |        2 |     94% |78, 88, 132 |
| src/minitorch/nn/lora.py                  |       87 |        0 |       30 |        1 |     99% |  137->139 |
| src/minitorch/nn/loss.py                  |      108 |        1 |        2 |        0 |     99% |       107 |
| src/minitorch/nn/module.py                |      257 |        9 |      126 |       13 |     94% |79, 108-109, 121, 138, 187, 203, 220, 270->269, 273, 296->295, 302->301, 331->329, 337->336 |
| src/minitorch/nn/normalization.py         |      116 |        5 |       30 |        3 |     95% |53->exit, 173-174, 182, 194, 211 |
| src/minitorch/nn/prune.py                 |      111 |        4 |       38 |        4 |     95% |76->79, 117-118, 122, 166 |
| src/minitorch/nn/rnn.py                   |      179 |        1 |       50 |        1 |     99% |       230 |
| src/minitorch/nn/transformer.py           |      209 |        4 |       44 |        3 |     97% |61, 88, 92, 441 |
| src/minitorch/nn/utils.py                 |       85 |        1 |       34 |        3 |     97% |55->54, 65->64, 93 |
| src/minitorch/nn/vision.py                |       79 |       10 |       22 |        7 |     83% |37, 43, 51, 55, 62, 84, 113, 125, 141, 167 |
| src/minitorch/optim/adafactor.py          |       96 |       11 |       42 |       10 |     83% |59, 63, 66, 68, 70, 81-84, 114->116, 122->124, 140, 148 |
| src/minitorch/optim/adam.py               |      131 |        2 |       28 |        1 |     98% |   72, 136 |
| src/minitorch/optim/lbfgs.py              |      120 |        1 |       42 |        3 |     98% |136->202, 179->187, 198 |
| src/minitorch/optim/lr\_scheduler.py      |      270 |        9 |       84 |        8 |     95% |46-48, 172, 235, 269, 309, 390, 422, 452->450 |
| src/minitorch/optim/optimizer.py          |      139 |        2 |       78 |        2 |     98% |  168, 176 |
| src/minitorch/optim/rmsprop.py            |       52 |        1 |       20 |        1 |     97% |        94 |
| src/minitorch/optim/swa\_utils.py         |       88 |        1 |       30 |        1 |     98% |        98 |
| src/minitorch/optim/wrappers.py           |      106 |        5 |       42 |        5 |     93% |59, 66, 79-80, 91->89, 95 |
| src/minitorch/plot.py                     |      233 |        3 |      102 |        7 |     97% |52, 124, 192, 230->226, 268->267, 302->307, 378->371 |
| src/minitorch/profiler.py                 |      187 |        0 |       50 |        3 |     99% |79->77, 165->168, 168->163 |
| src/minitorch/rl/agents.py                |      246 |        0 |       68 |        2 |     99% |247->249, 358->360 |
| src/minitorch/rl/envs.py                  |      197 |        1 |       50 |        1 |     99% |       222 |
| src/minitorch/rl/gymnasium\_adapter.py    |       61 |        7 |       28 |        8 |     83% |22, 27, 44, 46, 54, 57, 68, 84->exit |
| src/minitorch/serialization.py            |       41 |        1 |       12 |        1 |     96% |        54 |
| src/minitorch/tensor.py                   |     1303 |       32 |      290 |       26 |     96% |180->182, 196-199, 280->282, 297->exit, 358, 371, 408, 446, 461->463, 500, 509, 518, 538, 570, 582, 589, 673, 676, 711, 767, 830, 899, 902, 952, 967, 980, 1334->1336, 1800, 1814, 1823, 1835, 1863, 1995, 2008 |
| src/minitorch/text.py                     |      127 |        2 |       38 |        2 |     98% |   97, 136 |
| src/minitorch/tokenizers.py               |       68 |       12 |       20 |        4 |     80% |19, 22, 25, 28, 31, 65, 81, 86, 88-89, 104, 114 |
| src/minitorch/train\_mnist.py             |      141 |       10 |       34 |        6 |     89% |76->78, 86, 97-99, 107-109, 160, 262-266 |
| src/minitorch/training.py                 |      469 |       34 |      172 |       30 |     89% |72, 114, 155->exit, 292, 305->318, 327, 329, 332, 340-341, 384-385, 406, 409, 412, 414, 416, 420, 422, 432, 446, 447->449, 453, 456-458, 466, 467->469, 472-473, 491, 498, 654, 657->656, 683->685, 686, 725, 743-745 |
| src/minitorch/transforms.py               |      128 |        6 |       22 |        1 |     95% |90, 118, 149, 179, 216, 227 |
| src/minitorch/tune.py                     |      165 |        2 |       38 |        2 |     98% |  162, 296 |
| src/minitorch/utils/checkpoint.py         |      108 |        4 |       46 |        8 |     92% |40->39, 46, 66, 116->118, 124, 131->133, 176->193, 179 |
| src/minitorch/viz.py                      |       59 |        1 |       26 |        1 |     98% |        32 |
| **TOTAL**                                 | **10722** |  **303** | **2974** |  **263** | **96%** |           |

28 files skipped due to complete coverage.
