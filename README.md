# MNIST PyTorch Model

This project implements and compares convolutional neural networks (CNNs) trained on the MNIST handwritten digits dataset using PyTorch.

## Goal and models

The primary goal is to attain `99.4%` accuracy with <20K parameters in less than 20 epochs. Additionally, use `Batch Normalisation`, `Dropout` and `Global Average Pooling` (to replace a fully connected layer at the end) as well.

The two models we are comparing are,

1. ModelWithoutBN
2. ModelWithBNAndDropout

## Project Layout

```sh
.
├── README.md
├── logs
│   └── fit
│       ├── Accuracy_ModelWithBNAndDropout
│       │   └── events.out.tfevents.1758488620.df252e48e96c.303.4
│       ├── Accuracy_ModelWithoutBN
│       │   └── events.out.tfevents.1758487843.df252e48e96c.303.2
│       ├── Average Loss_ModelWithBNAndDropout
│       │   └── events.out.tfevents.1758488620.df252e48e96c.303.3
│       ├── Average Loss_ModelWithoutBN
│       │   └── events.out.tfevents.1758487843.df252e48e96c.303.1
│       └── events.out.tfevents.1758487795.df252e48e96c.303.0
└── notebook.ipynb
```

- `logs` folder contain the logs for [tensorboard](https://www.tensorflow.org/tensorboard)
- `notebook.ipynb` contains the model definitions, logging, train and test code

## Model Architecture

```sh
----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Conv2d-1           [-1, 16, 28, 28]             160
              ReLU-2           [-1, 16, 28, 28]               0

            Conv2d-3           [-1, 16, 28, 28]           2,320
              ReLU-4           [-1, 16, 28, 28]               0
       BatchNorm2d-5           [-1, 16, 28, 28]              32
         MaxPool2d-6           [-1, 16, 14, 14]               0

            Conv2d-7           [-1, 32, 14, 14]           4,640
              ReLU-8           [-1, 32, 14, 14]               0
       BatchNorm2d-9           [-1, 32, 14, 14]              64
          Dropout-10           [-1, 32, 14, 14]               0

           Conv2d-11           [-1, 32, 14, 14]           9,248
             ReLU-12           [-1, 32, 14, 14]               0
      BatchNorm2d-13           [-1, 32, 14, 14]              64
        MaxPool2d-14             [-1, 32, 7, 7]               0

           Conv2d-15             [-1, 16, 5, 5]           4,624
             ReLU-16             [-1, 16, 5, 5]               0
      BatchNorm2d-17             [-1, 16, 5, 5]              32

           Conv2d-18             [-1, 16, 3, 3]           2,320
             ReLU-19             [-1, 16, 3, 3]               0
      BatchNorm2d-20             [-1, 16, 3, 3]              32

           Conv2d-21             [-1, 10, 1, 1]           1,450
             ReLU-22             [-1, 10, 1, 1]               0
             
        AvgPool2d-23             [-1, 10, 1, 1]               0
================================================================
Total params: 24,986
Trainable params: 24,986
Non-trainable params: 0
----------------------------------------------------------------
Input size (MB): 0.00
Forward/backward pass size (MB): 0.86
Params size (MB): 0.10
Estimated Total Size (MB): 0.96
----------------------------------------------------------------
```

## Logs and Visualisations

Please open up tensorboard by running the following command inside the project directory:

```sh
tensorboard --logdir logs/fit
```

Navigate to <http://localhost:6006/?darkMode=true#scalars> to open up the dashboard.

### Accuracy and Loss

#### Accuracy

The maximum accuracy achieved was 99.46% using 24K parameters.
![Accuracy](accuracy.png "Accuracy")

#### Loss

![Loss](loss.png "Loss")

### Activation Maps

Activation maps for both the models were logged using Pytorch Forward Hooks,
![Activation Maps](activation_maps.gif "Activation Maps")

These can be viewed on Tensorboard at <http://localhost:6006/?darkMode=true#images>
