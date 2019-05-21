# 帮助文档

## reshape层

### view(*args) $\rightarrow$ Tensor

返回一个有相同数据但大小不同的tenser。返回的tenser必须有与原tenser相同的数据和相同数目的元素，但可以有不同的大小。一个tenser必须是连续的<font color=red>`contiguous()`</font>才能被查看。

**参数：**

简单来看，view的参数就好比一个矩阵的行和列的值，当为一个数n的时候，则将数据大小变为1xn。

**例：**

```python
>>> x = torch.randn(4, 4)
>>> x.size()
torch.Size([4, 4])
>>> y = x.view(16)
>>> y.size()
torch.Size([16])
>>> z = x.view(-1, 8)  # the size -1 is inferred from other dimensions
>>> z.size()
torch.Size([2, 8])
```



## 全连接层(Linear layers)

```python
class torch.nn.Linear(in_features, out_features, bias=True)
```

对输入数据做线性变换：**y*=*Ax**+**b**

**参数：**

- **in_features** - 每个输入样本的大小
- **out_features** - 每个输出样本的大小
- **bias** - 若设置为False，这层不会学习偏置。默认值：True

**形状：**

- **输入:** （**N**,  **in_features**)
- **输出：** (**N**, **out_features**)

**变量：**

- **weight** -形状为(out_features x in_features)的模块中可学习的权值
- **bias** -形状为(out_features)的模块中可学习的偏置

**例子：**

```python
>>> m = nn.Linear(20, 30)
>>> input = autograd.Variable(torch.randn(128, 20))
>>> output = m(input)
>>> print(output.size())
```



## 卷积层

### 激活函数(activity)

激活函数作用在人工神经网络上，负责将射精元的输入映射到输出端。增加了神经网络的非线性，使得神经网络可以任意逼近任意非线性函数，从而使神经网络应用到众多的非线性模型中。

#### ReLU

```python
class torch.nn.ReLU(inplace=False)
```

**函数表达式：**
$$
ReLU(x)=max(0,x)
$$
**参数：**

- inplace – 可以选择的进行操作-可选参数，默认为False

**例子：**

```python
  >>> m = nn.ReLU()
  >>> input = torch.randn(2)
  >>> output = m(input)
```



#### LeakyReLU

```python
class torch.nn.LeakyReLU(negative_slope=0.01, inplace=False)
```

**函数表达式：**
$$
LeakyReLU(x)=max(0,x)+negative_slope∗min(0,x)
$$
**参数：**

- **negative_slope** - 控制负斜率的角度。默认值：1e-2
- **inplace** - 可以选择的进行操作-可选参数。默认：`False`

**例子：**

```python
>>> m = nn.LeakyReLU(0.1)
>>> input = torch.randn(2)
>>> output = m(input)
```



#### Sigmoid

```python
class torch.nn.Sigmoid
```

**函数表达式：**
$$
Sigmoid(x)=\cfrac{1}{1+exp(−x)}
$$
**图像：**

**例子：**

```python
>>> m = nn.Sigmoid()
>>> input = torch.randn(2)
>>> output = m(input)
```



#### Tanh

```python
class torch.nn.Tanh
```

**函数表达式：**
$$
Tanh(x)=tanh(x)=\frac{e^x−e^{−x}}{e^x+e^{−x}}
$$
**函数图像：**

**例子：**

```python
>>> m = nn.Tanh()
>>> input = torch.randn(2)
>>> output = m(input)
```



#### Softmax

```python
class torch.nn.Softmax(dim=None)
```

将Softmax函数应用于n维输入Tensor，对它们进行重新缩放，使得n维输出Tensor的元素位于[0,1]范围内并且总和为1。

**函数表达式：**
$$
Softmax(xi​)=\frac{exp(x_i)}{∑_jexp(x_j)}
$$
**返回：**

- 一个和输入相同尺寸和形状的张量，其值在[0,1]范围内

**参数：**

- dim – Softmax将要计算的维度

**例子：**

```python
>>> m = nn.Softmax()
>>> input = torch.randn(2, 3)
>>> output = m(input)
```



### 池化函数(pooling)

在神经网络中，池化函数(Pooling Function)一般将上一层卷积函数的结果作为自己的输入。经过卷积层提取过特征之后，我们得到的通道数可能会增大很多，也就是说数据的维度会变得更高，这个时候就需要对数据进行池化操作，也就是降维操作。

池化操作是用每个矩阵的最大值或是平均值来代表这个矩阵，从而实现元素个数的减少，并且最大值和平均值操作可以使得特征提取具有“平移不变性”。

#### AvgPool1d

```python
torch.nn.functional.avg_pool1d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True)
```

对由几个输入平面组成的输入信号进行一维平均池化。一般情况下我们只需要用到`kernel_size, stride=None, padding=0`这三个参数。

**参数：**

- kernel_size – 窗口的大小
- stride – 窗口的步长。默认值为kernel_size
- padding – 在两边添加隐式零填充
- ceil_mode – 当为True时，将使用ceil代替floor来计算输出形状
- count_include_pad – 当为True时，这将在平均计算时包括补零

**例子：**

```python
>>> # pool of square window of size=3, stride=2
>>> input = Variable(torch.Tensor([[[1,2,3,4,5,6,7]]]))
>>> F.avg_pool1d(input, kernel_size=3, stride=2)
Variable containing:
(0 ,.,.) =
  2  4  6
[torch.FloatTensor of size 1x1x3]
```



#### AvgPool2d

```python
torch.nn.functional.avg_pool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True)
```

在kh x kw区域中应用步长为dh x dw的二维平均池化操作。输出特征的数量等于输入平面的数量。一般情况下我们只需要用到`kernel_size, stride=None, padding=0`这三个参数。

**参数：**

- input – 输入的张量 (minibatch x in_channels x iH x iW)
- kernel_size – 池化区域的大小，可以是单个数字或者元组 (kh x kw)
- stride – 池化操作的步长，可以是单个数字或者元组 (sh x sw)。默认等于核的大小
- padding – 在输入上隐式的零填充，可以是单个数字或者一个元组 (padh x padw)，默认: 0
- ceil_mode – 定义空间输出形状的操作
- count_include_pad – 除以原始非填充图像内的元素数量或kh * kw

**例子:**

```python
>>> # pool of square window of size=3, stride=2
>>> m = nn.AvgPool2d(3, stride=2)
>>> # pool of non-square window
>>> m = nn.AvgPool2d((3, 2), stride=(2, 1))
>>> input = torch.randn(20, 16, 50, 32)
>>> output = m(input)
```



#### AvgPool3d

```python
torch.nn.AvgPool3d(kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True)
```

在kt x kh x kw区域中应用步长为dt x dh x dw的二维平均池化操作。输出特征的数量等于 input planes / dt。一般情况下我们只需要用到`kernel_size, stride=None, padding=0`这三个参数。

**参数：**

- input – 输入的张量 (minibatch x in_channels x iH x iW)
- kernel_size – 池化区域的大小，可以是单个数字或者元组 (kh x kw)
- stride – 池化操作的步长，可以是单个数字或者元组 (sh x sw)。默认等于核的大小
- padding – 在输入上隐式的零填充，可以是单个数字或者一个元组 (padh x padw)，默认: 0
- ceil_mode – 定义空间输出形状的操作
- count_include_pad – 除以原始非填充图像内的元素数量或kh * kw

**例子：**

```python
>>> # pool of square window of size=3, stride=2
>>> m = nn.AvgPool3d(3, stride=2)
>>> # pool of non-square window
>>> m = nn.AvgPool3d((3, 2, 2), stride=(2, 1, 2))
>>> input = torch.randn(20, 16, 50,44, 31)
>>> output = m(input)
```



#### MaxPool1d

```python
torch.nn.functional.max_pool1d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)
```

在由多个输入平面组成的输入信号上应用1D最大池化。如果`padding`非零，则输入在两侧隐含地填充零点`padding`数。`dilation`控制内核点之间的间距。

**参数：**

- kernel_size – 池化区域的大小，可以是单个数字或者元组 (kh x kw)
- stride – 池化操作的步长，可以是单个数字或者元组 (sh x sw)。默认等于核的大小
- padding – 在输入上隐式的零填充，可以是单个数字或者一个元组 (padh x padw)，默认: 0
- return_indices – 如果为True, 将返回最大索引和输出。
- ceil_mode – 定义空间输出形状的操作

**例子：**

```python
>>> # pool of size=3, stride=2
>>> m = nn.MaxPool1d(3, stride=2)
>>> input = torch.randn(20, 16, 50)
>>> output = m(input)
```



#### MaxPool2d

```python
torch.nn.functional.max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)
```

在由多个输入平面组成的输入信号上应用2D最大池化。如果`padding`非零，则输入在两侧隐含地填充零点`padding`数。`dilation`控制内核点之间的间距。

**参数：**

- kernel_size – 池化区域的大小，可以是单个数字或者元组 (kh x kw)
- stride – 池化操作的步长，可以是单个数字或者元组 (sh x sw)。默认等于核的大小
- padding – 在输入上隐式的零填充，可以是单个数字或者一个元组 (padh x padw)，默认: 0
- return_indices – 如果为True, 将返回最大索引和输出。
- ceil_mode – 定义空间输出形状的操作

**例子：**

```python
>>> # pool of square window of size=3, stride=2
>>> m = nn.MaxPool2d(3, stride=2)
>>> # pool of non-square window
>>> m = nn.MaxPool2d((3, 2), stride=(2, 1))
>>> input = torch.randn(20, 16, 50, 32)
>>> output = m(input)
```



#### MaxPool3d

```python
torch.nn.functional.max_pool3d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)
```

在由几个输入平面组成的输入信号上应用3D自适应最大池化。如果`padding`非零，则输入在两侧隐含地填充零点`padding`数。`dilation`控制内核点之间的间距。

**参数：**

- kernel_size – 池化区域的大小，可以是单个数字或者元组 (kh x kw)
- stride – 池化操作的步长，可以是单个数字或者元组 (sh x sw)。默认等于核的大小
- padding – 在输入上隐式的零填充，可以是单个数字或者一个元组 (padh x padw)，默认: 0
- return_indices – 如果为True, 将返回最大索引和输出。
- ceil_mode – 定义空间输出形状的操作

**例子：**

```python
>>> # pool of square window of size=3, stride=2
>>> m = nn.MaxPool3d(3, stride=2)
>>> # pool of non-square window
>>> m = nn.MaxPool3d((3, 2, 2), stride=(2, 1, 2))
>>> input = torch.randn(20, 16, 50,44, 31)
>>> output = m(input)
```



### 一维卷积层

```python 
class torch.nn.Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True)
```

一维卷积层，输入的尺度是(N, C_in,L)，输出尺度（ N,C_out,L_out）的计算方式：  

$$ out(N_i, C_{out_j})=bias(C *{out_j})+\sum^{C*{in}-1}*{k=0}weight(C*{out_j},k)\bigotimes input(N_i,k) $$

**说明**   

`bigotimes`: 表示相关系数计算   
 `stride`: 控制相关系数的计算步长  
 `dilation`: 用于控制内核点之间的距离，详细描述在[这里](https://github.com/vdumoulin/conv_arithmetic/blob/master/README.md)      
 `groups`: 控制输入和输出之间的连接， `group=1`，输出是所有的输入的卷积；`group=2`，此时相当于有并排的两个卷积层，每个卷积层计算输入通道的一半，并且产生的输出是输出通道的一半，随后将这两个输出连接起来。

**参数：**  

- in_channels(`int`) – 输入信号的通道
- out_channels(`int`) – 卷积产生的通道
- kerner_size(`int` or `tuple`) - 卷积核的尺寸
- stride(`int` or `tuple`, `optional`) - 卷积步长
- padding (`int` or `tuple`, `optional`)- 输入的每一条边补充0的层数   
- dilation(`int` or `tuple`, `optional``) – 卷积核元素之间的间距
- groups(`int`, `optional`) – 从输入通道到输出通道的阻塞连接数
- bias(`bool`, `optional`) - 如果`bias=True`，添加偏置

**shape:**
 输入: (N,C_in,L_in)  
 输出: (N,C_out,L_out)   
 输入输出的计算方式： 
 $$L_{out}=floor((L_{in}+2*padding-dilation*(kernerl_size-1)-1)/stride+1)$$

**变量:**
 weight(`tensor`) - 卷积的权重，大小是(`out_channels`, `in_channels`, `kernel_size`)  
 bias(`tensor`) - 卷积的偏置系数，大小是（`out_channel`）  

**example:**

```python
>>> m = nn.Conv1d(16, 33, 3, stride=2)
>>> input = autograd.Variable(torch.randn(20, 16, 50))
>>> output = m(input)
```



### 二维卷积层

```python
class torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True)
```

二维卷积层, 输入的尺度是(N, C_in,H,W)，输出尺度（N,C_out,H_out,W_out）的计算方式：  

$$out(N_i, C_{out_j})=bias(C_{out_j})+\sum^{C_{in}-1}*{k=0}weight(C*{out_j},k)\bigotimes input(N_i,k)$$  

**说明**

 `bigotimes`: 表示二维的相关系数计算 `stride`: 控制相关系数的计算步长 
 `dilation`: 用于控制内核点之间的距离，详细描述在[这里](https://github.com/vdumoulin/conv_arithmetic/blob/master/README.md)
 `groups`: 控制输入和输出之间的连接： `group=1`，输出是所有的输入的卷积；`group=2`，此时相当于有并排的两个卷积层，每个卷积层计算输入通道的一半，并且产生的输出是输出通道的一半，随后将这两个输出连接起来。      

参数`kernel_size`，`stride,padding`，`dilation`也可以是一个`int`的数据，此时卷积height和width值相同;也可以是一个`tuple`数组，`tuple`的第一维度表示height的数值，tuple的第二维度表示width的数值

**参数：**  

- in_channels(`int`) – 输入信号的通道
- out_channels(`int`) – 卷积产生的通道
- kerner_size(`int` or `tuple`) - 卷积核的尺寸
- stride(`int` or `tuple`, `optional`) - 卷积步长
- padding(`int` or `tuple`, `optional`) - 输入的每一条边补充0的层数
- dilation(`int` or `tuple`, `optional`) – 卷积核元素之间的间距
- groups(`int`, `optional`) – 从输入通道到输出通道的阻塞连接数
- bias(`bool`, `optional`) - 如果`bias=True`，添加偏置

**shape:**

 输入: (N,C_in,H_in,W_in) 
 输出: (N,C_out,H_out,W_out)

 输入输出计算方式：
$$
H_{out}=floor((H_{in}+2*padding[0]-dilation[0]*(kernerl_size[0]-1)-1)/stride[0]+1)
$$

$$
W_{out}=floor((W_{in}+2*padding[1]-dilation[1]*(kernerl_size[1]-1)-1)/stride[1]+1)
$$

**变量:**
 weight(`tensor`) - 卷积的权重，大小是(`out_channels`, `in_channels`,`kernel_size`)
 bias(`tensor`) - 卷积的偏置系数，大小是（`out_channel`）  

**example:**

```python
>>> # With square kernels and equal stride
>>> m = nn.Conv2d(16, 33, 3, stride=2)
>>> # non-square kernels and unequal stride and with padding
>>> m = nn.Conv2d(16, 33, (3, 5), stride=(2, 1), padding=(4, 2))
>>> # non-square kernels and unequal stride and with padding and dilation
>>> m = nn.Conv2d(16, 33, (3, 5), stride=(2, 1), padding=(4, 2), dilation=(3, 1))
>>> input = autograd.Variable(torch.randn(20, 16, 50, 100))
>>> output = m(input)
```



## 元素级相加层



## channel维度拼接层

### torch.cat

```
torch.cat(inputs, dimension=0) → Tensor
```

在给定维度上对输入的张量序列`seq` 进行连接操作。

`torch.cat()`可以看做 `torch.split()` 和 `torch.chunk()`的反操作。 `cat()` 函数可以通过下面例子更好的理解。 

**参数:**

- inputs (*sequence of Tensors*) – 可以是任意相同Tensor 类型的python 序列
- dimension (*int*, *optional*) – 沿着此维连接张量序列。

**例子：**

```python
>>> x = torch.randn(2, 3)
>>> x

 0.5983 -0.0341  2.4918
 1.5981 -0.5265 -0.8735
[torch.FloatTensor of size 2x3]

>>> torch.cat((x, x, x), 0)

 0.5983 -0.0341  2.4918
 1.5981 -0.5265 -0.8735
 0.5983 -0.0341  2.4918
 1.5981 -0.5265 -0.8735
 0.5983 -0.0341  2.4918
 1.5981 -0.5265 -0.8735
[torch.FloatTensor of size 6x3]

>>> torch.cat((x, x, x), 1)

 0.5983 -0.0341  2.4918  0.5983 -0.0341  2.4918  0.5983 -0.0341  2.4918
 1.5981 -0.5265 -0.8735  1.5981 -0.5265 -0.8735  1.5981 -0.5265 -0.8735
[torch.FloatTensor of size 2x9]
```

## 

## 说明

本教程部分参考了[PyTorch中文手册](https://pytorch-cn.readthedocs.io/zh/latest/)和[PyTorch官方文档](https://pytorch.org/docs/stable/index.html)，如果想要更详细深入了解的请访问该手册和文档。


