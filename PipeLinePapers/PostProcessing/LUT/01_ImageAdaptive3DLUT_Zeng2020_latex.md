# Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time

Hui Zeng
  
Jianrui Cai
  
Lida Li
  
Zisheng Cao
  
Lei Zhang
Fellow, IEEE
H. Zeng, J. Cai L. Li and L. Zhang are with the Department of Computing, The
Hong Kong Polytechnic University, Hong Kong. (email: {cshzeng, csjcai, cslli, cslzhang}@comp.polyu.edu.hk).
Z. Cao is with the Camera Group of DJI Innovations Co., Ltd, Shenzhen, China (e-mail: zisheng.cao@dji.com).
This work is supported by the Hong Kong RGC RIF grant (R5001-18).

###### Abstract

Recent years have witnessed the increasing popularity of learning based methods to enhance the color and tone of photos. However, many existing photo enhancement methods either deliver unsatisfactory results or consume too much computational and memory resources, hindering their application to high-resolution images (usually with more than 12 megapixels) in practice. In this paper, we learn image-adaptive 3-dimensional lookup tables (3D LUTs) to achieve fast and robust photo enhancement. 3D LUTs are widely used for manipulating color and tone of photos, but they are usually manually tuned and fixed in camera imaging pipeline or photo editing tools. We, for the first time to our best knowledge, propose to learn 3D LUTs from annotated data using pairwise or unpaired learning. More importantly, our learned 3D LUT is image-adaptive for flexible photo enhancement. We learn multiple basis 3D LUTs and a small convolutional neural network (CNN) simultaneously in an end-to-end manner. The small CNN works on the down-sampled version of the input image to predict content-dependent weights to fuse the multiple basis 3D LUTs into an image-adaptive one, which is employed to transform the color and tone of source images efficiently. Our model contains less than 600K parameters and takes less than 2 ms to process an image of 4K resolution using one Titan RTX GPU. While being highly efficient, our model also outperforms the state-of-the-art photo enhancement methods by a large margin in terms of PSNR, SSIM and a color difference metric on two publically available benchmark datasets. Code will be released at <https://github.com/HuiZeng/Image-Adaptive-3DLUT>.

###### Index Terms:

Photo enhancement, photo retouching, 3D lookup table, color enhancement, tone enhncement.

## 1 Introduction

In the digital camera imaging process, it is an indispensable step to enhance the perceptual quality of output photos by using several cascaded modules such as exposure compensation, hue/saturation adjustment, color space conversion and manipulation, tone mapping and gamma correction [[1](#bib.bib1)]. These modules are often manually tuned by experienced engineers, which is very cumbersome since the results need to be evaluated in many different scenes. The images output by digital cameras may still need post-processing/retouching to further enhance their visual quality. Unfortunately, photo retouching is also a demanding and tedious task, which requires expertise in photograph and has complicated procedures when using professional image editing tools such as PhotoShop. It is highly desirable to learn an automatic photo enhancement model, which can robustly and efficiently enhance the perceptual quality of images captured under various scenes [[2](#bib.bib2)].

The above practical demands have motivated the research of automatic photo enhancement. Bychkovsky et al.[[3](#bib.bib3)] made the pioneering attempt by collecting the MIT-Adobe FiveK dataset, which contains 5,000 image pairs with human-retouched groundtruth. Given the input/output image pairs, they extracted a set of handcrafted features from them, and trained a regression model to predict the user’s adjustments [[3](#bib.bib3), [4](#bib.bib4)]. Yan et al.[[4](#bib.bib4)] further learned a ranking model which divides the color enhancement process into a set of sequential operations. However, photo retouching is a complex and content-dependent task. Due to the limited feature representation capability, the models learned by these methods are hard to achieve appealing enhancement results.

Recently, benefiting from the fast development of deep learning techniques [[5](#bib.bib5)], training deep neural networks for effective photo enhancement has becoming increasingly popular [[2](#bib.bib2), [6](#bib.bib6), [7](#bib.bib7), [8](#bib.bib8), [9](#bib.bib9), [10](#bib.bib10), [11](#bib.bib11)]. These deep enhancement methods can be further divided into two categories. The first category of methods learn a dense pixel-to-pixel mapping between the input and output image pairs [[7](#bib.bib7)], or predict pixel-wise transformations to enhance the input image [[2](#bib.bib2), [6](#bib.bib6), [10](#bib.bib10)]. However, the computational and memory costs of those methods are too heavy for practical applications, especially when the resolution of input images is high. For example, for an image taken by a mobile phone equipped with the Sony IMX586 CMOS sensor with 48 megapixels, 0.54 GB memory is needed to store one single input RGB image in float32 data type. It will cost hundreds of billions of FLOPs (floating point operations) and more than 20 GB memory for these pixel-wise methods to process an image of such resolution.

![Refer to caption](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_001.png)

Fig. 1. Framework of the proposed image-adaptive photo enhancement method. Our method learns multiple basis 3D LUTs and a small CNN weight predictor. The CNN model works on a down-sampled version of the input image to predict content-dependent weights. The predicted weights are used to fuse the basis 3D LUTs into an image-adaptive LUT, which is then used to transform the source image. Our method can be trained using either paired or unpaired data in an end-to-end manner.

Another category of deep enhancement methods train a deep neural network to predict probabilities of a set of pre-defined enhancement operators and/or parameters of a mapping curve to enhance the input image [[8](#bib.bib8), [9](#bib.bib9), [11](#bib.bib11)], following the strategy of the earlier methods [[3](#bib.bib3), [4](#bib.bib4)]. The networks take down-sampled low-resolution (LR) images as input to predict which ones of the pre-defined operators and/or mapping curves should be used to enhance the given high-resolution (HR) source images. Compared with the first category, this category of methods have potentials to achieve higher efficiency and lower memory consumption since the network only needs to process an LR image and the pre-defined operators are usually simple. However, the employed simple operators are not able to provide adequate enhancement capability, and they are hard to be directly learned from training data. These methods [[8](#bib.bib8), [9](#bib.bib9), [11](#bib.bib11)] thus employ the reinforcement learning strategy to iteratively enhance the input image, which however severely sacrifices the efficiency.

To address the limitations of existing methods on both enhancement quality and efficiency, we propose a new method which has advantages of high-efficiency, low memory-consumption and high-quality. Our method is partially motivated by the camera imaging pipeline [[1](#bib.bib1)] and professional image editing tools where the 1D and 3D lookup tables (LUTs) are used to adjust the hue, saturation, exposure, color and tone of photos. As one of the most classical yet widely used photo adjustment techniques, 3D LUT can achieve stable photo enhancement performance at very high efficiency. However, those 3D LUTs are mostly manually tuned by experienced experts in a very cumbersome and costly process. Furthermore, once manually tuned, the LUTs are fixed but not adaptive to different scenes. As a result, many different modes in digital cameras and dozens of LUTs in image editing tools are preset for user’s selection to fit for different scenes, which brings inconvenient user experience.

To achieve more expressive and intelligent photo enhancement capability while maintaining the advantages of 3D LUT such as high-efficiency and stability, we propose an end-to-end framework to learn image-adaptive 3D LUTs from high-quality images retouched by human experts. Fig. [1](#S1.F1 "Fig. 1 ‣ 1 Introduction ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time") illustrates the framework of the proposed method, which learns several (e.g., 3) basis 3D LUTs and a small CNN weight predictor. The basis 3D LUTs ensure that the color transform space from input to output images can be well covered, while the CNN model predicts content-dependent weights based on the down-sampled input image. The predicted weights are used to fuse the basis 3D LUTs into an image-adaptive one, which is then used to transform the source image. This process is functionally similar to the operation of choosing different modes in digital cameras or choosing different LUTs in image editing tools but it is automatic and more flexible. The proposed adaptive LUT based photo enhancement is very fast because only the trilinear interpolation is involved and this operation can be easily parallelized using GPU [[12](#bib.bib12)]. The whole model can be trained using either paired or unpaired data with different loss functions.

The highlights of this work are summarized as follows:

* •

  To the best of our knowledge, we are the first to learn 3D LUTs using either paired or unpaired datasets for automatic photo enhancement. More importantly, our proposed learning architecture can learn image-adaptive 3D LUTs to achieve intelligent and high performance photo enhancement, which cannot be achieved by the current 3D LUT models.
* •

  Our proposed model contains less than 600K parameters and takes less than 2 ms to process an image of 4K resolution using one Titan RTX GPU, which is highly efficient for deployment in practical applications.
* •

  Our extensive experiments on two publically available benchmark datasets validate that under either paired or unpaired settings, our model significantly outperforms state-of-the-art photo enhancement methods both quantitatively and qualitatively.

## 2 Related work

Photo enhancement is a long-standing topic with wide applications in camera imaging pipeline and photo retouching. We briefly review the related work towards these applications and the employed photo enhancement techniques as follows.

Enhancement in camera imaging pipeline. Camera imaging pipeline is a complex process which converts the sensor raw data to perceptually friendly color images. Under the divide and conquer principle, this process consists of a set of cascaded modules. For the enhancement part, those modules include exposure correction [[13](#bib.bib13), [14](#bib.bib14)], color constancy [[15](#bib.bib15), [16](#bib.bib16)], contrast enhancement [[17](#bib.bib17), [18](#bib.bib18)], color manipulation [[19](#bib.bib19), [20](#bib.bib20)] and tone mapping [[21](#bib.bib21), [22](#bib.bib22)], each of which has been widely studied in the past. According to [[1](#bib.bib1)], most of these modules in practical systems employ a common technique, i.e., 1D or 3D LUT. These LUTs are usually manually tuned and fixed in the imaging pipeline, which are however not flexible and intelligent enough. This motivates us to learn image-adaptive 3D LUTs to improve both the expressiveness and flexibility of photo enhancement in imaging pipeline.

Considering that the use of cascaded modules in existing imaging pipeline may result in accumulated errors, several attempts have been made to learn the entire pipeline using a deep neural network [[23](#bib.bib23), [24](#bib.bib24), [25](#bib.bib25)]. However, the robustness of such methods is hard to ensure and the computational cost is too heavy for camera devices. Different from these methods, we aim to improve the enhancement modules of the imaging pipeline, such as exposure correction, color manipulation and tone mapping, by learning image-adaptive 3D LUTs. Our method improves the flexibility and expressiveness of traditional imaging pipeline while maintaining their advantages such as stability and efficiency.

Enhancement in photo retouching. Photo retouching is widely used to further improve the perceptual quality of photos captured by digital cameras. Many professional software products (e.g., PhotoShop, Lightroom, 3D LUT Creator) and mobile applications (e.g., Snapseed, VSCO, Pollar) are designed for this purpose. However, using these tools to effectively render a high-quality photo requires much domain knowledge in photography and a lot of practices to get familiar with the operations. To alleviate the cost, many preset LUTs are provided in the tools or available on the internet. However, a preset LUT usually only fits for a specific type of scenes. It is still tedious and time-consuming to handle many photos with different content. Our proposed method could learn image-adaptive 3D LUTs which can automatically enhance photos based on their content.

Example-based photo transfer/enhancement. The example-based methods [[26](#bib.bib26), [27](#bib.bib27), [28](#bib.bib28), [29](#bib.bib29), [30](#bib.bib30)] transfer the color and style of a reference image to the target image. Traditionally, handcrafted features are designed to characterize the context and attribute of an example image, and manually designed operators are employed to perform the transformation. Recently, deep neural networks have been employed to extract more representative features and achieve more powerful and flexible (sometimes artistic) style transfer [[31](#bib.bib31), [32](#bib.bib32), [33](#bib.bib33)]. However, it is inconvenient to find a proper reference image in practical applications. Our method differs from this type of research in that it is totally automatic after the model is trained.

Learning-based photo enhancement. The learning-based methods aim to learn an enhancement model from input and target image datasets. The target images are usually retouched by human experts. It is expected that the trained model can automatically enhance an input image without additional operations. The pioneering work along this line is reported in [[3](#bib.bib3)], where Bychkovsky et al. developed the MIT-Adobe FiveK dataset and learned a mapping curve to approximate photographers’ adjustments. In [[4](#bib.bib4)], a dataset is collected to record the manual enhancement process of each image and a ranking model is learned based on the ordered image pairs. However, both these two methods learn a shallow model with a set of handcrafted features, which have limited representation capability.

Recently, significant progress has been made by training neural networks for photo enhancement. Yan et al.[[6](#bib.bib6)] fed a set of image descriptors into a multi-layer perceptron to predict pixel-wise quadratic color transforms. Gharbi et al.[[2](#bib.bib2)] proposed to learn the transformation coefficients in the bilateral space with high efficiency. Park et al.[[8](#bib.bib8)] introduced a deep reinforcement learning strategy for step-wise image enhancement by learning to predict the discrete probabilities of a set of predefined operators. Satoshi and Toshihiko [[11](#bib.bib11)] employed a similar reinforcement learning strategy to learn an unpaired photo enhancement model. In addition to employing predefined operators, Hu et al.[[9](#bib.bib9)] trained a neural network to fit a mapping curve, which can be viewed as a 1D LUT, to conduct photo enhancement. Chen et al.[[7](#bib.bib7)] employed a U-Net model to learn pixel-to-pixel mapping between input and output image pairs, while Wang et al.[[10](#bib.bib10)] trained a model to estimate the pixel-wise illumination map of input image.

Like [[8](#bib.bib8), [9](#bib.bib9), [11](#bib.bib11)], our method involves both basic operators (e.g. 3D LUTs) and CNN model for image enhancement; however, there are several significant differences. First, the operators employed in [[8](#bib.bib8), [9](#bib.bib9), [11](#bib.bib11)] are pre-defined and fixed, while the 3D LUTs in our method are learned from training data. Second, the pre-defined operators in previous methods, such as global exposure adjustment, contrast and saturation adjustment using one single parameter, are relatively simple and have limited expressive capability. The image-adaptive 3D LUTs learned in our method are much more expressive. Third, our method outputs the enhancement result using one single forward process, which is several orders faster than the iterative process in [[8](#bib.bib8), [9](#bib.bib9), [11](#bib.bib11)].

Unsupervised learning of photo enhancement models using unpaired data has recently been studied in [[7](#bib.bib7), [9](#bib.bib9), [11](#bib.bib11), [34](#bib.bib34)]. Our model can also be trained on unpaired data using an adversarial loss, and it demonstrates significant advantages over previous methods in both performance and efficiency. Details can be found in the section of experiments.

## 3 Methodology

In this section, we present in detail our framework to learn image-adaptive 3D LUTs using either paired or unpaired data.

### 3.1 3D LUT and trilinear interpolation

3D LUT is a classical yet very effective and widely used technique for photo enhancement.
As shown in Fig. [2](#S3.F2 "Fig. 2 ‣ 3.1 3D LUT and trilinear interpolation ‣ 3 Methodology ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time")(a), a 3D LUT defines a 3D lattice which consists of $M^{3}$ elements $\{\mathbf{V}\_{(i,j,k)}\}\_{i,j,k=0,...,M-1}$, where $M$ is the number of bins in each color channel. Each element $\mathbf{V}\_{(i,j,k)}$ defines an indexing RGB color $\{r^{I}\_{(i,j,k)},g^{I}\_{(i,j,k)},b^{I}\_{(i,j,k)}\}$ and the corresponding transformed output RGB color $\{r^{O}\_{(i,j,k)},g^{O}\_{(i,j,k)},b^{O}\_{(i,j,k)}\}$. The precision of this transformation is determined by the setting of $M$, which is usually set to 33 in practice. Given the value of $M$, the indexing RGB colors $\{r^{I}\_{(i,j,k)},g^{I}\_{(i,j,k)},b^{I}\_{(i,j,k)}\}\_{i,j,k=0,...,M-1}$ are obtained by uniformly discretizing the RGB color space. Different 3D LUTs have different output RGB colors $\{r^{O}\_{(i,j,k)},g^{O}\_{(i,j,k)},b^{O}\_{(i,j,k)}\}\_{i,j,k=0,...,M-1}$, which are the learnable parameters in our method. When $M=33$, a 3D LUT contains 108K ($3M^{3}$) parameters.

![Refer to caption](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_002.png)

Fig. 2. Illustration of (a) a 3D LUT containing $4^{3}$ elements and (b) the trilinear interpolation of one input.

The color transformation in 3D LUT is achieved by two basic operations: lookup and trilinear interpolation. Given an input RGB color $\{r^{I}\_{(x,y,z)},g^{I}\_{(x,y,z)},b^{I}\_{(x,y,z)}\}$, a lookup operation is conducted to find its location $(x,y,z)$ in the 3D LUT lattice:

|  |  |  |  |
| --- | --- | --- | --- |
|  | $$x=\frac{r^{I}\_{(x,y,z)}}{s},y=\frac{g^{I}\_{(x,y,z)}}{s},z=\frac{b^{I}\_{(x,y,z)}}{s},$$ |  | (1) |

where $s=\frac{C\_{max}}{M}$ and $C\_{max}$ is the maximum color value. After the location of the input RGB color is computed, its nearest 8 surrounding elements can be used to interpolate the output RGB via trilinear interpolation, which is illustrated in Fig. [2](#S3.F2 "Fig. 2 ‣ 3.1 3D LUT and trilinear interpolation ‣ 3 Methodology ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time")(b). Let $i=\lfloor x\rfloor,j=\lfloor y\rfloor,k=\lfloor z\rfloor$, where $\lfloor\cdot\rfloor$ is the floor function, and let $d\_{x}=\frac{r^{I}\_{(x,y,z)}-r^{I}\_{(i,j,k)}}{s}$, $d\_{y}=\frac{g^{I}\_{(x,y,z)}-g^{I}\_{(i,j,k)}}{s}$, $d\_{z}=\frac{b^{I}\_{(x,y,z)}-b^{I}\_{(i,j,k)}}{s}$. The transformed output RGB $\{r^{O}\_{(x,y,z)},g^{O}\_{(x,y,z)},b^{O}\_{(x,y,z)}\}$ can be derived by the trilinear interpolation as follows:

|  |  |  |  |
| --- | --- | --- | --- |
|  | $\displaystyle\scriptstyle c^{O}\_{(x,y,z)}$ | $\displaystyle\scriptstyle=(1-d\_{x})(1-d\_{y})(1-d\_{z})c^{O}\_{(i,j,k)}+d\_{x}(1-d\_{y})(1-d\_{z})c^{O}\_{(i+1,j,k)}$ |  |
|  |  |  |  |
| --- | --- | --- | --- |
|  |  | $\displaystyle\scriptstyle+(1-d\_{x})d\_{y}(1-d\_{z})c^{O}\_{(i,j+1,k)}+(1-d\_{x})(1-d\_{y})d\_{z}c^{O}\_{(i,j,k+1)}$ |  |
|  |  |  |  |
| --- | --- | --- | --- |
|  |  | $\displaystyle\scriptstyle+d\_{x}d\_{y}(1-d\_{z})c^{O}\_{(i+1,j+1,k)}+(1-d\_{x})d\_{y}d\_{z}c^{O}\_{(i,j+1,k+1)}$ |  |
|  |  |  |  |  |
| --- | --- | --- | --- | --- |
|  |  | $\displaystyle\scriptstyle+d\_{x}(1-d\_{y})d\_{z}c^{O}\_{(i+1,j,k+1)}+d\_{x}d\_{y}d\_{z}c^{O}\_{(i+1,j+1,k+1)},$ |  | (2) |

where $c\in\{r,g,b\}$. The above trilinear interpolation is sub-differentiable and it is easy to derive the gradient of $c^{O}\_{(i,j,k)}$. Since the trilinear interpolation of each input is independent of other pixels, this transformation can be easily parallelized using GPU.

### 3.2 Learning image-adaptive 3D LUTs

The traditional 3D LUT based image enhancement methods have two major limitations. First, the 3D LUTs are mostly manually designed, which is cumbersome and costly. Second, one 3D LUT can only provide a fixed transformation, which is hard to adapt to different scenes. Though existing camera devices or image editing tools provide a set of preset LUTs which can be manually selected to achieve different enhancement effects, this solution is however not flexible and convenient enough.

To address the first limitation, we choose to adopt the data-driven approach. For example, with a dataset which contains source and target images, we can learn one or multiple LUTs by optimizing some objective function. Once learned, those LUTs can be used to automatically enhance the given images. To address the second limitation, the model should be content-aware and adaptive to the input, and we propose to learn image-adaptive 3D LUTs to achieve this goal. An intuitive idea is to learn a classifier to perform scene classification, and then use different 3D LUTs to enhance different images. This strategy is adopted by many camera devices and image editing tools. Suppose that $N$ 3D LUTs, denoted by $\{\phi\_{n}\}\_{n=1,...,N}$, are learned. The classifier outputs $N$ probabilities $\{p\_{n}\}\_{n=1,...,N}$ for scene classification. This 3D LUT selection process can be described as follows:

|  |  |  |  |
| --- | --- | --- | --- |
|  | $$q=\phi\_{i}(x),\quad s.t.\quad i=\arg\max\_{n}{p\_{n}},$$ |  | (3) |

where $x$ denotes an input image and $q$ denotes the output. The above hard-voting strategy has several drawbacks. First of all, it is not easy to categorize the many possible scenes into a set of well-defined classes so that each class of images share the same LUT. Second, it requires a lot of 3D LUTs to cover a variety of scenes since each 3D LUT is independently used to enhance the input image. Third, the classifier is trained independently of the 3D LUTs so that the collaboration between them is not optimal. If the scene classification is incorrect, the selected 3D LUT may lead to very bad results.

In this work, we achieve image-adaptive 3D LUTs learning using a more effective and efficient way. We jointly learn a few basis 3D LUTs $\{\phi\_{n}\}\_{n=1,...,N}$ together with a small CNN model $f$ which predicts weights for the output of each LUT. For an input image $x$, the final enhancement output is obtained as:

|  |  |  |  |
| --- | --- | --- | --- |
|  | $$q=\sum\nolimits\_{n=1}^{N}w\_{n}\phi\_{n}(x),$$ |  | (4) |

where $\{w\_{n}\}\_{n=1,...,N}=f(x)$ are the content-dependent weights output by the CNN model. Our design only needs several (e.g., $N=3$) basis 3D LUTs to transform the input image and employs a soft-weighting strategy to achieve image content adaptive transformation. Furthermore, considering that pixels are transformed independently using trilinear interpolation in 3D LUTs, the operations in Eq. [4](#S3.E4 "In 3.2 Learning image-adaptive 3D LUTs ‣ 3 Methodology ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time") can be simplified as:

|  |  |  |  |
| --- | --- | --- | --- |
|  | $$q=(\sum\nolimits\_{n=1}^{N}w\_{n}\phi\_{n})(x).$$ |  | (5) |

That is, we can first fuse the multiple 3D LUTs into an image-adaptive 3D LUT, and then perform only one single trilinear interpolation. Such a design further improves the speed of our method to process high-resolution images. The objective function of our learning scheme can be written as follows:

|  |  |  |  |
| --- | --- | --- | --- |
|  | $$min\_{f,\phi\_{n}}\mathcal{L}(q,y),$$ |  | (6) |

where $f$ and $\phi\_{n}$ are the CNN model and basis 3D LUTs to be learned, $\mathcal{L}(q,y)$ denotes some loss functions (defined between the transformation output $q$ and target $y$) and regularization terms which will be discussed later.

TABLE 1
  
Details of the CNN weight predictor. C, D, F and $N$ represent convolutional block, dropout, fully-connected layer and number of weights, respectively.

| Layer | C1 | C2 | C3 | C4 | C5 | D | F |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Input | 256 | 128 | 64 | 32 | 16 | 8 | 8 |
| Kernel | 3 | 3 | 3 | 3 | 3 | – | 8 |
| Channel | 16 | 32 | 64 | 128 | 128 | 128 | $N$ |

The CNN weight predictor aims to understand the global context such as brightness, color and tones of the image to output content-dependent weights. Therefore, it only needs to work on the down-sampled version of the input image to largely save computational cost. Given an input image of any resolution, we simply use bilinear interpolation to downsample it to $256\times 256$ resolution for high efficiency. We have evaluated more complex downsampling strategies such as bicubic downsampling and box filter downsampling but found little difference on the final performance. The detailed architecture of the CNN model is described in Table [1](#S3.T1 "TABLE 1 ‣ 3.2 Learning image-adaptive 3D LUTs ‣ 3 Methodology ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"). It consists of 5 convolutional blocks, one dropout layer and one fully-connected layer. Each convolutional block contains a convolutional layer, a leaky ReLU [[35](#bib.bib35)] and an instance normalization [[36](#bib.bib36)] layer. The dropout rate is set to 0.5. The fully-connected layer output $N$ weights. The whole CNN model contains only 269K parameters when $N=3$.

Although our design makes 3D LUT image-adaptive, 3D LUT itself cannot adapt to different local areas within an image, which may result in less satisfied local enhancement quality in some challenging cases, as will be discussed in Section [4.7](#S4.SS7 "4.7 Limitation and discussion ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time").

### 3.3 Learning criteria

According to the given training data (e.g., paired or unpaired data), we can employ different loss functions in Eq. [6](#S3.E6 "In 3.2 Learning image-adaptive 3D LUTs ‣ 3 Methodology ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time") to train our model.

Pairwise learning. When a set of input images and their corresponding (human annotated) groundtruth images are available, one can simply use supervised learning methods to learn the photo enhancement model. Suppose that there are a number of $T$ training pairs $\{x\_{t},y\_{t}\}\_{t=1,2,...,T}$, where $x\_{t}$ and $y\_{t}$ denote a pair of input and target images. We simply employ the MSE loss to train the model:

|  |  |  |  |
| --- | --- | --- | --- |
|  | $$\mathcal{L}\_{mse}=\frac{1}{T}\sum\nolimits\_{t=1}^{T}\|q\_{t}-y\_{t}\|^{2},$$ |  | (7) |

where $q\_{t}$ is the output of Eq. [5](#S3.E5 "In 3.2 Learning image-adaptive 3D LUTs ‣ 3 Methodology ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time") with $x\_{t}$ as input. Note that other pairwise loss functions such as the $L\_{1}$ loss or color difference loss can also be used. We choose MSE loss just for its simplicity.

Unpaired learning. Though pairwise learning is easy to implement and tends to generate good enhancement results, the collection of pairwise data may be expensive or very difficult. Unsupervised learning of deep models using unpaired data has become increasingly popular recently, owing to the rapid development of Generative Adversarial Networks (GAN) [[37](#bib.bib37)]. By using the GAN loss, we can also learn photo enhancement models with unpaired training data. In such case, the multiple 3D LUTs together with the CNN weight predictor can be viewed as the Generator, denoted by $G$. One more CNN is introduced as the discriminator, denoted by $D$. In our experiment, $D$ has the same architecture as the CNN weight predictor (refer to Section [3.2](#S3.SS2 "3.2 Learning image-adaptive 3D LUTs ‣ 3 Methodology ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time")) with only two minor changes: the instance normalization and dropout layers are removed and the output dimension of the FC layer is set to 1.

The generator $G$ is trained to minimize:

|  |  |  |  |
| --- | --- | --- | --- |
|  | $$\mathcal{L}\_{G}=\mathop{\mathbb{E}}\limits\_{x}[-D(G(x))]+\lambda\_{1}\mathop{\mathbb{E}}\limits\_{x}[\|G(x)-x\|^{2}],$$ |  | (8) |

where the term $-D(G(x))$ enforces the generator $G$ to fool the discriminator $D$, and the term $\|G(x)-x\|^{2}$ ensures that the output image preserves the same content as the input image. $\lambda\_{1}$ is a constant parameter to balance the two terms. We set it as 1,000 following the setting in [[7](#bib.bib7)].

The discriminator is trained to minimize:

|  |  |  |  |
| --- | --- | --- | --- |
|  | $$\mathcal{L}\_{D}=\mathop{\mathbb{E}}\limits\_{x}[D(G(x))]-\mathop{\mathbb{E}}\limits\_{y}[D(y)]+\lambda\_{2}\mathop{\mathbb{E}}\limits\_{\widehat{y}}[(\|\bigtriangledown\_{\widehat{y}}D(\widehat{y})\|\_{2}-1)^{2}],$$ |  | (9) |

where the first two terms are the standard discriminator losses, the third term is the gradient penalty proposed in [[38](#bib.bib38)] to stabilize the training process, and $\widehat{y}$ is an example linearly interpolated by a pair of points from the generator distribution and target distribution. Parameter $\lambda\_{2}$ is fixed as 10 throughout our experiments following the setting in [[38](#bib.bib38)]. The final GAN loss is:

|  |  |  |  |
| --- | --- | --- | --- |
|  | $$\mathcal{L}\_{gan}=\mathcal{L}\_{G}+\mathcal{L}\_{D}.$$ |  | (10) |

The generator and discriminator are iteratively optimized at equal pace in our experiments.

### 3.4 Regularization

Using the $\mathcal{L}\_{mse}$ loss or the $\mathcal{L}\_{gan}$ loss, we can train the 3D LUTs and CNN weight predictor using gradient descent algorithms such as SGD with momentum [[39](#bib.bib39)] or Adam [[40](#bib.bib40)]. However, the optimized 3D LUTs may have unsmooth surfaces (please refer to Fig. [4](#S4.F4 "Fig. 4 ‣ 4.1 Experimental setup ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time")(a) for some visualized examples of learned 3D LUTs). The abrupt color changes in neighboring lattices of the 3D LUT may amplify the color difference after color transformation, causing some banding artifacts [[41](#bib.bib41)] in smooth areas of the enhanced image (please refer to Fig. [5](#S4.F5 "Fig. 5 ‣ 4.1 Experimental setup ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time")(a) for an example). In order to make the learned 3D LUTs more stable and robust, we introduce two regularization terms to the optimization process.

Smooth regularization. In order to stably convert the input RGB values into the desired color space without generating much artifacts, the output RGB values of the 3D LUTs should be locally smooth. The total variation (TV) [[42](#bib.bib42)] is a classical smooth regularization technique for image restoration. Inspired by TV, we propose a 3D smooth regularization term on the learning of 3D LUTs as follows:

|  |  |  |  |
| --- | --- | --- | --- |
|  | $\displaystyle\mathcal{R}\_{TV}$ | $\displaystyle=\sum\_{c\in\{r,g,b\}}\sum\_{i,j,k}(\|c^{O}\_{(i+1,j,k)}-c^{O}\_{(i,j,k)}\|^{2}+\|c^{O}\_{(i,j+1,k)}$ |  |
|  |  |  |  |  |
| --- | --- | --- | --- | --- |
|  |  | $\displaystyle-c^{O}\_{(i,j,k)}\|^{2}+\|c^{O}\_{(i,j,k+1)}-c^{O}\_{(i,j,k)}\|^{2}).$ |  | (11) |

We choose the $L\_{2}$ distance rather than the $L\_{1}$ distance in the above term to achieve smoother regularization.

In addition to the 3D LUTs themselves, the content-dependent weights $w\_{n}$ predicted by the CNN are also important to our image-adaptive LUT learning scheme. We thus introduce the $L\_{2}$-norm regularization on the predicted weights to improve the smoothness of the adaptively weighted 3D LUT. The overall smooth regularization term is as follows:

|  |  |  |  |  |
| --- | --- | --- | --- | --- |
|  | $\displaystyle\mathcal{R}\_{s}$ | $\displaystyle=\mathcal{R}\_{TV}+\sum\_{n}\|w\_{n}\|^{2}.$ |  | (12) |

Monotonicity regularization. Apart from smoothness, monotonicity is another property 3D LUTs should possess for two reasons. First, a monotonic transformation can preserve the relative brightness and saturation of input RGB values, ensuring natural enhancement result. Second, in practice the training data may be insufficient to cover the entire color space. Ensuring monotonicity can help to update the parameters that may not be activated by input RGB values, improving the generalization capability of the learned 3D LUTs. We therefore design a monotonicity regularization on 3D LUT learning as follows:

|  |  |  |  |
| --- | --- | --- | --- |
|  | $\displaystyle\mathcal{R}\_{m}$ | $\displaystyle=\sum\_{c\in\{r,g,b\}}\sum\_{i,j,k}[g(c^{O}\_{(i,j,k)}-c^{O}\_{(i+1,j,k)})+g(c^{O}\_{(i,j,k)}$ |  |
|  |  |  |  |  |
| --- | --- | --- | --- | --- |
|  |  | $\displaystyle-c^{O}\_{(i,j+1,k)})+g(c^{O}\_{(i,j,k)}-c^{O}\_{(i,j,k+1)})],$ |  | (13) |

where $g(\cdot)$ is defined as the standard ReLU operation, i.e., $g(a)=max(0,a)$ . The monotonicity regularization ensures that the output RGB values $c^{O}\_{(i,j,k)}$ increases with the index $i,j,k$ and larger $i,j,k$ indices corresponds to larger input RGB values in the 3D LUT lattice.

### 3.5 Final training losses and implementation

By incorporating the two regularization terms, the final loss functions used in paired learning and unpaired learning are as follows:

|  |  |  |  |
| --- | --- | --- | --- |
|  | $$\mathcal{L}\_{paired}=\mathcal{L}\_{mse}+\lambda\_{s}\mathcal{R}\_{s}+\lambda\_{m}\mathcal{R}\_{m},$$ |  | (14) |

|  |  |  |  |
| --- | --- | --- | --- |
|  | $$\mathcal{L}\_{unpaired}=\mathcal{L}\_{gan}+\lambda\_{s}\mathcal{R}\_{s}+\lambda\_{m}\mathcal{R}\_{m},$$ |  | (15) |

where the two constant parameters $\lambda\_{s}$ and $\lambda\_{m}$ are used to control the effects of the smooth and monotonicity regularization terms, respectively. We emperically set $\lambda\_{s}=0.0001$ and $\lambda\_{m}=10$ via an ablation study.

We implement our method based on PyTorch [[43](#bib.bib43)]. The trilinear interpolation of 3D LUT is parallelized via a CUDA parallel implementation. The standard Adam [[40](#bib.bib40)] optimizer with default parameters is employed to train our model. The batch size is set to 1 and the learning rate is fixed at $1e{-4}$ and $2e{-4}$ for paired and unpaired experiments, respectively. We randomly crop image patches with scale in the range [0.6,1.0], horizontally flip input/target image pairs, slightly adjust the brightness and saturation of input images for data augmentation. Among the $N$ 3D LUTs to be learned, the first one is initialized as an identity map while the others are initialized as zero maps. The bias of the FC layer is set to 1 which makes the initially predicted weight approach to 1. Such an initialization ensures that the initial output of our model is not far away from the input and thus increases the training speed. The other parameters of the CNN weight predictor are randomly initialized as in [[44](#bib.bib44)].

## 4 Experiments

### 4.1 Experimental setup

Datasets. We conduct experiments on two datasets: MIT-Adobe FiveK [[3](#bib.bib3)] and HDR+ [[45](#bib.bib45)]. The MIT-Adobe FiveK dataset [[3](#bib.bib3)] is currently the largest photo enhancement dataset with human retouched groundtruth. The dataset contains 5,000 raw photos, each of which was retouched by five human experts. Following the common practice [[2](#bib.bib2), [7](#bib.bib7), [8](#bib.bib8), [10](#bib.bib10)], the images retouched by expert C are used as the groundtruth in our experiments. The HDR+ dataset [[45](#bib.bib45)] is a burst photography dataset collected by Google camera group for research of high dynamic range (HDR) and low-light imaging on mobile cameras. It consists of a total of 3,640 scenes, each of which contains 2 to 10 raw photos. We train our model on this dataset to learn the HDR enhancement module of camera imaging pipeline. Specifically, the intermediate result of the aligned and merged frames (in DNG format) are transformed into TIF images with 16-bit dynamic range as the input, and the JPG images generated by manually fine-tuned HDR imaging pipeline are used as the groundtruth.

We conduct experiments on two different resolutions: 480p and the image original resolution (generally 12-13 megapixels). The aspect ratios of source images are mostly 4:3 or 3:4. To avoid unnatural deformation, we resize the short side of source images to 480 pixels for experiments on the 480p resolution.

Application settings. With the FiveK and HDR+ datasets, we perform experiments on two typical application scenarios: photo retouching and color/tone enhancement in camera imaging pipeline. In both applications, the target images are in the sRGB color space, have 8-bit dynamic range, and are compressed in JPG format. In the photo retouching application, the input images have the same format as the target images, while for color/tone enhancement in camera imaging pipeline, the input images are in the CIE XYZ color space [[46](#bib.bib46)] and have 16-bit dynamic range without compression. It should be noted that we only learn the color/tone enhancement part of the imaging pipeline rather than learning the entire pipeline from raw data to final RGB output.

TABLE 2
  
Ablation studies on the number ($N$) of LUTs and the effect of CNN weight predictor.

| $N$ | 1 (w/o CNN) | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| PSNR | 20.37 | 23.15 | 24.86 | 25.21 | 25.26 | 25.29 |
| SSIM | 0.852 | 0.884 | 0.917 | 0.922 | 0.924 | 0.926 |
| $\bigtriangleup E^{\*}$ | 13.47 | 9.83 | 8.07 | 7.61 | 7.58 | 7.54 |

Evaluation metrics. We employ three metrics including PSNR, SSIM [[47](#bib.bib47)] and delta E ($\bigtriangleup E^{\*}$) to evaluate different methods. Delta E is a color difference metric defined in the CIELAB color space which is proven consistent to human perception [[48](#bib.bib48)]. Contrary to PNSR and SSIM, a smaller $\bigtriangleup E^{\*}$ means better performance.

Fig. 3. Effects of different choices of parameters $\lambda\_{s}$ and $\lambda\_{m}$.

![Refer to caption](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_003.png)

(a) w/o regularization

![Refer to caption](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_004.png)

(b) smooth only

![Refer to caption](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_005.png)

(c) monotonicity only

![Refer to caption](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_006.png)

(d) smooth + monotonicity

Fig. 4. Visualization of each of the R, G, B channels of the three basis 3D LUTs learned (a) without regularization, (b) with only smooth regularization, (c) with only monotonicity regularization and (d) with both smooth and monotonicity regularization.

![Refer to caption](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_007.png)

Fig. 5. Enhancement results of a typical input image (a) without regularization, (b) with only smooth or (c) only monotonicity regularization, and (d) with both smooth and monotonicity regularization. Best viewed in color.

![Refer to caption](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_008.png)

Fig. 6. Visualization of the image-adaptive LUTs (after combination) generated by our model for three different images and their corresponding enhancement results.

### 4.2 Ablation study

We conduct ablation studies in this section to investigate the selection of the number ($N$) of 3D LUTs, analyze the roles of CNN weight predictor and regularization terms, and demonstrate the image adaptiveness of our model. We perform the ablation study experiments on the photo retouching task using paired data from the FiveK dataset, and the image resolution is set to 480p. During the ablation studies, 4,500 image pairs are used for training and 500 image pairs are used for testing.

The number $N$ of 3D LUTs. To determine the number $N$ of 3D LUTs and demonstrate the role of CNN weight predictor, we evaluate the performance of our model by setting $N=1$ without CNN weight predictor, and setting $N=\{1,2,3,4,5\}$ with CNN weight predictor. The PSNR, SSIM and $\bigtriangleup E^{\*}$ of different settings are reported in Table [2](#S4.T2 "TABLE 2 ‣ 4.1 Experimental setup ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"). One can see that, learning a single 3D LUT without the CNN weight predictor has poor performance (PSNR: 20.37, SSIM: 0.852 and $\bigtriangleup E^{\*}$: 13.47) because the 3D LUT itself can only perform fixed transformation for all images. Combining a single 3D LUT with a CNN weight predictor significantly improves the performance (PSNR: 23.15, SSIM: 0.884 and $\bigtriangleup E^{\*}$: 9.83) by making the transformation (mainly in brightness) adaptive to image content. Increasing the number of 3D LUTs from 1 to 3 noticeably boosts the performance (PSNR: 25.21, SSIM: 0.922 and $\bigtriangleup E^{\*}$: 7.61) because using multiple 3D LUTs improves much the expressiveness of color transforms. Further increasing $N$ from 3 to 5 brings minor improvements. We thus set $N=3$ in all our following experiments for a good trade-off between performance and model compactness. Compared to using one single 3D LUT, our final model with three 3D LUTs improves the PSNR, SSIM and $\bigtriangleup E^{\*}$ by 4.84 dB, 0.07 and 5.86, respectively, which validates the effectiveness of our design on learning image-adaptive 3D LUTs.

Selection of regularization parameters. In the paired and unpaired loss functions in Eqs. [14](#S3.E14 "In 3.5 Final training losses and implementation ‣ 3 Methodology ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time") and [15](#S3.E15 "In 3.5 Final training losses and implementation ‣ 3 Methodology ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"), we introduced two constant parameters $\lambda\_{s}$ and $\lambda\_{m}$ to control the effects of the smooth regularization $\mathcal{R}\_{s}$ and monotonicity regularization $\mathcal{R}\_{m}$. Here we conduct a set of experiments to determine the suitable choices of them. Generally, the smooth regularization should be small since a heavy smoothness penalty will result in flat 3D LUTs with limited transformation flexibility, while the monotonicity regularization can be relatively stronger. We thus evaluate and select $\lambda\_{s}$ and $\lambda\_{m}$ from $\{0,0.00001,0.0001,0.001,0.01,0.1\}$ and $\{0.1,0,1.0,10,100,1000\}$, respectively. When evaluating $\lambda\_{s}$, $\lambda\_{m}$ is fixed at 10, and when evaluating $\lambda\_{m}$, $\lambda\_{s}$ is fixed at 0.0001. In Fig. [3](#S4.F3 "Fig. 3 ‣ 4.1 Experimental setup ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"), we plot the PNSR curves w.r.t. $\lambda\_{s}$, $\lambda\_{m}$. We can see that a large $\lambda\_{s}$ (e.g., $>$0.0001) leads to worse PSNR. This is easy to understand because the smooth regularization constrains the transformation flexibility of 3D LUTs. In contrast, the PSNR is insensitive to the choice of $\lambda\_{m}$ since monotonicity is a natural constraint to 3D LUT.

In addition to the PSNR curves, we also visualize the effect of the two regularization terms on the learned 3D LUTs and the photo enhancement results. In Fig. [4](#S4.F4 "Fig. 4 ‣ 4.1 Experimental setup ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"), we visualize the three 3D LUTs learned without regularization, with only smooth regularization ($\lambda\_{s}$=0.0001, $\lambda\_{m}$=0), with only monotonicity regularization ($\lambda\_{s}$=0, $\lambda\_{m}$=10) and with both smooth and monotonicity regularization ($\lambda\_{s}$=0.0001, $\lambda\_{m}$=10). The corresponding enhancement results by those 3D LUTs on one typical scene are shown in Fig. [5](#S4.F5 "Fig. 5 ‣ 4.1 Experimental setup ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"). As can be seen, the 3D LUTs learned without regularization (Fig. [4](#S4.F4 "Fig. 4 ‣ 4.1 Experimental setup ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time")(a)) have very irregular surface, which means that the output colors of these 3D LUTs may significantly change in some local areas. As a result, some visible banding artifacts appear in the transitional sky area in Fig. [5](#S4.F5 "Fig. 5 ‣ 4.1 Experimental setup ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time")(a). Employing only the smooth regularization results in locally smoother, however still irregular, 3D LUTs because some parts of the color space are not activated by the training data. Employing only the monotonicity regularization leads to globally more regular 3D LUTs and alleviates much the banding artifacts; however, some local areas are not smooth enough. Using both the regularization terms lead to smoother and much more regular 3D LUTs, which effectively suppresses the banding artifacts, as shown in Fig. [5](#S4.F5 "Fig. 5 ‣ 4.1 Experimental setup ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time")(d).

Based on the above quantitative and qualitative results, we choose $\lambda\_{s}$=0.0001 and $\lambda\_{m}$=10 in our following experiments, which deliver a good trade-off between enhancement performance and model stability.

Image-adaptive property. As we described in Section [3.2](#S3.SS2 "3.2 Learning image-adaptive 3D LUTs ‣ 3 Methodology ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"), our method is able to generate an adaptive 3D LUT (by fusing adaptively the three basis LUTs) to the input image, and uses it to enhance the given image. To better study this image-adaptive enhancement property, in Fig. [6](#S4.F6 "Fig. 6 ‣ 4.1 Experimental setup ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time") we visualize the image-adaptive 3D LUTs for three different images and show their corresponding enhancement results. In order to more clearly see the difference on the adaptive LUTs, we only visualize five slices (i.e., $\{1,9,17,25,33\}$) of the whole 3D LUT (33 slices in total). As a reference, we also show the enhancement results obtained by learning one fixed 3D LUT (without CNN) using the same training data on the right column. As can be seen, the adaptive 3D LUT varies with the different image content to better enhance their brightness, color and tone. In contrast, the fixed 3D LUT enhances different images in the same manner without considering their different content, resulting in less satisfactory brightness, hue and saturation.

### 4.3 Experiment on photo retouching

![Refer to caption](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_009.png)

Fig. 7. Qualitative comparison of different paired learning methods for photo retouching on the FiveK dataset.

![Refer to caption](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_010.png)

Fig. 8. Qualitative comparison between HDRNet and our method for photo retouching on the FiveK dataset. Note that some sky areas enhanced by HDRNet are biased to purple.

This section compares our method with the latest deep enhancement methods for photo retouching on the FiveK dataset. We present the results under the pairwise learning and unpaired learning settings. Among previous methods, only the work in [[7](#bib.bib7)] considers both paired and unpaired learning. We thus use the same split as in [[7](#bib.bib7)] in our experiments for fair comparison. Specifically, in pairwise learning, 4,500 image pairs are used for training and the remaining 500 image pairs are used for testing; in unpaired learning, 2,250 images are used as the source data and 2,250 retouched images (from other source images with different content) are used as the target data. The remaining 500 images are used for testing. For all competing methods, we used the source code released by the authors and retrained their models using the same data split and format. We trained each model until it is converged and report their best results on the testing set.

Learning with paired data. Under the pairwise learning setting, we compare our method with the latest pairwise photo enhancement methods whose source codes are available: HDRNet [[2](#bib.bib2)], DPE [[7](#bib.bib7)], Dis-Rec [[8](#bib.bib8)] and UPE [[10](#bib.bib10)]. HDRNet learns pixel-wise transformation coefficients in the bilateral space, DPE learns pixel-to-pixel mapping using a U-Net architecture, Dis-Rec employs the reinforcement learning to perform iterative enhancement and UPE estimates pixel-wise illumination using the same architecture of HDRNet.

As mentioned in Section [4.1](#S4.SS1 "4.1 Experimental setup ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"), we train and evaluate each method on two resolutions: 480p and the image original resolution (with about 12 megapixels). We randomly cropped $256\times 256$ and $1024\times 1024$ patches on 480p and original resolution, respectively, to train the competing models. The PSNR, SSIM and $\bigtriangleup E^{\*}$ indexes are reported in Table [3](#S4.T3 "TABLE 3 ‣ 4.3 Experiment on photo retouching ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"). The results of DPE on original resolution are unavailable because the DPE method is too memory demanding to implement using our Titan RTX GPU with 24 GB memory on this resolution. As can been seen from Table [3](#S4.T3 "TABLE 3 ‣ 4.3 Experiment on photo retouching ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"), our method significantly outperforms all the competing methods on both resolutions in terms of all the three metrics. Specifically, our method has an advantage of $\geq$0.9 dB in PSNR than the second best method HDRNet [[2](#bib.bib2)] on 480p. The advantage becomes higher (1.1dB) when working on the original image resolution, indicating the robustness of using 3D LUT to process high-resolution photos. DPE can also obtain reasonable performance on the 480p resolution. However, the heavy computational cost of U-Net architecture severely constrains its application on processing high-resolution images. Both Dis-Rec and UPE obtain less satisfactory performance, probably because of the unstability of reinforcement learning and inaccurate illumination estimation, respectively.

Fig. [7](#S4.F7 "Fig. 7 ‣ 4.3 Experiment on photo retouching ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time") presents qualitative comparisons of different paired learning methods. One can have the following observations. UPE [[7](#bib.bib7)] only moderately enhances the input image, generating outputs with insufficient saturation and contrast. Dis-Rec [[8](#bib.bib8)] is not robust enough to handle different scenes, resulting in over-exposed areas or unnatural color cast. DPE [[7](#bib.bib7)] may generate halo artifacts or unnatural color cast. Both HDRNet [[2](#bib.bib2)] and our method are able to more robustly enhance images in different scenes. A more detailed comparison between HDRNet and our method on an image is shown in Fig. [8](#S4.F8 "Fig. 8 ‣ 4.3 Experiment on photo retouching ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"). It can be seen that some sky areas enhanced by HDRNet are biased to purple. One possible reason is that the HDRNet model overfits the training data where most sky content are either blue or red. As a consequence, the HDRNet enhances more on the R and B channels than the G channel in the sky area, resulting in purple (R and B are significantly larger than G) color cast. In contrast, our model does not overfit the training data, having better generalization performance than HDRNet. This owes to the compact model design of our method as well as the smooth and monotonicity regularizations in model training.

TABLE 3
  
Quantitative comparison of photo retouching results under the pairwise training setting on FiveK dataset. “N.A.” means that the result is not available.

|  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- |
| Method | FiveK (480p) | | | FiveK (original) | | |
| PSNR | SSIM | $\bigtriangleup E^{\*}$ | PSNR | SSIM | $\bigtriangleup E^{\*}$ |
| UPE [[10](#bib.bib10)] | 21.88 | 0.853 | 10.80 | 21.65 | 0.859 | 11.09 |
| Dis-Rec [[8](#bib.bib8)] | 21.98 | 0.856 | 10.42 | 21.81 | 0.862 | 10.60 |
| DPE [[7](#bib.bib7)] | 23.75 | 0.908 | 9.34 | N.A. | N.A. | N.A. |
| HDRNet [[2](#bib.bib2)] | 24.32 | 0.912 | 8.49 | 24.03 | 0.919 | 8.68 |
| Ours | 25.21 | 0.922 | 7.61 | 25.10 | 0.930 | 7.72 |

TABLE 4
  
Quantitative comparison of photo retouching results under the unpaired training setting on the FiveK dataset. “N.A.” means that the result is not available.

|  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- |
| Method | FiveK (480p) | | | FiveK (original) | | |
| PSNR | SSIM | $\bigtriangleup E^{\*}$ | PSNR | SSIM | $\bigtriangleup E^{\*}$ |
| Camera Raw | 21.61 | 0.854 | 11.83 | 21.55 | 0.861 | 11.98 |
| Pix2Pix [[49](#bib.bib49)] | 19.21 | 0.814 | 14.76 | N.A. | N.A. | N.A. |
| CycGAN [[50](#bib.bib50)] | 20.98 | 0.831 | 13.28 | N.A. | N.A. | N.A. |
| White-Box [[9](#bib.bib9)] | 21.32 | 0.864 | 12.65 | 21.17 | 0.875 | 12.81 |
| DPE [[7](#bib.bib7)] | 21.99 | 0.875 | 11.40 | N.A. | N.A. | N.A. |
| UIE [[11](#bib.bib11)] | 22.11 | 0.879 | 11.21 | 22.03 | 0.882 | 11.46 |
| Ours | 22.86 | 0.887 | 10.28 | 22.78 | 0.898 | 10.42 |

![Refer to caption](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_011.png)

Fig. 9. Qualitative comparison of different unpaired learning methods for photo retouching on the FiveK dataset.

Learning with unpaired data. Under the unpaired learning setting, we compare our method with Pix2Pix [[49](#bib.bib49)], CycleGAN [[50](#bib.bib50)], DPE [[7](#bib.bib7)], White-Box [[9](#bib.bib9)] and UIE [[11](#bib.bib11)]. Pix2Pix and CycleGAN are two representative image-to-image translation methods, DPE learns pixel-to-pixel transformation with a U-Net architecture carefully tuned for photo enhancement, both White-Box and UIE learn to enhance input images using a set of basic operations in an iterative manner. We also report the results obtained by the automatic adjustment of Camera Raw in Photoshop as a reference. All models are retrained and evaluated using the same training and testing splits. All parameters (e.g., CNN model, 3D LUTs, regularization terms) of our method were kept the same as those in paired learning.

The quantitative results of all competing methods are reported in Table [4](#S4.T4 "TABLE 4 ‣ 4.3 Experiment on photo retouching ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"). Note that the results of Pix2Pix, CycleGAN and DPE on the original resolution are unavailable because of the out of memory problem. Again, our method achieves much better PSNR, SSIM and $\bigtriangleup E^{\*}$ indices on both resolutions than the other methods. Specifically, our model outperforms the second best one UIE by 0.75 dB, 0.016 and 1.04 on PSNR, SSIM and $\bigtriangleup E^{\*}$, respectively. An interesting observation is that on these objective metrics, most of the unpaired enhancement methods, except ours, do not have obvious advantage over the automatic adjustment of Camera Raw which does not leverage any training data of FiveK dataset. The main reason is that most unpaired methods are not stable enough, resulting in low indices on some failure cases. Fig. [9](#S4.F9 "Fig. 9 ‣ 4.3 Experiment on photo retouching ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time") presents the visual comparisons of competing methods on two typical scenes. One can see that the Pix2Pix [[49](#bib.bib49)] only slightly enhances the input image. The CycleGAN [[50](#bib.bib50)], White-Box [[9](#bib.bib9)], DPE [[10](#bib.bib10)] and UIE [[11](#bib.bib11)] are not stable in different scenes. They may result in over- or under-enhanced images, produce unnatural color or distorted image content. In contrast, our method can stably and properly enhance images under different scenes.

### 4.4 Experiment on imaging pipeline enhancement

TABLE 5
  
Quantitative comparison of different pairwise learning methods for imaging pipeline enhancement on the FiveK and HDR+ datasets.

|  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- |
| Method | FiveK (480p) | | | HDR+ (480p) | | |
| PSNR | SSIM | $\bigtriangleup E^{\*}$ | PSNR | SSIM | $\bigtriangleup E^{\*}$ |
| UPE [[10](#bib.bib10)] | 21.56 | 0.837 | 12.29 | 21.21 | 0.816 | 13.05 |
| DPE [[7](#bib.bib7)] | 22.93 | 0.894 | 11.09 | 22.56 | 0.872 | 10.45 |
| HDRNet [[2](#bib.bib2)] | 24.14 | 0.913 | 8.65 | 23.04 | 0.879 | 8.97 |
| Ours | 25.06 | 0.920 | 7.63 | 23.54 | 0.885 | 7.93 |

TABLE 6
  
Quantitative comparison of different unpaired learning methods for imaging pipeline enhancement on the FiveK and HDR+ datasets.

|  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- |
| Method | FiveK (480p) | | | HDR+ (480p) | | |
| PSNR | SSIM | $\bigtriangleup E^{\*}$ | PSNR | SSIM | $\bigtriangleup E^{\*}$ |
| Camera Raw | 21.61 | 0.854 | 11.83 | 19.86 | 0.791 | 14.98 |
| Pix2Pix [[49](#bib.bib49)] | 14.91 | 0.678 | 27.26 | 13.77 | 0.593 | 30.94 |
| CycGAN [[50](#bib.bib50)] | 17.01 | 0.729 | 23.64 | 15.61 | 0.647 | 28.15 |
| White-Box [[9](#bib.bib9)] | 17.62 | 0.752 | 20.47 | 16.47 | 0.689 | 26.12 |
| DPE [[7](#bib.bib7)] | 17.68 | 0.764 | 20.13 | 16.56 | 0.698 | 25.56 |
| UIE [[11](#bib.bib11)] | 17.83 | 0.772 | 19.74 | 16.72 | 0.706 | 25.02 |
| Ours | 21.60 | 0.852 | 11.95 | 18.98 | 0.767 | 16.21 |

![Refer to caption](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_012.png)

Fig. 10. Qualitative comparison of different paired learning methods for imaging pipeline enhancement on the FiveK and HDR+ datasets.

In this section we compare our method with the latest deep enhancement methods for color/tone enhancement in camera imaging pipeline. In this case, the input images are 16-bit uncompressed images in the CIE XYZ color space. For pairwise learning, all the settings are the same as those used in the photo retouching task. For unpaired learning, we change $\lambda\_{1}$ in Eq. [8](#S3.E8 "In 3.3 Learning criteria ‣ 3 Methodology ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time") to 10 for all competing methods (using a GAN loss) to relax the content preservation constraint since the input images are very different from the target images in this set of experiments (e.g., different dynamic range, different color space, uncompressed vs. compressed). All competing models are retrained on this task.

We conduct experiments on the FiveK and HDR+ datasets. On the FiveK dataset, data splits are kept the same as those in photo retorching task. Since most scenes in the HDR+ dataset are not aligned between the intermediate frame and the groundtruth, we conduct experiments using the well aligned Nexus 6p subset, among which 675 scenes are used for training and 250 scenes are used for testing in pairwise setting. In the unpaired setting, we randomly divide the 675 scenes into a source domain and a target domain without overlapped content. Intermediate frame from the source domain and groundtruth from the target domain are used to train unpaired models. To compare with as many methods as possible, images are resized to 480p resolution.

Learning with paired data. We compare our model with HDRNet [[2](#bib.bib2)], DPE [[7](#bib.bib7)], and UPE [[10](#bib.bib10)] under the pairwise learning setting. The Dis-Rec [[8](#bib.bib8)] is not included in this comparison since it is difficult to modify its source code to process 16-bit input images in CIE XYZ color space. The results on the FiveK and HDR+ datasets are reported in Table [5](#S4.T5 "TABLE 5 ‣ 4.4 Experiment on imaging pipeline enhancement ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"). On the FiveK dataset, the performance on all the three metrics decreases slightly compared to the photo retouching task since imaging pipeline enhancement is more challenging. Nonetheless, our method again has clear advantage over all competing methods on both datasets. For all methods, the performance on the HDR+ dataset is much lower than on the FiveK dataset owning to two major reasons. First, the number of training image pairs is much less on the HDR+ dataset. Second, some images captured by mobile cameras in low-light environment contain heavy noise while all the enhancement methods do not have denoising function.

In Fig. [10](#S4.F10 "Fig. 10 ‣ 4.4 Experiment on imaging pipeline enhancement ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"), we show the visual results obtained by different methods on two scenes. Similar conclusion can be drawn as in the photo retouching task: both our method and the HDRNet can stably enhance different inputs while the HDRNet may result in over-saturated color cast (see the greensward) because of its over-fitting. The enhancement results of our model are more nature and closer to the targets. In contrast, both UPE and DPE are not stable and may dramatically change the color.

Learning with unpaired data. The results of learning with unpaired data on the FiveK and HDR+ datasets are reported in Table [6](#S4.T6 "TABLE 6 ‣ 4.4 Experiment on imaging pipeline enhancement ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"). One can see that all the competing methods obtain worse performance than the results obtained by the automatic mode of Camera Raw in this set of experiments, which may be caused by the following reason. This unpaired learning task of imaging pipeline enhancement is too challenging due to the significant differences in dynamic range and color space between input and target data. The content preservation constraint in the GAN loss (refer to Eq. [8](#S3.E8 "In 3.3 Learning criteria ‣ 3 Methodology ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time")) can hardly hold in such case. However, relaxing the content preservation constraint will enlarge much the transformation space and hurt the stability of the GAN loss. Consequently, most of the competing methods using very deep neural networks and/or complicated reinforcement learning strategy fail to learn a stable transformation. In contrast, with effective regularization terms, our model learns compact 3D LUTs and a small CNN, which still achieves reasonable performance on the FiveK dataset (almost the same as camera raw), outperforming the competing methods by a large margin ($>$ 4 dB). This further validates the stability and generalization capability of our method. The performance of all methods drops much on the HDR+ dataset because of the insufficient training data.

### 4.5 User study

![Refer to caption](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_013.png)

(a)

(b)

(c)

Fig. 11. (a) Interface of the user study tool; (b) voting statistics of paired learning methods; and (c) voting statistics of unpaired learning methods.

We also conduct two sets of user studies to evaluate more comprehensively the subjective perception of enhancement results obtained by different models on the paired and unpaired photo retouching tasks. To enable these studies, we developed a user study tool whose interface is shown in Fig.[11](#S4.F11 "Fig. 11 ‣ 4.5 User study ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time")(a). This tool supports comparison of at most 9 images (i.e., a testing image and the output images of at most 8 methods) at each time. We randomly selected 100 images from the 500 testing images of FiveK dataset and invited 20 human subjects (including postgraduate students and undergraduate students, 11 males and 9 females) to participate in our user study. For each testing image, the enhancement results obtained by different models are presented in random order and the participants are asked to select the best (visually appealing and natural) one among all competitors.
We summarize the voting results of all participants and plot the normalized voting ratios on paired and unpaired photo retouching in Figs. [11](#S4.F11 "Fig. 11 ‣ 4.5 User study ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time")(b) and (c), respectively.

![Refer to caption](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_014.png)

Fig. 12. Enhancement results on an input scene with very high dynamic range. Our 3D LUT model effectively enhances the global color and tone, while the local contrast in the shadow area can be further improved by combining some local tone mapping operator with our model.

![Refer to caption](figures/01_ImageAdaptive3DLUT_Zeng2020/ar5iv/web_015.png)

Fig. 13. Enhancement results generated by our 3D LUT model and Google’s image processing pipeline on a noisy input (with 16-bit dynamic range) from the HDR+ dataset. Although our model properly enhances the dark area, the noise is also amplified after the enhancement. Please zoom in to see the details.

Under the pairwise setting, one can see that the subjective results in Fig. [11](#S4.F11 "Fig. 11 ‣ 4.5 User study ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time")(b) are basically consistent with the quantitative results in Table [3](#S4.T3 "TABLE 3 ‣ 4.3 Experiment on photo retouching ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"). Our method obtains the highest ratio of $30.5\%$, followed by HDRNet with $26.6\%$ and DPE with $22.1\%$. UPE and Dis-Rec receive relatively lower voting ratio (about $10\%$). Considering that the human’s preference on the color and tone of photos are highly subjective and models trained with paired datasets are relatively stable in most cases, an advantage of about $4\%$ is a noticeable improvement under the paired learning setting.
Our model has more significant advantage over the competing methods in the unpaired learning setting as shown in Fig. [11](#S4.F11 "Fig. 11 ‣ 4.5 User study ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time")(c). Specifically, our model receives $30.4\%$ votes which is much higher than the $19.6\%$ votes obtained by the second best method UIE. Such an advantage mainly owns to the high stability of our model under the unpaired learning setting while most of the other methods generate noticeable artifacts or unnatural color cast.

### 4.6 Running speed

Apart from the superior enhancement quality to state-of-the-art photo enhancement models, another important advantage of our method lies in its high efficiency. In this section we evaluate the running speed of competing methods. The test images are resized to three standard resolutions: 1920$\times$1080, 3840$\times$2160 and 6000$\times$4000. All models are tested on the same image set for 100 times using one Titan RTX GPU with 24 GB memory. The average running time of all methods measured by milliseconds (ms) are reported in Table [7](#S4.T7 "TABLE 7 ‣ 4.6 Running speed ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"). As can be seen, the speed of our method is at least two-orders faster than all competing methods when testing on the same GPU device and the speed advantage of our method consistently increases with the increase of image resolution. In particular, our model spends less than 2 ms in processing an image with 4K resolution, which satisfies the real-time requirement of practical applications. It is worth mentioning that HDRNet can be significantly accelerated with customized OpenGL shaders.

The high efficiency of our method mainly comes from the facts that the computational cost of the CNN weight predictor is fixed in our model and its memory cost is much lower than all competing methods. Although the CNN models in HDRNet, White-Box, Dis-Rec and UIE also have fixed input size, the HDRNet consumes intermediate computation and memory cost to calculate pixel-wise transformation coefficients on the high-resolution input image, and White-Box, Dis-Rec and UIE need many iterations to generate the enhanced image. In contrast, our model directly maps input RGB values to output RGB values in one single forward step, and the transformation via 3D LUTs can be highly parallel using GPU.

TABLE 7
  
Running time (in milliseconds) comparison between our model and state-of-the-art deep enhancement models at different resolutions. All models are tested using one Titan RTX GPU. “N.A.” means that the result is not available.

|  |  |  |  |
| --- | --- | --- | --- |
| Resolution | 1920$\times$1080 | 3840$\times$2160 | 6000$\times$4000 |
| Pix2Pix [[49](#bib.bib49)] | 1.2e2 | N.A. | N.A. |
| CycGAN [[50](#bib.bib50)] | 5.6e2 | N.A. | N.A. |
| DPE [[7](#bib.bib7)] | 8.6e1 | N.A. | N.A. |
| White-Box [[9](#bib.bib9)] | 5.0e3 | 9.1e3 | 2.0e4 |
| Dis-Rec [[8](#bib.bib8)] | 2.5e4 | 1.1e5 | 3.3e5 |
| UIE [[11](#bib.bib11)] | 1.0e4 | 2.0e4 | 3.3e4 |
| HDRNet [[2](#bib.bib2)] | 4.5e1 | 2.1e2 | 5.9e2 |
| UPE [[10](#bib.bib10)] | 4.5e1 | 2.1e2 | 5.9e2 |
| Ours | 0.64 | 1.66 | 3.76 |

### 4.7 Limitation and discussion

Although our model can achieve stable and efficient photo enhancement across a variety of scenes, it has two limitations inherited from 3D LUT. First, our 3D LUT can adapt to different images based on their content; however, once the 3D LUT is determined for an input image, it is the same for different local areas within the image. Consequently, 3D LUT may produce less satisfactory results in some areas requiring local enhancement. Fig. [12](#S4.F12 "Fig. 12 ‣ 4.5 User study ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time") shows such an example, where the scene of input image has very high dynamic range. As can be seen, although our model properly enhances the global color and tone of the input image, the local contrast in the shadow area is not sufficiently enhanced.

One possible solution to address this limitation is to combine some local contrast enhancement method, such as the local tone mapping algorithm [[51](#bib.bib51)], with our 3D LUT. Here we give one example by replacing the bilateral filter used in [[51](#bib.bib51)] with the guided filter in [[52](#bib.bib52)] for its better performance on edge preserving. We first apply local tone mapping to the input image and then apply the proposed 3D LUT to the tone mapped output. As can be seen from Fig. [12](#S4.F12 "Fig. 12 ‣ 4.5 User study ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"), combining local tone mapping with our 3D LUT achieves good visual quality on both global and local enhancement in this challenging case. However, it should be noted that the local tone mapping method is still time consuming for high resolution images, and how to efficiently embed local enhancement operations into 3D LUT will be our future work.

Second, as a compact and highly efficient operator, 3D LUT transforms each input RGB value independently, which however limits its capability on detail enhancement. One challenging example is shown in Fig. [13](#S4.F13 "Fig. 13 ‣ 4.5 User study ‣ 4 Experiments ‣ Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"), where the input image was taken at nighttime with heavy noise. Compared to the result generated by Google’s image processing pipeline [[45](#bib.bib45)], where there are some denoising operations, our 3D LUT model effectively enhances the dark areas but also amplifies the noise in these areas. In practice, one possible solution to address this limitation is to combine 3D LUT transformation with some denoising module as commonly done in camera imaging pipeline [[1](#bib.bib1), [45](#bib.bib45)]. We also leave this for our future work.

## 5 Conclusion

We proposed an effective and efficient learning method for image-adaptive photo enhancement. Several basis 3D LUTs were learned in couple with a lightweight CNN weight predictor so that for each input image, an adaptive 3D LUT could be generated by fusing the basis 3D LUTs according to the image content. Smooth and monotonicity regularization terms were introduced into the learning process to make our model stable and robust to various scenes. We evaluated the proposed method on two photo enhancement applications, photo retouching and imaging pipeline enhancement, under both the pairwise learning and unpaired learning settings. The results demonstrated that our model consistently outperforms state-of-the-art deep image enhancement methods in terms of both quantitative and qualitative comparisons. Particularly, our model is more than 100 times faster than previous ones on processing images with 4K or higher resolutions, and it consumes much lower memory. It provides a promising solution to practical, especially high-resolution, photo enhancement applications.

## References

* [1]

  H. C. Karaimer and M. S. Brown, “A software platform for manipulating the
  camera imaging pipeline,” in *European Conference on Computer
  Vision*. Springer, 2016, pp. 429–444.
* [2]

  M. Gharbi, J. Chen, J. T. Barron, S. W. Hasinoff, and F. Durand, “Deep
  bilateral learning for real-time image enhancement,” *ACM Transactions
  on Graphics (TOG)*, vol. 36, no. 4, p. 118, 2017.
* [3]

  V. Bychkovsky, S. Paris, E. Chan, and F. Durand, “Learning photographic global
  tonal adjustment with a database of input/output image pairs,” in
  *Proceedings of the IEEE Conference on Computer Vision and Pattern
  Recognition*, 2011, pp. 97–104.
* [4]

  J. Yan, S. Lin, S. Bing Kang, and X. Tang, “A learning-to-rank approach for
  image color enhancement,” in *Proceedings of the IEEE Conference on
  Computer Vision and Pattern Recognition*, 2014, pp. 2987–2994.
* [5]

  Y. LeCun, Y. Bengio, and G. Hinton, “Deep learning,” *nature*, vol. 521,
  no. 7553, pp. 436–444, 2015.
* [6]

  Z. Yan, H. Zhang, B. Wang, S. Paris, and Y. Yu, “Automatic photo adjustment
  using deep neural networks,” *ACM Transactions on Graphics (TOG)*,
  vol. 35, no. 2, p. 11, 2016.
* [7]

  Y.-S. Chen, Y.-C. Wang, M.-H. Kao, and Y.-Y. Chuang, “Deep photo enhancer:
  Unpaired learning for image enhancement from photographs with gans,” in
  *Proceedings of the IEEE Conference on Computer Vision and Pattern
  Recognition*, 2018, pp. 6306–6314.
* [8]

  J. Park, J.-Y. Lee, D. Yoo, and I. So Kweon, “Distort-and-recover: Color
  enhancement using deep reinforcement learning,” in *Proceedings of the
  IEEE Conference on Computer Vision and Pattern Recognition*, 2018, pp.
  5928–5936.
* [9]

  Y. Hu, H. He, C. Xu, B. Wang, and S. Lin, “Exposure: A white-box photo
  post-processing framework,” *ACM Transactions on Graphics (TOG)*,
  vol. 37, no. 2, p. 26, 2018.
* [10]

  R. Wang, Q. Zhang, C.-W. Fu, X. Shen, W.-S. Zheng, and J. Jia, “Underexposed
  photo enhancement using deep illumination estimation,” in *Proceedings
  of the IEEE Conference on Computer Vision and Pattern Recognition*, 2019, pp.
  6849–6857.
* [11]

  S. Kosugi and T. Yamasaki, “Unpaired image enhancement featuring
  reinforcement-learning-controlled image editing software,” in *AAAI*,
  2020, pp. 11 296–11 303.
* [12]

  J. Selan, “Using lookup tables to accelerate color transformations,”
  <https://developer.nvidia.com/gpugems/GPUGems2/gpugems2_chapter24.html>.
* [13]

  Y. Takahashi, Y. Fujii, K. Kawazu, S. Isoguchi, K. Yamaguchi, and K. Nagaishi,
  “Photographic film reproducing apparatus using object brightness and
  exposure correction amount to develop photographed images,” May 5 1998, uS
  Patent 5,748,287.
* [14]

  L. Yuan and J. Sun, “Automatic exposure correction of consumer photographs,”
  in *European Conference on Computer Vision*. Springer, 2012, pp. 771–785.
* [15]

  G. D. Finlayson and E. Trezzi, “Shades of gray and colour constancy,” in
  *Color and Imaging Conference*, vol. 2004, no. 1. Society for Imaging Science and Technology, 2004, pp.
  37–41.
* [16]

  A. Gijsenij, T. Gevers, and J. Van De Weijer, “Computational color constancy:
  Survey and experiments,” *IEEE Transactions on Image Processing*,
  vol. 20, no. 9, pp. 2475–2489, 2011.
* [17]

  Y.-T. Kim, “Contrast enhancement using brightness preserving bi-histogram
  equalization,” *IEEE Transactions on Consumer Electronics*, vol. 43,
  no. 1, pp. 1–8, 1997.
* [18]

  J. Cai, S. Gu, and L. Zhang, “Learning a deep single image contrast enhancer
  from multi-exposure images,” *IEEE Transactions on Image Processing*,
  vol. 27, no. 4, pp. 2049–2062, 2018.
* [19]

  J. Mukherjee and S. K. Mitra, “Enhancement of color images by scaling the dct
  coefficients,” *IEEE Transactions on Image Processing*, vol. 17,
  no. 10, pp. 1783–1794, 2008.
* [20]

  S. J. Kim, H. T. Lin, Z. Lu, S. Süsstrunk, S. Lin, and M. S. Brown, “A new
  in-camera imaging model for color computer vision and its application,”
  *IEEE Transactions on Pattern Analysis and Machine Intelligence*,
  vol. 34, no. 12, pp. 2289–2302, 2012.
* [21]

  R. Mantiuk, S. Daly, and L. Kerofsky, “Display adaptive tone mapping,” in
  *ACM Transactions on graphics (TOG)*, vol. 27, no. 3. ACM, 2008, p. 68.
* [22]

  S. H. Lim, D. A. Silverstein, G. Cote, S. D. Hordley, G. Finlayson, W. Ku, and
  J. P. Bratt, “Systems and methods for local tone mapping,” Aug. 11 2015, uS
  Patent 9,105,078.
* [23]

  S. Nam and S. Joo Kim, “Modelling the scene dependent imaging in cameras with
  a deep neural network,” in *Proceedings of the IEEE International
  Conference on Computer Vision*, 2017, pp. 1717–1725.
* [24]

  E. Schwartz, R. Giryes, and A. M. Bronstein, “Deepisp: Toward learning an
  end-to-end image processing pipeline,” *IEEE Transactions on Image
  Processing*, vol. 28, no. 2, pp. 912–923, 2018.
* [25]

  Z. Liang, J. Cai, Z. Cao, and L. Zhang, “CameraNet: A two-stage framework
  for effective camera isp learning,” *arXiv preprint arXiv:1908.01481*,
  2019.
* [26]

  E. Reinhard, M. Adhikhmin, B. Gooch, and P. Shirley, “Color transfer between
  images,” *IEEE Computer graphics and applications*, vol. 21, no. 5, pp.
  34–41, 2001.
* [27]

  S. B. Kang, A. Kapoor, and D. Lischinski, “Personalization of image
  enhancement,” in *Proceedings of the IEEE Conference on Computer Vision
  and Pattern Recognition*, 2010, pp. 1799–1806.
* [28]

  S. J. Hwang, A. Kapoor, and S. B. Kang, “Context-based automatic local image
  enhancement,” in *European Conference on Computer Vision*. Springer, 2012, pp. 569–582.
* [29]

  Y. Liu, M. Cohen, M. Uyttendaele, and S. Rusinkiewicz, “Autostyle: Automatic
  style transfer from image collections to users’ images,” in *Computer
  Graphics Forum*, vol. 33, no. 4. Wiley
  Online Library, 2014, pp. 21–31.
* [30]

  J.-Y. Lee, K. Sunkavalli, Z. Lin, X. Shen, and I. So Kweon, “Automatic
  content-aware color and tone stylization,” in *Proceedings of the IEEE
  Conference on Computer Vision and Pattern Recognition*, 2016, pp. 2470–2478.
* [31]

  L. A. Gatys, A. S. Ecker, and M. Bethge, “Image style transfer using
  convolutional neural networks,” in *Proceedings of the IEEE Conference
  on Computer Vision and Pattern Recognition*, 2016, pp. 2414–2423.
* [32]

  F. Luan, S. Paris, E. Shechtman, and K. Bala, “Deep photo style transfer,” in
  *Proceedings of the IEEE Conference on Computer Vision and Pattern
  Recognition*, 2017, pp. 4990–4998.
* [33]

  X. Huang and S. Belongie, “Arbitrary style transfer in real-time with adaptive
  instance normalization,” in *Proceedings of the IEEE International
  Conference on Computer Vision*, 2017, pp. 1501–1510.
* [34]

  Y. Deng, C. C. Loy, and X. Tang, “Aesthetic-driven image enhancement by
  adversarial learning,” in *ACM Multimedia Conference on Multimedia
  Conference*, 2018, pp. 870–878.
* [35]

  B. Xu, N. Wang, T. Chen, and M. Li, “Empirical evaluation of rectified
  activations in convolutional network,” *arXiv preprint
  arXiv:1505.00853*, 2015.
* [36]

  D. Ulyanov, A. Vedaldi, and V. Lempitsky, “Instance normalization: The missing
  ingredient for fast stylization,” *arXiv preprint arXiv:1607.08022*,
  2016.
* [37]

  I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair,
  A. Courville, and Y. Bengio, “Generative adversarial nets,” in
  *Advances in neural information processing systems*, 2014, pp.
  2672–2680.
* [38]

  I. Gulrajani, F. Ahmed, M. Arjovsky, V. Dumoulin, and A. C. Courville,
  “Improved training of wasserstein gans,” in *Advances in neural
  information processing systems*, 2017, pp. 5767–5777.
* [39]

  A. Krizhevsky, I. Sutskever, and G. E. Hinton, “Imagenet classification with
  deep convolutional neural networks,” in *Advances in neural information
  processing systems*, 2012, pp. 1097–1105.
* [40]

  J. Kingma, DiederikPandBa, “Adam:a method for stochastic optimization,” in
  *International Conference on Learning Representations*, 2015, pp. 1–15.
* [41]

  Wikipedia contributors, “Colour banding — Wikipedia, the free
  encyclopedia,”
  <https://en.wikipedia.org/w/index.php?title=Colour_banding&oldid=879383829>,
  2019, [Online; accessed 5-September-2019].
* [42]

  L. I. Rudin, S. Osher, and E. Fatemi, “Nonlinear total variation based noise
  removal algorithms,” *Physica D: nonlinear phenomena*, vol. 60, no.
  1-4, pp. 259–268, 1992.
* [43]

  A. Paszke, S. Gross, S. Chintala, G. Chanan, E. Yang, Z. DeVito, Z. Lin,
  A. Desmaison, L. Antiga, and A. Lerer, “Automatic differentiation in
  PyTorch,” in *NIPS Autodiff Workshop*, 2017.
* [44]

  X. Glorot and Y. Bengio, “Understanding the difficulty of training deep
  feedforward neural networks,” in *Proceedings of the 13th International
  Conference on Artificial Intelligence and Statistics*, 2010, pp. 249–256.
* [45]

  S. W. Hasinoff, D. Sharlet, R. Geiss, A. Adams, J. T. Barron, F. Kainz,
  J. Chen, and M. Levoy, “Burst photography for high dynamic range and
  low-light imaging on mobile cameras,” *ACM Transactions on Graphics
  (TOG)*, vol. 35, no. 6, pp. 1–12, 2016.
* [46]

  Wikipedia contributors, “CIE 1931 color space — Wikipedia, the free
  encyclopedia,”
  <https://en.wikipedia.org/w/index.php?title=CIE_1931_color_space&oldid=907349485>,
  2019, [Online; accessed 19-August-2019].
* [47]

  Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli *et al.*, “Image
  quality assessment: from error visibility to structural similarity,”
  *IEEE Transactions on Image Processing*, vol. 13, no. 4, pp. 600–612,
  2004.
* [48]

  W. G. Backhaus, R. Kliegl, and J. S. Werner, *Color vision: Perspectives
  from different disciplines*. Walter de
  Gruyter, 2011.
* [49]

  P. Isola, J.-Y. Zhu, T. Zhou, and A. A. Efros, “Image-to-image translation
  with conditional adversarial networks,” in *Proceedings of the IEEE
  Conference on Computer Vision and Pattern Recognition*, 2017, pp. 1125–1134.
* [50]

  J.-Y. Zhu, T. Park, P. Isola, and A. A. Efros, “Unpaired image-to-image
  translation using cycle-consistent adversarial networks,” in
  *Proceedings of the IEEE International Conference on Computer Vision*,
  2017, pp. 2223–2232.
* [51]

  F. Durand and J. Dorsey, “Fast bilateral filtering for the display of
  high-dynamic-range images,” in *Proceedings of the 29th annual
  conference on Computer graphics and interactive techniques*, 2002, pp.
  257–266.
* [52]

  K. He, J. Sun, and X. Tang, “Guided image filtering,” *IEEE Transactions
  on Pattern Analysis and Machine Intelligence*, vol. 35, no. 6, pp.
  1397–1409, 2012.

|  |  |
| --- | --- |
| [Uncaptioned image] | Hui Zeng is currently a Ph.D candidate in the Department of Computing, The Hong Kong Polytechnic University. He received his B.Sc. and M.Sc. degrees from the Faculty of Electronic Information and Electrical Engineering, Dalian University of Technology, in 2014 and 2016, respectively. His research interests include image processing and computer vision. |

|  |  |
| --- | --- |
| [Uncaptioned image] | Jianrui Cai is currently a Ph.D candidate in the Department of Computing, The Hong Kong Polytechnic University. He received his B.Sc. and M.Sc. degrees from the College of Computer Science and Electronic Engineering, Hunan University, China in 2012 and 2015, respectively. His research interests include image processing, computational photography and computer vision. |

|  |  |
| --- | --- |
| [Uncaptioned image] | Lida Li received the B.S. and M.Sc. degrees from the School of Software Engineering, Tongji University, Shanghai, China, in 2013 and 2016, respectively. He is now pursuing his Ph.D. degree at the Department of Computing, The Hong Kong Polytechnic University. His research interests are machine learning and face analysis. |

|  |  |
| --- | --- |
| [Uncaptioned image] | Zisheng Cao is currently with imaging group of DJI. He received his B.S. and M.S. degrees from Tsinghua University, in 2005 and 2007, respectively, and PhD degree from the University of Hong Kong, in 2014. His research interests include image signal processing and machine learning. Before joining in DJI, he was a research scientist in Philips. |

|  |  |
| --- | --- |
| [Uncaptioned image] | Lei Zhang (M’04, SM’14, F’18) received his B.Sc. degree in 1995 from Shenyang Institute of Aeronautical Engineering, Shenyang, P.R. China, and M.Sc. and Ph.D degrees in Control Theory and Engineering from Northwestern Polytechnical University, Xi’an, P.R. China, in 1998 and 2001, respectively. From 2001 to 2002, he was a research associate in the Department of Computing, The Hong Kong Polytechnic University. From January 2003 to January 2006 he worked as a Postdoctoral Fellow in the Department of Electrical and Computer Engineering, McMaster University, Canada. In 2006, he joined the Department of Computing, The Hong Kong Polytechnic University, as an Assistant Professor. Since July 2017, he has been a Chair Professor in the same department. His research interests include Computer Vision, Image and Video Analysis, Pattern Recognition, and Biometrics, etc. Prof. Zhang has published more than 200 papers in those areas. As of 2020, his publications have been cited more than 54,000 times in literature. Prof. Zhang is a Senior Associate Editor of IEEE Trans. on Image Processing, and is/was an Associate Editor of IEEE Trans. on Pattern Analysis and Machine Intelligence, SIAM Journal of Imaging Sciences, IEEE Trans. on CSVT, and Image and Vision Computing, etc. He is a “Clarivate Analytics Highly Cited Researcher” from 2015 to 2019. More information can be found in his homepage <http://www4.comp.polyu.edu.hk/~cslzhang/>. |