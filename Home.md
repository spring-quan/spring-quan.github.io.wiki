Welcome to the spring-quan.github.io wiki!

---
title: NLP中的文本表示与词向量
date: 2020-07-20 17:23:05
tags: [词向量, TextRank]
categories: nlp
---
文本表示是将文本中的字词进行数值化或向量化表示。文本表示是各种NLP任务的基础。
<!-- more -->
如何将一篇文本用数学语言来表示呢？下面对不同的文本表示方法做一个归纳：
- 离散式表示(Discrete Representation):
    1. [one-hot向量表示](#one-hot向量表示)。
    2. [TF-IDF](#TF-IDF)、[TextRank](#TextRank) ：关键词提取算法 会给文本中的每个词打一个重要性分数(important score)来判断词对文本的重要程度。可以用这些词的分数(scores)来表示整个文本。
    3. [PLSA、LDA](https://spring-quan.github.io/2020/07/21/LDA%E4%B8%BB%E9%A2%98%E6%A8%A1%E5%9E%8B/)： 主题模型会给文档计算两个概率分布，文档-主题矩阵 和 主题-词矩阵。可以用这两个概率矩阵来表示文本。
- 分布式表示(Distributed Representation):
    4. 语言模型的副产品：[NNLM](#NNLM)、[RNNLM](#RNNLM)
    5. 基于词向量的固定表征：word2vec、fastText、glove 
    6. 基于词向量的动态表征：elmo、GPT、bert

#### one-hot向量表示
先构建一个词汇表，词所在位置的值为1，其他值都是0。one-hot向量表示有两个缺点:
（1）维度灾难。one-hot向量表示的维度等于词汇表的大小，且向量过于稀疏而浪费内存。
（2）语义鸿沟。词汇表中任意两个词的one-hot向量表示都是正交的，不能通过余弦相似度方法来衡量两个词之间的相似性。

#### TF-IDF
TF-IDF计算一个词对与一篇文档的重要程度。如果一个词在一篇文档中出现的次数越多，那么这个词对这篇文档的重要性越大。$$TF词频 = \frac{一个词在文档中出现的次数}{这篇文档的总词数}$$另一方面，如果这个词出现在越多的文档中，说明这个词越常见，这个词包含的特征越少。$$IDF逆文档频率 = log({\frac{语料库中文档的数量}{包含这个词的文档数 + 1}})$$综合考虑这两个方面，将TF与IDF相乘作为这个词的tfidf值: $$TF-IDF = 词频TF \times 逆文档频率IDF$$
参考链接：[TF-IDF算法](https://spring-quan.github.io/2020/07/13/%E6%96%87%E6%9C%AC%E7%9B%B8%E4%BC%BC%E5%BA%A6%E7%9A%84%E8%AE%A1%E7%AE%97%E6%96%B9%E6%B3%95/#TF-IDF)

#### TextRank
TF-IDF算法从词的统计信息（词频、逆文档频率）出发，反映了一个词对一篇文档的重要程度。TFIDF并没有考虑到词与词之间的语义信息，而TextRank算法考虑到了词与词之间的语义关系，是一种基于图的关键词提取算法。另外，TFIDF需要一个语料库来计算词的逆文档频率，而TextRank算法脱离了语料库的背景，仅对单篇文档进行分析就可以提取关键词。
TextRank算法的核心思想是：通过词之间的相邻共现关系来构建网络，然后用[PageRank](https://en.wikipedia.org/wiki/PageRank)算法来计算每个节点(词)的rank值，排序rank值即可得到关键词。
##### PageRank算法
PageRank算法是Google创始人拉里$\cdot$佩奇和谢尔盖$\cdot$布林提出的一种网页排序的链接分析算法。基本思想有两条：
- 链接数量。一个网页有越多的入链，也就是被越多的其他网页所链接，那么这个网页的重要性越高。
- 链接质量。一个网页被一个越高权重的网页所链接，那么这个网页的重要性越高。

如果把网页看作是一个个节点，把网页之间的链接看作节点之间的有向边，那么可以得到一个有向图$G = (V,E)$。计算节点$V_i$的PR(pagerank)值的迭代公式为：$$PR(V_i) = (1-d) + d \times \sum_{V_j \in In(V_i)}\frac{PR(V_j)}{|Out(V_j)|}$$ $PR(V_i)$表示节点$V_i$的pagerank值；$In(V_i)$表示节点$V_i$入链集合；$Out(V_i)$表示节点$V_i$的出链集合；$d$表示damping factor，阻尼系数，一般设置为0.85，便于快速收敛。
<div align="center"><img src="/images/pagerank.jpg" width = 50% height = 50% /></div>  
<div align="center"><font color = grey size = 2>Fig.1 PageRank算法示意图 <br> src: https://en.wikipedia.org/wiki/PageRank</font></div>
网页之间的链接关系用图来表示很容易理解，接下来的问题是 如何把一篇文档构建成图呢？我们用窗口的概念来判断词与词之间的共现关系，设置一个长度为$K$的滑动窗口，当且仅当两个节点在长度为$K$的窗口内共现，则两个节点之间存在边。textrank构建的词图为无向图。textrank算法计算每个节点rank值的迭代公式为: $$WS(V_i) = (1-d) + d\times\sum_{V_j \in In(V_i)} \frac{w_{ij}}{\sum_{V_k\in In(V_j)}w_{jk}}WS(V_j)$$ 其中，$w_{ij}$表示节点$V_i$与节点$V_j$之间的共现次数，$\sum_{V_j\in In(V_j)}w_{jk}$表示节点$V_j$总的共现次数。与pagerank算法相比，textrank算法多了权重项，用来表示两个节点之间的边有着不同的重要程度。

##### TextRank算法提取关键词
（1）文档$T$由多个句子组成$T = \lbrace{S_1, S_2, ..., S_m}\rbrace$，对每个句子进行分词和词性标注，过滤停用词，只保留特定词性的词语（比如：名词、形容词、动词），第$i$个句子可表示为$S_i = \lbrace{w_{i,1}, w_{i,2}, ..., w_{i,n_i}}\rbrace$。
（2）构建词图$G = (V,E)$，其中$V$为节点集合。对于每个句子$S_i = \lbrace{w_{i,1}, w_{i,2}, ..., w_{i,n_i}}\rbrace$，给定一个长度为$K$的滑动窗口，当且仅当两个词在滑动窗口内共现时，两个词之间存在边。两个词之间边的权重为两个词的共现次数。
（3）随机初始化每个节点的rank值。
（4）根据textrank算法的迭代公式，迭代计算每个节点的rank值，直至收敛。
（5）按照节点的rank值倒序排列，排序靠前的候选词可以作为关键词。
<div align="center"><img src="/images/textrank.png" width = 80% height = 80% /></div>  
<div align="center"><font color = grey size = 2>Fig.2 TextRank算法的词图 <br> src: https://www.cnblogs.com/en-heng/p/6626210.html</font></div>

##### 用textrank算法/TF-IDF算法 进行文本表示
我们可以将 文档中关键词的textrank值（或 tfidf值）作为向量来表示文本。得到两个文本的向量表示之后，就可以用余弦相似度等度量方法来计算两个文本之间的相似度。计算两个文本之间相似度的步骤如下：
（1）使用textrank算法（或 TF-IDF算法）来提取两个文本的关键词。
（2）将两个文本的关键词合并起来，计算每个文本中关键词的textrank值。
（3）生成两个文本各自的textrank值 向量表示。
（4）计算两个文本的余弦相似度，值越大，表示这两个文本越相似。

> 参考链接：
> [PageRank算法--从原理到实现](https://www.cnblogs.com/rubinorth/p/5799848.html)
> [关键词提取算法TextRank](https://www.cnblogs.com/en-heng/p/6626210.html)
> [关键字提取算法TF-IDF和TextRank（python3）](https://www.cnblogs.com/Micang/p/10366954.html)
> [关键词提取和摘要算法TextRank详解与实战](https://zhuanlan.zhihu.com/p/126733456)

#### 语言模型
##### Language Model的概念
语言模型(language model)衡量一个句子的通顺程度，计算一个词序列(句子)的概率。在机器翻译、语音识别任务中，语言模型可以用来检测文本是不是一个正确的句子。一个词序列: $\lbrace{w_1, w_2, ..., w_m}\rbrace$出现的概率为$P(w_1,w_2,...,w_m)$。根据联合概率公式有：$$P(w_1,w_2,...,w_m) = p(w_1)p(w_2|w_1)p(w_3|w_1,w_2)... = \prod_{i=1}^{m}p(w_i|w_1,...,w_{i-1})$$ 在我们的认知里，一个词是否出现往往跟离它最近的几个词有关，离它很远的词往往没有什么关系了。基于马尔科夫假设，我们假设一个词出现的概率只与它前面$n-1$个词有关。可以得到n-gram language model：$$P(w_1,w_2,...,w_m) = \prod_{i=1}^{m}p(w_i|w_{i-1},w_{i-2},...,w_{i+1-n})$$ 当$n=1$时， 各个词之间是相互独立的，称为unigram language model,也就是一元语言模型。$$P(w_1,w_2,...,w_m) = \prod_{i=1}^{m}p(w_i)$$ 当$n=2$时，一个词的出现只依赖于前面一个词，称为bigram language model, 也就是二元语言模型。$$P(w_1,w_2,...,w_m) = \prod_{i=1}^{m}p(w_i|w_{i-1})$$ 当$n=3$时，一个词的出现只依赖于前面两个词，称为trigram language model, 也就是三元语言模型。$$P(w_1,w_2,...,w_m) = \prod_{i=1}^{m}p(w_i|w_{i-1},w_{i-2})$$
##### NNLM
[A Neural Probabilistic Language Model, Bengio, et al., 2003](http://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf)首次提出了用神经网络来训练语言模型。NPLM(Neural Probabilistic Language Model)在训练过程中学习给一个词序列打分的函数，同时得到了一个很有用的副产品：词向量(word embeddings),这是词的distributed representation。
NPLM的思想是用句子中一个词的上文来预测这个词。模型的输入是单词$w_t$的前$n-1$个词，要求模型能够正确的预测这个词$w_t$。也就是要最大化概率：$$P(w_t|w_{t-1},w_{t-2},...,w_{t+1-n};\theta)$$ 其中$\theta$是模型的参数。
Figure.3 展示了神经网络的框架。输入单词$w_i$先用one-hot表示来作为模型的原始输入，之后再乘以矩阵$C$获得$w_i$的词向量$C(w_i)$，（one-hot向量乘以矩阵，相当于look-up查表操作，把某一行抽取出来）。接着将前面$n-1$个词的word embedding连接起来，分别过一个线性层和激活函数为$tanh$的隐藏层。最后经过一个softmax层，作为预测下一个词$w_t$的概率分布。使用交叉熵损失函数。$$\hat{y} = softmax(W_3tanh(W_1x+b_1) + W_2 + b_2)$$ 其中$x = (C(w_{t-1}), C(w_{t-2}), ..., C(w_{t+1-n}))$。
<div align="center"><img src="/images/NNLM.png" width = 60% height = 60% /></div>  
<div align="center"><font color = grey size = 2>Fig.3 NNLM的模型图 <br> src: A Neural Probabilistic Language Model, Bengio, et al., 2003</font></div>
$C$其实就是我们的需要的词向量矩阵。的向量矩阵$C$的形状是$|V| \times h$，$|V|$是词汇表的大小，$h$是词向量的维度。矩阵$C$的每一行对应一个word embedding。$C$是随机初始化的，在模型训练过程中不断优化更新。

Figure4展示了一个NNLM的简化模型，更直观一些。输入是单词$\lbrace{x_1,x_2,x_3,x_4}\rbrace$的one-hot表示，乘以向量矩阵$C$后，得到其词向量。把这些词向量拼接起来得到$e = [e(x_1), e(x_2), e(x_3), e(x_4)]$, 再经过一个有激活函数的隐含层$h = f(We + b_1)$；最后过一个softmax层得到在词汇表上的概率分布：$\hat{y} = softmax(Uh + b_2)$.
<div align="center"><img src="/images/NNLM_2.png" width = 40% height = 40% /></div>  
<div align="center"><font color = grey size = 2>Fig.4 NNLM的简化模型图 <br> src: stanford CS224N</font></div>
总结下，NNLM模型可以基于前$n-1$个词来预测下一个词是什么。而且在训练语言模型的过程中，得到一个形状为$|V|\times h$词向量矩阵$C$。

##### RNNLM
不同于NNLM只能基于前面$n-1$个词，来预测下一个词。RNN(Recurrent Neural Networks)可以基于之前所有的词来预测下一个词。Figure.5展示了RNNLM的框架图。具体地来看RNNLM模型，在时间步t，向量矩阵$E$将输入词$x_t$转化为词向量$e(x_t)$。RNN维持了一个隐藏状态$h_t$，在时间步$t$，RNN基于当前的输入$e(x_t)$和上一个时间步的隐藏状态$h_{t-1}$来更新当前时间步的隐藏状态$h_t$。$$h_t = \sigma(W_ee(x_t) + W_hh_{t-1})$$ 再经过一个softmax层得到在词汇表上的概率分布：$$\hat{y} = softmax(Uh_t)$$ 需要注意的是：不同于NNLM同时将所有的词作为输入。RNN是基于时序的，每个时间步只输入一个词。理论上，隐藏状态$h_{t-1}$包含了所有之前的词$\lbrace{x_1,x_2,...,x_{t-1}}\rbrace$的信息，因此，可以认为RNNLM是基于之前的词来预测下一个词的。
<div align="center"><img src="/images/RNNLM.png" width = 60% height = 60% /></div>  
<div align="center"><font color = grey size = 2>Fig.5 RNNLM的模型图 <br> src: stanford CS224N</font></div>

> **RNNLM的优缺点**
> - RNNLM的优点是：
>   1. RNNLM可以处理一个任意长度的输入序列。
>   2. RNN的参数共享大大减少了参数的数量。由于每个时间步用到的权重矩阵$W_e$和$W_h$是相同的，RNNLM的模型参数不会随着输入序列长度的增加而增加。
>   3. 理论上，时间步$t$的计算可以用到许多个时间步之前的信息。
> - RNNLM的缺点是：
>   1. 计算比较慢，RNN是串行的，不能并行计算。。由于RNN是基于时序的，也就是只有上一个时间步算完，才能算下一个时间步。
>   2. 由于梯度消失和梯度爆炸问题，RNN实际上很难利用到许多个时间步之前的信息。

##### 语言模型的损失函数与困惑度
语言模型通常用真实概率分布与预测概率分布之间的交叉熵来作为损失函数。时间步t，在整个词汇表上的交叉熵损失为 $$J_{t} = -\sum_{j=1}^{|V|}y_{t,j}\times log(\hat{y_{t,j}})$$ 由于真实的y是一个one-hot向量，只有一个元素为1，上式可以简化为：$$J_{t} = -y_{t,i}\times log(\hat{y_{t,i}})$$ 在长度为$T$的整个句子上的交叉熵损失为：$$J = \frac{1}{T}\sum_{t=1}^{T}J_{t} = - \frac{1}{T}\sum_{t=1}^{T} y_{t,i}\times log(\hat{y_{t,i}})$$ 困惑度(perplexity)衡量一个语言模型的好坏。定义为以$2$或$e$为底数，以交叉熵损失为指数。困惑度越低，模型对预测的下一个词有更多的信心，句子越通顺，语言模型越好。$$perplexity = 2^{J}$$

##### 参考链接
- [stanford CS224N-The probability of a sentence? Recurrent Neural Networks and Language Models](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes05-LM_RNN.pdf)
- [语言模型与词向量](https://zhuanlan.zhihu.com/p/59802406)

#### word2vec
2013年，下面两篇经典的论文提出了用语言模型来训练词向量。
- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
- [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546)

word2vec的关键在于2个算法和2个提高训练速度的方法。
- 两个算法：
    - CBOW(continuous bag-of-words)模型。思想是：把句子中的一个词mask掉，根据这个词的上下文去预测被mask掉的这个词是什么。
    - skip-gram模型。与CBOW正相反，思想是：根据一个单词，去预测这个词的上下文单词。
- 两个训练方法：
    - 负采样(Negative Sampling)：通过采样负面样例，计算在词汇表中一部分词上的概率分布，重新定义了目标函数。减少了每次训练模型需要更新的参数。
    - hierarchical softmax: 利用高效的树结构，计算在整个词汇表上的概率分布。将时间复杂度从$O(|V|)$降低到了$O(log(|V|))$。

##### CBOW
词的distributed representation是基于分布式假设的。所谓分布式假设，就是在相同的上下文语境中的词，有着相似的含义。
对于一个句子，“一只，小猫，跳上，了，窗台”。我们把“跳上”mask掉，用这个词的上下文(一只，小猫，了，窗台)，来预测被mask掉的“跳上”这个词。这就是CBOW模型。
具体地来看CBOW模型。模型有两个向量矩阵，$W_{V\times N}$以及$W^{'}_{N \times V}$，其中$V$是词汇表的大小，而$N$是隐藏向量(词向量)的维度。输入词向量矩阵$W_{V\times N}$的第$i$行对应$w_i$的词向量。输出词向量矩阵$W^{'}_{N\times V}$的第$j$列对应词$w_j$的词向量。
1. CBOW模型的输入是窗口大小为$C$的上下文词$\lbrace{w_1,w_2,...,w_C}\rbrace$的one-hot表示。
2. 经过输入层，乘以输入词向量矩阵，得到这些词的词向量表示。再经过隐含层，取这些词的词向量作为隐藏向量。$$h = \frac{1}{C}W^{\intercal}\sum_{i=1}^{C}x_i$$
3. 经过输出层，乘以输出词向量矩阵。$\hat{y} = softmax(W^{'}h)$ 对于点乘操作，两个向量越相似，那么点乘的结果越大。

##### skip-gram
注意skip-gram的训练样例是(跳上，一只)，(跳上，小猫)，(跳上，了)，(跳上，窗台)，而同时将所有的上下文词作为输出。skip-gram模型要做的是预测一个词会不会出现在另一个词的上下文中。具体来看skip-gram模型。
1. 模型的输入是中心词$x$的one-hot表示。
2. 经过输入层，得到词的词向量：$h = W^{intercal}x$
3. 经过输出层，得到在词汇表上的概率分布：$\hat{y} = softmax(W^{'}h)$

##### 参考链接
- [stanford CS224N-Introduction and Word Vectors](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes01-wordvecs1.pdf)
- [Word2Vec Tutorial Part I: The Skip-Gram Model](http://alexminnaar.com/2015/04/12/word2vec-tutorial-skipgram.html)
- [Word2Vec Tutorial Part II: The Continuous Bag-of-Words Model](http://alexminnaar.com/2015/05/18/word2vec-tutorial-continuousbow.html)
