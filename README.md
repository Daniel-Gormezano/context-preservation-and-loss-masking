# The Effects of Context Preservation and Loss Masking on Mathematical Reasoning in Language Models

**Daniel Gormezano and Israel Lwamba**  
Vanderbilt University  
DS5690: Generative AI in Practice, Fall 2026

[Research paper (PDF)](paper/DS5690_Final_Paper.pdf) · [Colab notebook](notebooks/run_study_colab.ipynb) · [Experimental results](artifacts/pilot/analysis/results.md)

## Contents

- [Abstract](#abstract)
- [1. Introduction](#1-introduction)
- [2. Methods](#2-methods)
- [3. Results](#3-results)
- [4. Discussion](#4-discussion)
- [5. Conclusion](#5-conclusion)
- [References](#references)
- [Appendix A. Reproducibility and Project Resources](#a-reproducibility-and-project-resources)

## Abstract

Language models are trained on sequences of a fixed length, which can cause the solutions to mathematical problems to become separated from the information needed to derive them. This project investigates two approaches to addressing this problem: keeping mathematical problems and their solutions together during training, and excluding numerical targets from the training loss when the information needed to derive them is missing. We fine-tuned SmolLM2-360M using Low-Rank Adaptation (LoRA) on 600 synthetic mathematical examples across five experimental conditions: Fixed Cuts, Paragraph Cuts, Complete Examples, Random Masking, and Dependency-Aware Masking. Each condition was trained for one epoch using the same random seed, source data, and number of optimization steps. Preserving complete examples eliminated all identified instances of missing supporting context and reduced mean training loss by 32.15% compared to fixed-token splitting. However, preserving complete examples reduced numerical prediction loss on unseen problems by only 0.71%, despite the substantial reduction in training loss. Similarly, selectively masking numerical targets with missing supporting information reduced prediction loss by 1.89% compared to masking targets at random, but retaining all numerical targets during training resulted in better performance than either masking approach. Across all five conditions, fine-tuning reduced held-out numerical prediction loss by approximately 32–36% relative to the original pretrained model (1.2473). Paragraph Cuts achieved the lowest held-out numerical prediction loss (0.8043) while requiring approximately 20% less training time than Complete Examples. These findings suggest that improvements in training loss do not necessarily translate into comparable improvements in generalization and highlight the tradeoffs between preserving relevant context, retaining training information, and computational efficiency.

## 1. Introduction

The objective of a causal language model is to predict the next token given its preceding context. Transformer architectures use causal self-attention to condition these predictions on earlier tokens ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)). During training, however, the entire source document may not be available to the model. A common approach to constructing training sequences is to concatenate documents and divide the resulting stream into sequences of equal length. Although this minimizes padding, it can separate a conclusion from the information that supports it. The model may consequently be trained to predict a result that cannot be derived from its visible context.

[Ding et al. (2024)](https://proceedings.mlr.press/v235/ding24f.html) investigated this issue in *Fewer Truncations Improve Language Modeling*. The authors introduced Best-fit Packing, a length-aware approach that reduces unnecessary document fragmentation while maintaining efficient sequence utilization. Their experiments in text and code pretraining demonstrated improvements in comprehension, context following, and program synthesis, as well as reductions in closed-domain hallucination. These findings motivated our interest in whether preserving the information necessary for a prediction is more important than simply maximizing the number of tokens processed in each sequence.

Mathematical reasoning is appropriate for studying this problem because the dependencies between solution steps can often be defined explicitly. For instance, to calculate the output of a linear function (i.e., $f(x) = 2x + 5$), the model requires both the definition of that function and its input. A sequence boundary may separate the result from either of these components, even when every token of the original example remains in the dataset. We use the term *context fragmentation* to describe this separation across independent attention segments.

In addition to investigating where these boundaries should occur, we were interested in whether the effects of fragmentation could be mitigated by changing the loss function. [Lin et al. (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/3322a9a72a1707de14badd5e552ff466-Abstract.html) explored selective language modeling in Rho-1, where a reference model is used to identify tokens on which to concentrate pretraining. This provides a separate motivation for considering whether all available prediction targets should contribute equally to learning. Our approach differs in that we use explicitly annotated mathematical dependencies to determine whether a numerical target has sufficient supporting context instead of estimating its utility with another model.

### 1.1. Research Questions

The purpose of this project is to investigate how the organization of training data and the selection of information used to calculate training loss affect a language model's ability to learn mathematical reasoning. We address two research questions:

- **RQ1.** Does keeping mathematical problems and their solutions together during training improve model performance compared to splitting training data at fixed token boundaries?
- **RQ2.** When mathematical solutions become separated from the information needed to derive them, is it more effective to exclude these numerical targets from the training loss than to exclude an equal number of numerical targets at random?

The first approach aims to prevent the loss of relevant context, whereas the second aims to reduce its negative effects when it occurs. To investigate both approaches, we compare five fine-tuning conditions against one another and against the original pretrained model using the same set of unseen mathematical problems. We evaluate how well each model predicts correct numerical values, its ability to independently solve mathematical problems, and the computational cost associated with each training approach.

## 2. Methods

### 2.1. Synthetic Mathematical Dataset

We created a synthetic dataset using a Python script that generates mathematical problems and calculates their solutions. Rather than relying on a language model to generate the correct answers, we used exact mathematical calculations to determine each intermediate result and final answer. This allowed us to identify the information needed to calculate each numerical result and accurately evaluate the predictions made by each model.

The dataset consists of two equally represented categories of mathematical problems. The first involves applying mathematical functions to an initial value, followed by a series of operations, like addition or multiplication. The second involves conditional probability, where the model must calculate the probability of selecting specific objects from a collection, with or without replacement. Both categories require the model to use information provided earlier in the problem and build upon intermediate calculations to obtain a final answer.

Each example contains an instruction, a problem statement, a step-by-step solution with numbered intermediate results, and a final answer. We also record the type of mathematical problem, its structure, the number of reasoning steps, paragraph boundaries, and the location of each numerical result and the information needed to derive it. The completed dataset contains 840 examples, as shown in [Table 1](#table-1). These examples were divided into training, development, and test sets before fine-tuning. We also checked for mathematically equivalent problems across these sets to ensure that models were not evaluated on problems they had previously encountered during training, even if the wording differed.

<a id="table-1"></a>

**Table 1.** Dataset Composition and Use in the Completed Study.

| Dataset Split | Examples | Per Family | Purpose |
| :--- | ---: | ---: | :--- |
| Training | 600 | 300 | Model fine-tuning |
| Development | 60 | 30 | Independent generation and error analysis |
| In-distribution test | 60 | 30 | Held-out numerical prediction |
| Held-out template | 60 | 30 | Generated; not evaluated |
| Longer composition | 60 | 30 | Generated; not evaluated |
| **Total** | **840** | **420** |  |

To investigate what happens when mathematical problems and their solutions become separated during training, we grouped up to 16 worked examples into a single tutorial. While each individual example fits within the 256-token training limit, an entire tutorial can exceed this limit and must therefore be split into smaller sequences. All five experimental conditions use the same tutorials, allowing us to compare different ways of splitting the training data without changing the mathematical problems themselves. To ensure reproducibility, we used specific random seeds for dataset generation and model fine-tuning.

### 2.2. Defining Mathematical Dependencies

A major consideration when designing this experiment was determining whether a prediction is unsupported. It would be incorrect to assume that every step within a fragmented solution becomes unsupported simply because part of its original problem statement is unavailable. An intermediate result may provide sufficient information to calculate subsequent values.

Consider the following example from the development set: given the rule $h(z)=2z$ and input $z=-7$, apply $h$ to $z$, then double the resulting value. The reference solution is

$$
\begin{aligned}
u_1 &= h(-7)=-14,\\
    u_2 &= 2u_1=-28.
\end{aligned}
$$

The dependencies for the first result include the function definition, the input, and the relevant operation. If a sequence boundary separates $u_1=-14$ from its supporting statements, the model may be unable to derive that value. However, the next result, $u_2=-28$, can remain supported if the numerical value $u_1=-14$ and the doubling instruction are visible in the same segment. Likewise, the final answer can be supported by the preceding intermediate result.

We use the tokenizer to identify where each numerical result and its supporting information appear within a training sequence. For each numerical result, we identify one or more sets of information that would be sufficient to calculate it correctly.

A numerical target is considered supported if the model has access to all the information needed to derive it before making its prediction. If the required information is missing because the training sequence was split, the target is considered unsupported. When a numerical result itself is split across two sequences, the tokens in each sequence are evaluated separately. The model cannot use the numerical result it is trying to predict as supporting information. However, it can use previously calculated intermediate results to perform subsequent calculations, even if the information used to derive those intermediate results is no longer available.

This classification is based on the mathematical relationships explicitly recorded in our dataset. It does not account for every possible way the pretrained model could arrive at a correct answer using its existing mathematical knowledge.

### 2.3. Experimental Conditions

We distinguish two groups of experimental conditions: sequence construction and selective loss masking. The first group compares Fixed Cuts, Paragraph Cuts, and Complete Examples. The second compares Random Masking and Dependency Masking using the same sequences as Fixed Cuts, which serves as the unmasked reference for both groups. All five fine-tuned models also receive a common held-out numerical evaluation alongside the Pretrained Base model.

<a id="table-2"></a>

**Table 2.** Sequence Construction and Loss Treatment for Each Fine-Tuning Condition.

| Condition | Sequence Construction | Loss Treatment |
| :--- | :--- | :--- |
| Fixed Cuts | Divide tutorial streams at fixed token boundaries. | Standard supervised solution loss. |
| Paragraph Cuts | Split at the last paragraph boundary that fits; use a fixed cut if necessary. | Standard supervised solution loss. |
| Complete Examples | Keep each problem and its worked solution within one segment. | Standard supervised solution loss. |
| Random Masking | Reuse the exact Fixed Cuts sequences. | Randomly remove matched numerical target spans from the loss. |
| Dependency Masking | Reuse the exact Fixed Cuts sequences. | Remove numerical targets whose annotated support is unavailable. |

<a id="figure-1"></a>

<p align="center">
  <img src="figures/06_Image_of_Methods.png" width="85%" alt="Five experimental conditions for sequence construction and loss masking">
</p>

**Figure 1.** Illustration of the five experimental conditions, highlighting differences in sequence construction, preservation of mathematical context, and selection of numerical targets for loss calculation.

As illustrated in [Figure 1](#figure-1), the five experimental conditions differ in how mathematical examples are divided into training sequences and which numerical predictions are included in the training loss. After splitting the tutorials into smaller chunks, all five conditions use the same Best-Fit Packing algorithm to organize the chunks into training sequences. The algorithm sorts chunks by length and places each one into the available sequence that leaves the least unused space. This minimizes padding and improves computational efficiency. Although multiple chunks can be placed within the same training sequence, we restrict the model's attention so that unrelated examples and independently split fragments cannot access information from one another. Therefore, placing two fragments within the same training sequence does not restore the mathematical relationships lost when they were originally separated.

To fairly compare Random Masking and Dependency Masking, both conditions exclude the same amount of numerical information from the training loss. In Random Masking, numerical targets are randomly selected while accounting for the problem category, difficulty, type of numerical result, and number of tokens representing that result. Both conditions exclude exactly 441 numerical results, consisting of 1,886 tokens. Random Masking may exclude numerical results regardless of whether their supporting information is available, whereas Dependency Masking specifically excludes results whose supporting information is missing. By keeping the amount of excluded information consistent, we can determine whether carefully selecting which numerical targets to exclude is more effective than selecting them at random.

We did not include an additional condition combining Complete Examples with Dependency Masking since every individual worked example fits within the 256-token training window. Keeping complete examples together preserves all identified mathematical dependencies, leaving no unsupported numerical targets for Dependency Masking to exclude.

### 2.4. Training Objective

Let $x_{i,t}$ denote token $t$ in packed sequence $i$, let $c_{i,t}$ denote its visible causal prefix, and let $m_{i,t}\in\{0,1\}$ indicate whether that token contributes to the supervised loss. For an optimizer update group $G$, the objective is

$$
\mathcal{L}_{G}(\theta)=-\frac{\displaystyle\sum_{i\in G}\sum_t m_{i,t}\log p_\theta(x_{i,t}\mid c_{i,t})}{\displaystyle\sum_{i\in G}\sum_t m_{i,t}}.\tag{1}
$$

Across all five conditions, the training loss is calculated using predictions of the solution rather than the problem statement, unused padding, or tokens that cannot be predicted from preceding tokens within the same segment. For Random Masking and Dependency Masking, we also exclude selected numerical predictions from the loss calculation by assigning them a label of $-100$, which instructs PyTorch to ignore them. However, these numerical values remain in the training sequence, allowing the model to use them when making subsequent predictions.

This distinction is important to our second research question. We are not removing mathematical problems, altering their solutions, or limiting the information the model receives; rather, we are determining which predictions the model is penalized for getting incorrect during training. Additionally, we calculate the average loss across all eligible tokens contributing to each model update. This ensures that smaller batches containing fewer eligible predictions do not receive disproportionately greater weight during training.

### 2.5. Model Fine-Tuning and Experimental Controls

We used the base version of SmolLM2-360M ([Ben Allal et al., 2025](https://arxiv.org/abs/2502.02737)), selected to allow multiple independent fine-tuning runs within our computational budget. We adapted the model using Low-Rank Adaptation (LoRA) ([Hu et al., 2022](https://arxiv.org/abs/2106.09685)), which freezes the pretrained weights and learns a low-rank update to selected linear transformations. For a pretrained weight matrix $W\in\mathbb{R}^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$, the adapted weight is

$$
W'=W+\frac{\alpha}{r}UV,
    \qquad U\in\mathbb{R}^{d_{\mathrm{out}}\times r},\quad V\in\mathbb{R}^{r\times d_{\mathrm{in}}}.\tag{2}
$$

We set rank $r=16$ and scaling parameter $\alpha=32$, and apply LoRA to the query, key, value, and attention-output projections, as well as the gate, up, and down projections in the feed-forward layers. Each adaptation contains 8,683,520 trainable parameters out of 370,504,640 total parameters (approximately 2.34%). Every condition starts independently from the same pretrained checkpoint and initialization seed. The optimizer and major training hyperparameters are shown in [Table 3](#table-3).

<a id="table-3"></a>

**Table 3.** Fine-tuning configuration used in the completed experiment.

| Parameter | Value |
| :--- | :--- |
| Base checkpoint | `HuggingFaceTB/SmolLM2-360M` |
| Adaptation method | LoRA; rank 16, alpha 32, dropout 0 |
| Training context length | 256 tokens |
| Training examples / epochs | 600 / 1 |
| Training seed | 17 |
| Optimizer | AdamW ([Loshchilov and Hutter, 2019](https://arxiv.org/abs/1711.05101)) |
| Peak configured learning rate | $2\times10^{-4}$ |
| Weight decay / maximum gradient norm | 0.01 / 1.0 |
| Learning-rate schedule | Linear warmup (10% configured), then linear decay |
| Microbatch size | 2 packed rows |
| Configured gradient accumulation | 8 microbatches; update groups matched |
| Optimizer updates | 29 per condition |
| Training hardware / recorded precision | NVIDIA Tesla T4 / BF16 |
| Numerical test evaluation | CPU / FP32 |

Because each condition organizes the training data differently, the number of training sequences varies across conditions. Using a fixed number of batches per model update would therefore cause some models to receive more updates than others. To ensure a fair comparison, we randomly shuffle the training sequences and divide them into 29 groups for each condition, with each group corresponding to one model update. Although the number of sequences processed per update may differ, every mathematical example is processed exactly once, and all five models complete the same number of parameter updates.

Our objective is to ensure all models receive the same original training data rather than use the same amount of computational resources. All five conditions process 85,710 original source tokens. Fixed Cuts, Paragraph Cuts, and Complete Examples use the same number of tokens to calculate the training loss, while Random Masking and Dependency Masking intentionally exclude selected numerical targets from the loss calculation.

### 2.6. Evaluation

We evaluate the models using two complementary approaches. The first measures the model's ability to independently generate mathematical solutions, while the second measures its ability to predict correct numerical values when provided with the correct preceding information. Together, these approaches allow us to distinguish between the model's overall mathematical reasoning ability and its ability to perform individual calculations within a solution. Numerical NLL was introduced after the initial development evaluation to provide an additional measure of model performance on a separate, previously unused test set.

**Independent solution generation.** Each fine-tuned model receives the same 60 mathematical problems from the development set and generates a solution without access to the correct answers. At each step, the model selects the token it considers most likely to come next. The generated solution must fit within the remaining space of the 256-token context window, without removing any information from the original problem. Final-answer accuracy measures the proportion of problems for which the model produces the exact correct numerical answer in the required format. Intermediate-step accuracy measures whether the model correctly calculates individual steps of the solution, including the expected step number and variable name. Missing or incorrectly formatted answers receive no credit. We also measure how frequently each model follows the expected solution format. The original pretrained model was not evaluated using this approach.

**Teacher-forced numerical prediction.** We evaluate the original pretrained model and all five fine-tuned models using the same 60 previously unseen mathematical problems. Unlike independent solution generation, this approach provides the model with the correct information and preceding solution steps before asking it to predict the next token. This process, known as teacher forcing, allows us to evaluate how well the model predicts individual numerical results without allowing earlier mistakes to affect subsequent calculations. We measure this performance using numerical negative log-likelihood (NLL), which measures how much probability the model assigns to the correct numerical tokens. A lower NLL indicates that the model assigns greater probability to the correct values. Let $\mathcal{N}_j$ represent the positions of the numerical target tokens in example $j$. We calculate the average numerical negative log-likelihood across all evaluated numerical tokens as follows:

$$
\mathcal{L}_{\mathrm{numeric}}(\theta)=-
    \frac{\displaystyle\sum_j\sum_{t\in\mathcal{N}_j}\log p_\theta(x_{j,t}\mid x_{j,<t})}{\displaystyle\sum_j |\mathcal{N}_j|}.\tag{3}
$$

The test set contains 897 numerical target tokens, representing intermediate calculations and final answers. All six models are evaluated on the same numerical tokens and receive the same preceding information. To ensure consistency, each model is evaluated on a CPU using 32-bit floating-point precision (FP32). 

It should be noted that accurately predicting numerical values under teacher forcing does not necessarily indicate an ability to independently solve mathematical problems. Since the model receives the correct preceding information, some numerical values may have already appeared earlier in the solution. For example, the final answer may simply repeat the result of a previous calculation. Therefore, a lower numerical NLL may reflect an improved ability to recognize numerical patterns, reproduce previously stated values, or follow the expected solution format, rather than an improved ability to perform mathematical calculations independently.

## 3. Results

### 3.1. Context Fragmentation and Supervision

[Table 4](#table-4) summarizes the training representations. Fixed Cuts fragmented 315 of the 600 worked examples (52.5%), leaving 1,886 of the 9,026 eligible numerical target tokens without their annotated supporting context (20.90%). Paragraph Cuts reduced the number of unsupported tokens to 1,681, a relative decrease of 10.87%. Although paragraph boundaries preserve more of the original text structure, mathematical dependencies can still cross those boundaries. Complete Examples eliminated both issues by keeping every mathematical problem and its corresponding solution within the same training sequence. As a result, the model had access to all the identified information needed to derive each intermediate calculation and final answer when making its numerical predictions during training.

<a id="table-4"></a>

**Table 4.** Context Fragmentation Before Masking and Retained Training Supervision.

| Condition | Fragmented Examples | Unsupported Target Tokens | Unsupported Target Share | Masked Tokens | Active Labels |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fixed Cuts | 315 | 1,886 | 20.90% | 0 | 43,702 |
| Paragraph Cuts | 282 | 1,681 | 18.62% | 0 | 43,702 |
| Complete Examples | 0 | 0 | 0.00% | 0 | 43,702 |
| Random Masking | 315 | 1,886 | 20.90% | 1,886 | 41,816 |
| Dependency Masking | 315 | 1,886 | 20.90% | 1,886 | 41,816 |

<a id="figure-2"></a>

<p align="center">
  <img src="figures/01_context_and_masking.png" width="100%" alt="Context fragmentation and masked target composition">
</p>

**Figure 2.** Context fragmentation across sequence-construction methods (left) and the composition of masked numerical labels under the matched loss-masking conditions (right).

As shown in [Figure 2](#figure-2), the two masking conditions remove an identical number of numerical target tokens, but the composition of those tokens differs considerably. Of the 1,886 labels removed by Random Masking, 463 were unsupported and 1,423 were supported according to our annotations. Dependency Masking removes all 1,886 unsupported labels without removing any supported numerical labels. Random Masking thus retains 1,423 unsupported numerical labels, whereas Dependency Masking retains none. The original input sequences and their fragmentation are identical in both masking conditions. This verifies that the difference is in the selection of loss targets, not the number of examples or the amount of supervision removed.

### 3.2. Training Loss

Complete Examples achieved the lowest mean training NLL (0.6750), a 32.15% reduction relative to Fixed Cuts (0.9947). The reduction for Paragraph Cuts was considerably smaller, with a mean training NLL of 0.9880. Within the second group, Dependency Masking reduced mean training NLL from 0.9738 to 0.9326 relative to Random Masking, a 4.24% decrease.

<a id="figure-3"></a>

<p align="center">
  <img src="figures/02_training_loss.png" width="100%" alt="Cumulative training loss across optimizer updates">
</p>

**Figure 3.** Cumulative, token-weighted training NLL over 29 optimizer updates. The left panel compares sequence construction; the right compares loss masking with Fixed Cuts as the unmasked reference.

As shown in [Figure 3](#figure-3), Complete Examples consistently achieved lower training loss throughout the training process. This is expected because keeping mathematical problems and their solutions together provides the model with more of the information needed to make accurate predictions. However, a lower training loss does not necessarily mean that the model has developed a better understanding of the underlying mathematics. Some conditions provide more supporting information than others, while the two masking conditions exclude different numerical targets from the loss calculation. Therefore, to determine whether these approaches actually improve model performance, we evaluate all models on the same set of previously unseen mathematical problems using a consistent evaluation metric.

### 3.3. Held-Out Numerical Prediction

All five fine-tuned models improved held-out numerical prediction relative to the pretrained base model. As shown in [Table 5](#table-5), numerical NLL decreased from 1.2473 for the base model to between 0.8043 and 0.8498 for the fine-tuned models, corresponding to reductions of approximately 32–36%. 

<a id="table-5"></a>

**Table 5.** Mean Training NLL, Held-Out Numerical NLL, and Relative Test-Loss Reduction From the Pretrained Baseline. Loss is Measured in Nats Per Evaluated Token.

| Condition | Training NLL | Numerical NLL | Reduction vs. Base |
| :--- | ---: | ---: | ---: |
| Pretrained Base | – | 1.2473 | – |
| Fixed Cuts | 0.9947 | 0.8140 | 34.74% |
| Paragraph Cuts | 0.9880 | **0.8043** | 35.52% |
| Complete Examples | **0.6750** | 0.8083 | 35.20% |
| Random Masking | 0.9738 | 0.8498 | 31.87% |
| Dependency Masking | 0.9326 | 0.8338 | 33.15% |

<a id="figure-4"></a>

<p align="center">
  <img src="figures/03_heldout_numeric_nll.png" width="100%" alt="Held-out numerical cross-entropy for the pretrained baseline and all five fine-tuned models">
</p>

**Figure 4.** Numerical NLL for the Pretrained Baseline and All Five Fine-Tuned Models on the Same 897 Annotated Numerical Target Tokens in the In-Distribution Test Set. Lower Values Indicate Better Conditional Numerical Prediction.

#### 3.3.1. Sequence Construction

To address our first research question, we compare Fixed Cuts with Paragraph Cuts and Complete Examples. Despite reducing training loss by 32.15%, Complete Examples reduced held-out numerical NLL relative to Fixed Cuts by only 0.005745 nats per token (0.71%). Paragraph Cuts achieved the lowest observed numerical test loss, improving upon Fixed Cuts by 0.009725 nats per token (1.19%) and Complete Examples by 0.003981 nats per token. Thus, preserving complete mathematical relationships made the training targets easier to predict, but the improvement did not translate into a comparably large advantage on unseen instances of the mathematical tasks. 

#### 3.3.2. Selective Loss Masking

To address our second research question, we compare Dependency Masking with Random Masking. Dependency Masking reduced numerical prediction loss on unseen problems by 1.89%, from 0.8498 to 0.8338. Because both methods use the same training sequences and exclude the same amount of numerical information from the loss calculation, these results suggest that selectively excluding numerical targets whose supporting information is missing is more effective than excluding them at random.

However, Dependency Masking produced a numerical prediction loss 2.43% higher than Fixed Cuts, which does not exclude any eligible numerical targets from the training loss. Random Masking also performed worse than Fixed Cuts. These findings suggest that although carefully selecting which numerical targets to exclude is preferable to selecting them at random, retaining all numerical targets during training may be more beneficial, even when some of their supporting information is missing.

### 3.4. Independent Mathematical Reasoning and Error Analysis

None of the five fine-tuned models independently solved any of the 60 development problems correctly, regardless of the type of mathematical problem. Although the models followed the expected solution format between 85% and 100% of the time, they frequently produced incorrect numerical values. This suggests that the models learned how to structure mathematical solutions but struggled to perform the calculations themselves.

<a id="table-6"></a>

**Table 6.** Independent Generation Results on 60 Development Examples and 156 Annotated Intermediate Steps Per Fine-Tuned Model.

| Condition | Correct Answers | Original Steps | Position-Only Steps | Valid Format |
| :--- | ---: | ---: | ---: | ---: |
| Fixed Cuts | 0/60 | 11/156 | 22/156 | 59/60 |
| Paragraph Cuts | 0/60 | 9/156 | 19/156 | 51/60 |
| Complete Examples | 0/60 | 18/156 | 24/156 | 60/60 |
| Random Masking | 0/60 | 8/156 | 19/156 | 59/60 |
| Dependency Masking | 0/60 | 11/156 | 20/156 | 60/60 |

Complete Examples achieved the highest intermediate-step accuracy, correctly predicting 11.54% of intermediate results compared to 7.05% for Fixed Cuts. However, our original evaluation method required the model to produce the correct numerical value, step number, and variable name. As a result, a mathematically correct calculation could be marked incorrect simply because the model used a different variable name. To investigate this, we reevaluated the generated solutions using a less restrictive scoring method that required only the correct numerical value and step number. If the model repeated a step number, that step received no credit to avoid ambiguity.

Under this revised evaluation, intermediate-step accuracy increased across all five conditions, while the difference between Complete Examples and Fixed Cuts decreased from 4.49 to 1.28 percentage points. As shown in [Figure 5](#figure-5), this suggests that part of the initial performance advantage of Complete Examples can be attributed to better adherence to the expected solution format rather than improved mathematical calculations. Although the revised scoring method provides a better understanding of how formatting affects our evaluation, it does not fully assess the mathematical reasoning behind each generated solution.

<a id="figure-5"></a>

<p align="center">
  <img src="figures/04_generation_diagnostics.png" width="100%" alt="Intermediate-step accuracy under two scoring procedures">
</p>

**Figure 5.** Intermediate-Step Accuracy Under the Original and Position-Only Scoring Procedures. Fixed Cuts is Repeated in the Masking Panel as the Unmasked Reference.

Further examination of the generated solutions revealed that the models frequently reproduced the expected structure of mathematical solutions without correctly performing the underlying calculations. For example, when asked to calculate the probability of drawing two red balls without replacement, Fixed Cuts correctly calculated the probability of the first draw but failed to account for the change in the number of remaining balls. Similarly, all five models correctly calculated an intermediate value of $-14$ in an affine-rule problem but incorrectly returned $28$ after doubling it. These examples suggest that the models learned aspects of mathematical solution structure but struggled to perform the calculations independently.

### 3.5. Computational Efficiency

Although all conditions process the same original source tokens and complete 29 optimizer updates, the number of packed rows and padding tokens differs across sequence-construction strategies. Complete Examples requires 450 packed rows, compared with 338 for Fixed Cuts. Consequently, it processes 33.14% more tensor slots and requires 36.13% more elapsed training time in our implementation. Paragraph Cuts requires 9.17% more training time than Fixed Cuts and achieves the lowest observed numerical test loss. Fixed Cuts remains the fastest training condition.

<a id="table-7"></a>

**Table 7.** Training Computation and Elapsed Time for the Five Fine-Tuning Conditions.

| Condition | Packed Rows | Tensor Slots | Padding | Time (s) |
| :--- | ---: | ---: | ---: | ---: |
| Fixed Cuts | 338 | 86,528 | 0.54% | 113.5 |
| Paragraph Cuts | 350 | 89,600 | 3.93% | 123.9 |
| Complete Examples | 450 | 115,200 | 25.08% | 154.5 |
| Random Masking | 338 | 86,528 | 0.54% | 117.8 |
| Dependency Masking | 338 | 86,528 | 0.54% | 117.2 |

<a id="figure-6"></a>

<p align="center">
  <img src="figures/05_training_efficiency.png" width="100%" alt="Padding overhead and training duration">
</p>

**Figure 6.** Padding Overhead and Observed Training Duration on the Recorded Tesla T4 Environment. All Fine-Tuning Conditions Process 85,710 Original Source Tokens.

Both masking conditions process the same number of token positions as Fixed Cuts and require nearly identical training times to one another. Although masking excludes certain numerical predictions from the loss calculation, the model still processes these tokens during training. Therefore, reducing the number of predictions used to calculate the training loss does not necessarily reduce the amount of computation required. It should also be noted that the training times reported in [Table 7](#table-7) are based on a single training run per condition and may vary across repeated experiments.

## 4. Discussion

The results of this project highlight the importance of distinguishing between how well a model performs during training and how well it performs on previously unseen problems. Complete Examples provides the model with more of the information needed to make accurate predictions during training, making the training task easier. Similarly, Dependency Masking excludes numerical predictions for which the necessary supporting information is missing, changing which predictions contribute to the training loss. However, neither of these approaches necessarily improves the model's ability to understand and apply mathematical concepts to new problems.

What is very interesting is the difference between the improvement in training loss and the improvement in performance on unseen problems for Complete Examples. Although Complete Examples reduced training loss by 32.15% compared to Fixed Cuts, its numerical prediction loss on the test set decreased by only 0.71%. Moreover, Paragraph Cuts achieved the lowest numerical prediction loss despite preserving less mathematical context than Complete Examples. One possible explanation is that providing the model with complete mathematical examples makes predictions easier during training without necessarily improving its generalization. However, since we used only one training seed, we cannot determine whether the small differences between these methods reflect meaningful improvements in learning or natural variation during training. Therefore, we cannot conclude that Paragraph Cuts is generally superior or that preserving additional mathematical context provides progressively fewer benefits.

The loss-masking results reveal another interesting finding. Dependency Masking performed better than Random Masking but did not outperform Fixed Cuts. Although some numerical targets are separated from the information needed to calculate them, they may still provide useful information about common numerical values, mathematical solution structures, or relationships between calculations. Retaining these additional numerical targets, as in Fixed Cuts, may contribute to learning even when their supporting information is incomplete. Although our experiment does not establish exactly why this occurs, the results suggest that selectively excluding unsupported numerical targets is preferable to excluding targets at random, but not necessarily preferable to retaining all available training information.

Our findings also highlight the distinction between predicting correct numerical values when provided with the preceding solution and independently solving a mathematical problem. All five fine-tuned models improved their ability to predict numerical values compared to the original pretrained model, but none correctly answered the full development problems independently. This suggests that fine-tuning can improve a model's ability to recognize mathematical patterns, reproduce numerical values, and follow common solution structures without necessarily improving its ability to perform mathematical reasoning independently. These two measures of performance should be evaluated separately instead of assuming a reduction in numerical prediction loss corresponds to an equivalent improvement in mathematical problem-solving ability.

Finally, our experiment differs in scope from [Ding et al. (2024)](https://proceedings.mlr.press/v235/ding24f.html), whose work investigates how improved document packing affects language models during large-scale pretraining. Our project applies the same general idea of preserving relevant context to a smaller mathematical fine-tuning experiment while also investigating whether selectively excluding numerical targets from the training loss can reduce the negative effects of missing context. Similarly, although [Lin et al. (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/3322a9a72a1707de14badd5e552ff466-Abstract.html) demonstrate potential benefits from selectively choosing which tokens contribute to the training loss, their criteria for selecting tokens and experimental conditions differ from ours. Thus, their findings do not necessarily insinuate Dependency Masking should outperform training without masking in our experiment.

### 4.1. Limitations

**Model size, training, and computational budget.** Our study uses a relatively small language model, 600 training examples, one training epoch, and one random seed. As a result, we cannot determine whether the observed differences would remain consistent with longer training or across repeated experiments. All five conditions use the same original training data and number of model updates, but differ in the amount of computation required. Training times may also be affected by variations in the Google Colab environment.

**Measurement of mathematical reasoning.** Numerical NLL measures the model's ability to predict correct numerical values given the correct preceding information, rather than independently solve mathematical problems. Intermediate-step accuracy is also sensitive to variable names and solution formatting. Since the pretrained model was not evaluated on independent problem-solving, we cannot determine whether fine-tuning improved this ability. The 256-token context window may have also limited some generated solutions.

**Dataset and generalization.** Our synthetic dataset explicitly identifies the information needed to calculate each numerical result. Identifying these relationships in naturally occurring mathematical documents would be more difficult. Additionally, our test set contains new mathematical problems that follow structures similar to those encountered during training. Because we did not evaluate the models on unfamiliar problem structures or problems requiring more reasoning steps, we cannot determine whether the observed improvements extend to more complex mathematical tasks.

### 4.2. Future Work

Future work should repeat each experimental condition using multiple random seeds and longer training periods. This would allow us to determine whether the observed differences in model performance are consistent across training runs or are due to random variation. Evaluating the models on unfamiliar problem structures and problems requiring more reasoning steps would also help determine whether these training approaches improve the model's ability to apply learned mathematical concepts to new problems rather than simply recognize familiar numerical patterns.

Future work could also explore more efficient ways of organizing complete mathematical examples into training sequences. Although our current approach preserves all identified mathematical dependencies, it introduces additional padding and increases computational costs. It would be beneficial to compare these approaches using both the same amount of training data and computational resources. Finally, future experiments could combine Complete Examples with Dependency Masking in situations where separating mathematical information is unavoidable, such as when an individual worked example exceeds the training window or when a mathematical problem relies on information introduced earlier in a tutorial.

## 5. Conclusion

This project investigated two approaches to addressing the loss of relevant mathematical context during language model fine-tuning: keeping complete mathematical examples together and excluding numerical predictions from the training loss when their supporting information is missing. Across five experimental conditions, Complete Examples preserved all identified mathematical dependencies and substantially reduced training loss, but only marginally improved numerical prediction on unseen problems compared to Fixed Cuts. Dependency Masking outperformed Random Masking but did not outperform training without masking. Paragraph Cuts achieved the lowest numerical prediction loss on the test set while requiring less training time than Complete Examples.

Although all five fine-tuned models improved numerical prediction relative to the pretrained model, none independently solved the development problems correctly. These findings suggest that improvements in training loss and numerical prediction do not necessarily translate into improved independent mathematical reasoning. This study provides a foundation for further projects investigating how the organization of training data and the calculation of training loss affect language model performance.

## References

- Ben Allal, L., Lozhkov, A., Bakouch, E., et al. (2025). [SmolLM2: When Smol Goes Big – Data-Centric Training of a Small Language Model](https://arxiv.org/abs/2502.02737). *arXiv preprint arXiv:2502.02737*.
- Ding, H., Wang, Z., Paolini, G., Kumar, V., Deoras, A., Roth, D., & Soatto, S. (2024). [Fewer Truncations Improve Language Modeling](https://proceedings.mlr.press/v235/ding24f.html). *Proceedings of the 41st International Conference on Machine Learning*, Proceedings of Machine Learning Research, 235, 11030–11048. PMLR.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). *International Conference on Learning Representations*.
- Lin, Z., Gou, Z., Gong, Y., Liu, X., Shen, Y., Xu, R., Lin, C., Yang, Y., Jiao, J., Duan, N., & Chen, W. (2024). [Not All Tokens Are What You Need for Pretraining](https://proceedings.neurips.cc/paper_files/paper/2024/hash/3322a9a72a1707de14badd5e552ff466-Abstract.html). *Advances in Neural Information Processing Systems*, 37.
- Loshchilov, I., & Hutter, F. (2019). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). *International Conference on Learning Representations*.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). *Advances in Neural Information Processing Systems*, 30.

## A. Reproducibility and Project Resources

The accompanying GitHub repository contains the complete code used to generate the mathematical dataset, construct training sequences, implement loss masking, fine-tune the models, and evaluate their performance. The recorded experimental configurations, evaluation results, figures, and instructions for reproducing the experiment are provided with the project. The Colab notebook allows users to reproduce the evaluation using the saved models without repeating the training process. The trained model adapters are required for this evaluation; see the instructions below for the evidence archive.

**GitHub Repository:** [context-preservation-and-loss-masking](https://github.com/Daniel-Gormezano/context-preservation-and-loss-masking)  
**Recorded Presentation:** [Insert recording URL.]

### A.1. Team Contributions and Use of Generative AI

**Daniel Gormezano:** Worked on the part of the experiment of how sequence construction and context preservation affect language model performance. My contributions included developing the experimental framework for Fixed Cuts, Paragraph Cuts, and Complete Examples; designing the mathematical dataset and annotations; establishing experimental controls to ensure fair comparisons; and analyzing the relationship between context preservation, model performance, and computational efficiency.

**Israel Lwamba:** Worked on the part of the experiment of how selective loss masking affects language model performance. Primary contributions included developing and evaluating the Random Masking and Dependency Masking approaches, ensuring that both methods excluded the same amount of numerical information from the training loss, and analyzing whether selectively excluding unsupported numerical targets improved model performance.

**Shared Contributions:** We both worked together on the research question development, literature review, model fine-tuning, evaluation and interpretation of the results, and preparation of the paper and presentation.

**Use of Generative AI:** Generative AI assisted with experimental design, coding, troubleshooting, evaluation, figure generation, and writing. Mathematical problems and solutions were generated and verified using deterministic Python procedures. We both reviewed the implementation, analyzed the experimental results, interpreted the findings, and developed the conclusions presented in this paper.

### A.2. Running the Experiment

The completed study uses the configuration named `pilot` in the codebase (600 training examples, one epoch, seed 17). The larger research configuration was not used for the reported results. The following instructions are for a fresh checkout and do not require access to the authors' personal Google Drive.

**Setup.** Use Python 3.10–3.13, and run the following commands from the repository root. The Python package must be located at `src/context_integrity/`.

```bash
python -m pip install -e ".[train,analysis]"
python -m unittest discover -s tests -v
```

In a fresh Colab runtime, if the optional vision/audio libraries cause incompatible PyTorch imports, remove them after installation and rerun the tests:

```bash
python -m pip uninstall -y torchvision torchaudio timm
```

**Inspect the saved results.** The [development evaluation report](artifacts/pilot/analysis/results.md), [training costs](artifacts/pilot/analysis/training_costs.csv), [preparation audit](artifacts/pilot/data_audit/preparation_audit.csv), and the numerical evaluation summary (`artifacts/pilot/numeric_evaluation/summary_test_id.csv`) support the findings in this paper. The original configuration is recorded in [the prepared-data manifest](artifacts/pilot/prepared/manifest.json). The individual training records and generated development solutions are organized under `artifacts/pilot/runs/`.

**Reproduce numerical evaluation using saved models.** Obtain the original experimental evidence archive from the project authors or the repository release, if published. Extract its `artifacts/pilot/runs/` model directories into the matching paths in this repository. Each of the five run directories must contain its saved `model/` folder, along with its existing run manifest. Run the following command to evaluate the pretrained baseline and all five saved adaptations on the held-out in-distribution test set using a CPU:

```bash
python numeric_evaluation.py --root artifacts/pilot --conditions A B C D E --seeds 17 --splits test_id --device cpu
```

The output is written to `artifacts/pilot/numeric_evaluation/`. The summary CSV and example-level CSV files can be used to inspect or reproduce the numerical evaluation. The letters A–E are internal condition identifiers corresponding to Fixed Cuts, Paragraph Cuts, Complete Examples, Random Masking, and Dependency Masking, respectively.

**Reproduce model training from scratch.** A CUDA-enabled environment supporting the recorded BF16 training precision is required. To preserve the original results, create a separate configuration and output directory. Run this Python snippet from the repository root (for example, in a notebook or Python interpreter):

```python
import json
from pathlib import Path

root = Path("artifacts/pilot")
config = json.loads((root / "prepared/manifest.json").read_text())["config"]
config["training"]["device"] = "cuda:0"
config["training"]["precision"] = "bf16"
config["output"]["root"] = "artifacts/reproduced_pilot"
Path("configs").mkdir(exist_ok=True)
Path("configs/reproduce_pilot.json").write_text(json.dumps(config, indent=2))
```

Then execute:

```bash
python -m context_integrity run --config configs/reproduce_pilot.json
python numeric_evaluation.py --root artifacts/reproduced_pilot --conditions A B C D E --seeds 17 --splits test_id --device cpu
```

The fresh output directory avoids modifying the saved experiment or its configuration fingerprints. The original pipeline may also generate a local HTML inspection file; this file is not needed to reproduce the reported comparisons.

**Model and data sources.** The pretrained checkpoint is [HuggingFaceTB/SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M), revision `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`. The mathematical dataset was generated by the project code rather than obtained from an external dataset. The original code is licensed under [MIT](LICENSE), the synthetic data under [CC0 1.0](DATA_LICENSE.txt), and the pretrained model and tokenizer under Apache 2.0. See [third-party notices](THIRD_PARTY_NOTICES.md) for further information.
