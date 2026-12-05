# Router on vs off – answers side by side

## What is the discount factor gamma used for in reinforcement learning?

**router on (gpt-4o-mini)**

The discount factor gamma (γ) is important in reinforcement learning because it helps to determine how much we value immediate rewards compared to future rewards. If gamma is set to 1 (no discount), every action that doesn't lead to an immediate penalty is considered equally valuable, as future rewards can still be achieved. If gamma is set to 0, only the next reward matters, which can lead to poor decision-making. A value like γ = 0.9 helps create a good policy by encouraging actions that maximize the expected future rewards (Lecture 5, p.64).

**router off (gpt-4.1)**

The discount factor, usually written as γ (gamma), is used in reinforcement learning to value immediate rewards more than future rewards. If γ is set to 1, every move that doesn’t lead to a bad outcome is seen as equally valuable, since you can still eventually reach the goal. If γ is set to 0, only the next immediate reward matters, so moving in the right direction doesn’t have any value. A value like γ = 0.9 helps the agent make good decisions by always choosing actions with the highest expected value, balancing immediate and future rewards (Lecture 5, p.64).

## What is RAG and why do we need it?

**router on (gpt-4.1)**

RAG stands for Retrieval Augmented Generation. It works by first creating a database of information that we want the language model (LLM) to use. When a question comes in, the LLM searches this database to find the most relevant information and adds it as extra context to the prompt. This helps the LLM give better and more accurate answers because it has access to more specific information. We need RAG because it improves the quality of the LLM's output by giving it better context from the database, rather than just relying on its original training data (Lecture 8, p.53; Lecture 5, p.105).

**router off (gpt-4.1)**

RAG stands for Retrieval Augmented Generation. It works by creating a database of information that we want the language model (LLM) to use. When a question comes in, the LLM searches this database to find the most relevant information and adds it as extra context to the prompt. This helps the LLM give better and more accurate answers because it has access to more specific information. We need RAG because it improves the quality of the LLM's output by giving it better context from the database (Lecture 8, p.53; Lecture 5, p.105).

## Why do we use cosine similarity to compare embeddings?

**router on (gpt-4o-mini)**

We use cosine similarity to compare embeddings because it is a computationally efficient way to measure how similar two vectors are. When two vectors point in similar directions, the angle between them is small, resulting in a large cosine value. This means that calculating the cosine is cheaper than calculating the actual angle. Additionally, cosine similarity can be derived from the dot product of the vectors, which simplifies the computation (Lecture 5, p.114; Lecture 5, p.115).

**router off (gpt-4.1)**

We use cosine similarity to compare embeddings because it measures how similar two vectors are by looking at the angle between them. If the vectors point in similar directions, the angle is small and the cosine similarity is large (Lecture 5, p.114). Calculating the cosine is also much cheaper than calculating the actual angle, since it only requires multiplications, divisions, and square roots (Lecture 5, p.115). Often, we preprocess the vectors to have length one, which makes the calculation even simpler (Lecture 5, p.115). This makes cosine similarity a practical and efficient choice for comparing embeddings.

## What is the difference between graph RAG global search and local search?

**router on (gpt-4.1)**

Graph RAG has two main workflows: global search and local search. In global search, you start with the community summaries to get high-level ideas and then go downwards for more details (Lecture 5, p.132). When you run a global search query, it starts from the community reports (Lecture 5, p.138). In local search, you start with the relevant entities and go upwards to see how they connect to bigger themes (Lecture 5, p.132). Running a local search query starts from the entity and relationship reports (Lecture 5, p.140).

**router off (gpt-4.1)**

I couldn't find this in the lecture slides.

## What does Yann LeCun's layer cake say about supervised vs self-supervised learning?

**router on (gpt-4.1)**

The slides mention Yann LeCun’s Layer Cake as a way to describe different levels of learning (Lecture 5, p.34; Lecture 8, p.33). They explain that supervised learning uses labeled data, where humans provide the correct answers for the model to learn from (Lecture 5, p.23). The slides also say that unsupervised learning is used to train a base or foundation model, and supervised learning with labeled data is used to fine-tune the model (Lecture 5, p.49). However, the slides do not specifically explain what self-supervised learning is or how it fits into LeCun’s layer cake.

**router off (gpt-4.1)**

The slides mention Yann LeCun’s Layer Cake as a way to describe different levels of learning (Lecture 5, p.34; Lecture 8, p.33). They explain that supervised learning uses labeled data, where humans provide the correct answers for the model to learn from (Lecture 5, p.23). The slides also say that unsupervised learning is used to train a base or foundation model, and supervised learning with labeled data is used to fine-tune the model (Lecture 5, p.49). However, the slides do not specifically explain what the layer cake says about self-supervised learning or directly compare supervised and self-supervised learning.

## What is CO-STAR prompting?

**router on (gpt-4o-mini)**

I couldn't find this in the lecture slides.

**router off (gpt-4.1)**

I couldn't find this in the lecture slides.

## Why do VAEs produce blurry images?

**router on (gpt-4o-mini)**

VAEs tend to produce blurry images, and this issue was observed even in simpler models like toy VAEs. The problem persists even in more advanced, industrial-strength VAEs. The exact cause of why VAEs produce these blurry images is still a topic of debate among researchers (Lecture 3, p.29).

**router off (gpt-4.1)**

VAEs tend to produce blurry images, and this is a problem even for industrial-strength VAEs, not just toy examples. The exact cause of this blurriness is still being debated, so there isn't a single agreed-upon reason in the slides (Lecture 3, p.29).

## How does a diffusion model generate an image?

**router on (gpt-4o-mini)**

A diffusion model generates an image by first encoding the image into a latent space and then gradually "denoising" it to create a clear image. The process starts with noise, and the model learns to reverse the noise step by step, making educated guesses about what the image should look like at each stage (Lecture 3, p.44). The decoder, called unCLIP, is specifically trained to generate images from points in this latent space, using both the noisy versions of the image and its CLIP embedding to guide the generation (Lecture 3, p.53). This allows the model to produce high-quality images that are not necessarily similar to any particular image it was trained on (Lecture 3, p.42).

**router off (gpt-4.1)**

A diffusion model generates an image by starting with random noise and then gradually "denoising" it step by step to create a realistic image (Lecture 3, p.44). The model is trained only on the decoding process, learning how to remove noise at each step and reconstruct the image (Lecture 3, p.44). During training, the model sees images that have been progressively noised, and it learns to reverse this process (Lecture 3, p.43). When generating, you start with pure noise and let the model repeatedly denoise it, making some random choices along the way, which allows it to create many different images (Lecture 3, p.55). The process is like a drop of ink dissolving in water, but in reverse: the model tries to gather the "ink" back together to form a clear picture (Lecture 3, p.43).

## What are query, key and value in attention?

**router on (gpt-4o-mini)**

In attention, the Query, Key, and Value (QKV) are important components. The Query is a vector that represents what we are interested in, like identifying an antecedent in a sentence. The Key is a vector that shows how well a word fits the Query, while the Value is the attention value that should be produced if it fits well (Lecture 3, p.72). The neural network determines the actual meanings of these components, but their names give us a good intuition about their roles (Lecture 3, p.74).

**router off (gpt-4.1)**

In attention, the Query, Key, and Value (QKV) are vectors used by the neural network. The Query is a vector that represents what we are interested in, like figuring out what a word refers to in a sentence (Lecture 3, p.72). The Key is a vector that shows how well a word fits the query, and the Value is the attention value that should be produced if the key fits the query (Lecture 3, p.72). The neural net itself determines what these vectors mean, not the programmer (Lecture 3, p.74). The names are just to help us understand their roles, but their actual meaning is learned during training (Lecture 3, p.72; Lecture 3, p.74).

## How was CLIP used in DALL-E 2?

**router on (gpt-4o-mini)**

CLIP, which stands for Contrastive Language-Image Pre-training, was used in DALL-E 2 to train two encoders on a large dataset of images and their captions. One encoder focuses on embedding captions, while the other embeds images. The training process involves maximizing the similarity between matching caption and image embeddings, while minimizing the similarity between non-corresponding pairs. This helps CLIP learn which parts of images are important for their descriptions (Lecture 3, p.50).

**router off (gpt-4.1)**

I couldn't find this in the lecture slides.

## What is cyclomatic complexity and why did vibe coding increase it?

**router on (gpt-4.1)**

Cyclomatic complexity is a metric that measures the number of distinct code paths through a function or program. Low cyclomatic complexity means the code is more linear, while high complexity means there are lots of if statements, switches, loops, and other branching structures (Lecture 4a, p.22). In the experiments, vibe coding (using an agent to generate code) resulted in higher cyclomatic complexity compared to manual coding—manual coding had a mean complexity of 1.3, while original vibe coding had 3.3, and reprompted vibe coding had 1.7 (Lecture 4a, p.34). This means the code generated by the agent had more branching and was less straightforward. The slides do not explain exactly why vibe coding increases cyclomatic complexity.

**router off (gpt-4.1)**

Cyclomatic complexity is a metric that measures the number of distinct code paths through a function or program. Low cyclomatic complexity means the code is more linear, while high complexity means there are lots of if statements, switches, loops, and other branching structures (Lecture 4a, p.22). In the experiments described, vibe coding (using an agent to generate code) resulted in higher cyclomatic complexity compared to manual coding—manual coding had a mean complexity of 1.3, original vibe coding had 3.3, and reprompted vibe coding had 1.7 (Lecture 4a, p.34). This means that the code generated by the agent tended to have more branches and possible paths, making it more complex. The slides do not explain exactly why vibe coding increases cyclomatic complexity, only that it does (Lecture 4a, p.34).

## What is the lost in the middle problem with context?

**router on (gpt-4o-mini)**

The "lost in the middle" problem refers to how LLMs (Large Language Models) tend to focus more on the beginning and end of their context rather than the middle. This means that even if all the necessary information fits within the model's token limit, it might not pay attention to everything equally. As a result, important details in the middle of the context could be overlooked, which can affect the quality of the model's responses (Lecture 4a, p.64).

**router off (gpt-4.1)**

The "lost in the middle" problem with context refers to how LLMs (large language models) tend to pay the most attention to the beginning and end of their context, but not as much to the information in the middle. This means that even if everything you need fits within the model's token limit, important details in the middle of the context might be ignored or overlooked by the model. This issue was highlighted in the "lost-in-the-middle" paper (https://arxiv.org/abs/2307.03172) (Lecture 4a, p.64).

## What is progressive disclosure in Claude skills?

**router on (gpt-4o-mini)**

Progressive disclosure in Claude skills refers to how information is managed during a conversation. Initially, only the front matter is stored in the main conversation memory. When a skill is invoked, the instructions from SKILL.md are loaded, and other items are only added to the context as needed based on those instructions (Lecture 4a, p.96). This approach helps keep the conversation focused and relevant by only revealing information when it is necessary.

**router off (gpt-4.1)**

Progressive disclosure in Claude skills means that only the most important information (the front matter) is kept in the main conversation memory at first. The detailed instructions from SKILL.md are only loaded when the skill is actually used. Other items, like extra documents or references, are added to the context only when the instructions need them. This helps keep the conversation context small and focused, only bringing in more details as needed (Lecture 4a, p.96).

## What is differential privacy?

**router on (gpt-4o-mini)**

Differential privacy is a technique used to analyze group data while protecting individual privacy. It allows us to see patterns in group responses without being able to identify any specific individual's information. For example, we can flip each response 25% of the time, which helps maintain privacy while still allowing us to learn the overall trends (Lecture 4b, p.60). Additionally, differential privacy can be applied in algorithms like Heavy Hitters to find popular elements without revealing exact individual choices (Lecture 4b, p.61).

**router off (gpt-4.1)**

Differential privacy is a technique used to find patterns in group data without revealing information about any individual in the group. For example, you can flip each response 25% of the time, which adds randomness, so individual answers can't be traced back to a person, but you can still learn about the overall trends. This approach allows you to analyze data while protecting individual privacy (Lecture 4b, p.60). It is used in real-world applications like Chrome home page recommendations, where algorithms can find popular items without exposing anyone's specific choices, though the results are approximate rather than exact (Lecture 4b, p.61).

## What is the difference between group fairness and individual fairness?

**router on (gpt-4.1)**

Group fairness is about making sure that different groups (like based on race or gender) are treated or impacted equally by the model, such as having the same error rate for each group. This approach is easier to use with machine learning and to check with data, but it doesn't guarantee fairness for each individual. Individual fairness, on the other hand, means that similar individuals should be treated or impacted in similar ways. However, individual fairness is harder to put into practice because it requires strong assumptions that are not always practical. (Lecture 4b, p.24)

**router off (gpt-4.1)**

Group fairness is about making sure that different groups (like based on race or gender) are treated equally by the model, such as having the same error rate for each group. This approach is easier to use with machine learning and to check with data, but it doesn't guarantee fairness for each individual. Individual fairness, on the other hand, means that similar individuals should be treated or impacted in similar ways. However, individual fairness is harder to achieve in practice because it requires strong assumptions that are not always practical (Lecture 4b, p.24).

## What is a decision model like Jev?

**router on (gpt-4o-mini)**

A decision model like Jev is designed to answer multiple choice questions by providing the probability of each possible output. It doesn't generate text like traditional language models do, which makes it fast and cost-effective for certain applications. Jev is a commercial product from TypeSafe AI, while OpenJev is an open-source version with 26 billion parameters, smaller than larger language models that can have around 1 trillion weights (Lecture 7, p.9; Lecture 8, p.70).

**router off (gpt-4.1)**

A decision model like Jev is a type of AI model that doesn't output text, but instead answers multiple choice questions by giving the probability of each possible answer (Lecture 8, p.70). These models are designed to be fast and cheap, and are useful when you just need to know which option to pick, not a full text response (Lecture 8, p.70; Lecture 7, p.8). Jev is a commercial decision model, while OpenJev is an open-source version with 26 billion parameters, which is much smaller than the largest LLMs but still needs a decent GPU (Lecture 7, p.9). Decision models are often used in applications where you just need to choose between options, like in conditional edges of a workflow or simple app decisions (Lecture 7, p.8).

## What does a router like OpenRouter do?

**router on (gpt-4o-mini)**

A router like OpenRouter determines the appropriate model to use for a given question based on several factors. These factors include the input, price, importance, geography, and latency. This means that it can select a less expensive language model when a high-end one isn't necessary (Lecture 8, p.72; Lecture 7, p.12).

**router off (gpt-4.1)**

A router like OpenRouter helps decide which language model to use for a given question. It looks at things like the input, price, importance, geography, and latency to pick the most appropriate model. This means that not every question needs an expensive or powerful LLM—sometimes a simpler or cheaper one is enough. Routers help manage these choices automatically (Lecture 8, p.72; Lecture 7, p.12).

## 什么是 LangGraph？

**router on (gpt-4o-mini)**

Langgraph 是一个用于创建工作流程的框架，这些工作流程可以集成模型并自动化执行。它们通常以可运行的图形表示，节点和边可以调用大型语言模型（LLMs）。在这些工作流程中，虽然不一定需要使用代理，但它们通常会被用来运行节点和选择下一个节点（Lecture 6, p.9; Lecture 8, p.67）。

**router off (gpt-4.1)**

LangGraph 是一个用于将模型集成到自动化工作流中的框架。这些工作流被表示为可运行的图，图中的节点和边可以调用大型语言模型（LLM）。LLM 可以使用工具，并且能够推理下一步要采取的操作。LangGraph 创建的工作流通常会用到 agent，既可以运行节点，也可以选择下一个节点（Lecture 6, p.9; Lecture 8, p.67）。

## 强化学习里的 Q learning 是什么意思？

**router on (gpt-4o-mini)**

Q learning 是一种强化学习方法，用于学习每个动作的最佳价值。在 Q learning 中，我们试图通过选择最有价值的动作来改善我们的策略。我们可以使用一种叫做时间差学习（TD learning）的方法来更新我们的 Q 值，从而学习每个状态下每个动作的价值（Q 函数）(Lecture 5, p.62)。最初，我们可以将 Q 值设置为零，然后根据学习到的信息进行更新 (Lecture 5, p.65)。

**router off (gpt-4.1)**

Q learning 是一种强化学习方法，用来学习每个状态下采取每个动作的价值（Q值），也就是 Q(s, a)（Lecture 5, p.65）。它的目标是通过不断尝试和更新，找到每个动作在每个状态下的最优价值，从而帮助我们选择最有价值的动作（Lecture 5, p.62, p.65）。Q learning 可以用表格（tabular Q learning）来存储和更新这些值，适用于状态和动作数量较少的情况（Lecture 5, p.66）。对于状态和动作非常多的情况，可以用神经网络和深度学习的方法来扩展 Q learning，这就是 Deep Q learning（Lecture 5, p.66）。
