# Flappy Bird: DQN Agent vs. Qwen Agent

## Project Overview

This project compares a traditional reinforcement learning agent, Deep Q-Network (DQN), with a pretrained large language model (LLM), Qwen2.5-0.5B-Instruct, in a simplified Flappy Bird environment.

The objective is to investigate how these two approaches perform when making sequential decisions in the same interactive game environment. The DQN agent learns an action-selection policy through repeated interactions and reward feedback, whereas Qwen uses zero-shot inference to select actions without task-specific training or fine-tuning.

A custom environment was developed using the Gymnasium library. Rather than relying on visual screenshots, both agents operate using numerical game-state observations.

## Research Question

How do a traditional reinforcement learning agent (DQN) and a pretrained LLM (Qwen2.5-0.5B-Instruct) perform in the same interactive Flappy Bird environment?

## Environment

The custom Flappy Bird environment uses a six-dimensional numerical observation space representing:

- Bird vertical position
- Bird vertical velocity
- Horizontal distance to the nearest pipe
- Center of the upcoming pipe gap
- Upper boundary of the pipe gap
- Lower boundary of the pipe gap

The action space consists of two discrete actions:

| Action | Description |
|---|---|
| 0 | Do nothing |
| 1 | Flap |

The environment provides rewards based on the bird's position relative to the upcoming pipe gap. Additional rewards and penalties are applied for successfully passing pipes and terminating an episode.

## Agents

### 1. Deep Q-Network (DQN)

The DQN agent was implemented using PyTorch. Its neural network consists of:

- Six input neurons corresponding to the game-state observations
- Two hidden layers with 512 neurons each
- Two output neurons corresponding to the available actions
- ReLU activation functions

The training implementation incorporates:
- Experience replay
- A target network
- Epsilon-greedy exploration
- Adam optimizer
- Huber loss (Smooth L1 loss)

The agent learns to select actions that maximize cumulative rewards through repeated environment interactions.

### 2. Qwen2.5-0.5B-Instruct

The LLM agent uses the pretrained Qwen2.5-0.5B-Instruct model through Hugging Face Transformers.

Qwen receives a textual prompt containing the current numerical game-state information, descriptions of the game mechanics, and the available actions. It uses deterministic zero-shot inference to select an action.

No task-specific training, fine-tuning, or gradient updates are performed.

### 3. Reference Baselines

Two additional agents are included for comparison:

- **Random Agent:** Selects between the two available actions with equal probability.
- **Rule-Based Agent:** Selects the flap action when the bird's vertical position is below the upcoming pipe gap center; otherwise, it does nothing.

## Repository Structure

The project notebooks are organized around three main experiments:

| Notebook | Purpose |
|---|---|
| `FlappyBird_Qwen_vs_DQN_Training.ipynb` | Implements the environment and trains the DQN agent while setting up the Qwen agent. |
| `FlappyBird_Final_Evaluation.ipynb` | Evaluates DQN, Qwen, random, and rule-based agents across 30 evaluation episodes. |
| `Prompt_A_vs_Prompt_B_Comparison.ipynb` | Compares two Qwen prompting strategies across the same 30 evaluation seeds. |

## Evaluation Methodology

The agents are evaluated using 30 fixed random seeds under the same environment configuration.

The following metrics are used:

- **Average Score:** Mean number of pipes successfully passed.
- **Success Rate:** Percentage of episodes in which the agent passes at least one pipe.
- **Survival Time:** Number of simulation frames completed before an episode terminates.
- **Cumulative Reward:** Total reward accumulated throughout an episode.
- **Invalid Output Rate:** Proportion of Qwen decisions that do not produce a valid action.
- **Inference Latency:** Time required by Qwen to process an observation and generate an action.

A supplementary prompt-sensitivity experiment evaluates whether changing Qwen's decision instructions improves its performance.

## Results

The final evaluation produced the following results across 30 episodes:

| Agent | Average Score | Survival Time (Frames) | Average Reward | Success Rate |
|---|---:|---:|---:|---:|
| DQN | 13.27 ± 4.19 | 1070.13 | 452.17 | 100% |
| Qwen | 0.00 ± 0.00 | 47.83 | 0.05 | 0% |
| Random | 0.00 ± 0.00 | 59.17 | 2.45 | 0% |
| Rule-Based | 1.93 ± 2.52 | 269.53 | 82.43 | 60% |

DQN achieved the strongest performance across the primary game-performance metrics. Although Qwen consistently generated valid actions, it did not successfully pass any pipes.

The supplementary prompt-sensitivity experiment also found that modifying Qwen's decision instructions did not improve its pipe-passing performance.

## Getting Started

### Requirements

The project uses Python and the following main libraries and frameworks:

- Python
- Gymnasium
- PyTorch
- Hugging Face Transformers
- NumPy
- Matplotlib

Additional dependencies may be required depending on the notebook.

### Running the Notebooks

The notebooks are designed to be run in Google Colab.

1. Clone or download this repository.
2. Open the notebooks in Google Colab.
3. Run the training notebook to initialize the environment and train the DQN agent.
4. Run the final evaluation notebook to compare the four agents.
5. Run the prompt comparison notebook to evaluate the two Qwen prompting strategies.

**Note:** The evaluation notebooks depend on the trained DQN checkpoint and other artifacts generated or saved during the training workflow. Make sure these files are available at the paths expected by the notebooks before running the evaluations.

The Qwen model is accessed through Hugging Face Transformers and requires the model to be available for loading.

## Limitations

Several limitations should be considered when interpreting the results:

- The project was completed under a limited development timeframe.
- Available Google Colab GPU resources were limited, requiring final evaluation and prompt comparisons to be conducted using CPU computation.
- The same 30 random seeds were used for DQN checkpoint selection and final evaluation, potentially introducing selection bias.
- The comparison focuses on a simplified environment using numerical observations rather than visual game inputs.
- The prompt-sensitivity experiment evaluates only two prompting strategies.

## Future Work

Potential extensions include:

- Evaluating additional pretrained language models.
- Investigating whether fine-tuning improves LLM decision-making.
- Testing additional prompting strategies.
- Using independent evaluation seeds to improve the robustness of performance estimates.
- Exploring more complex game environments and observation representations.

## Acknowledgments

This project was completed as part of DATASCI 507: Data Science Analytics using Python.

The project uses the Hugging Face Transformers library and the Qwen2.5-0.5B-Instruct pretrained model.

